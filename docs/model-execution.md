# Model execution audit

The reference is `0f49e33e813aa1f83c88e6336d68a4d0023f9332`. The audited checkout
`d1620f4` also supports interventions by absolute position and the gated MLP's
`mlp.hook_up`. Both are part of the compatibility target.

## Before

```text
forward -> embed -> run_from                  -> CPU block loop or run_rows (GPU)
forward_from ------> run_from
run_with_cache -> add_store -> forward
generation -> forward_cached(single) -> StepKV -> run_from (fresh, no device KV)
                                               -> run_rows (continuation or device KV)
           -> rerun_cached -> StepKV -> run_rows (one position, layers b..end)
           -> rerun_final -> logits_from_final
run_batch -> plan_prompts -> [forward_after] --+
prefill   -> plan_prompts --------------------+-> forward_cached(batch) -> StepKV -> run_rows
generate_batch -------------------------------+
exact residual / head / mixed patching, ablation, means
  -> run_job -> plan_job -> JobRunner -> BatchEdits -> forward_rows[_final] -> run_rows
attribution steps -> plan_gradient_steps -> JobRunner::gradients -> gradients_rows
```

## What overlaps

* `run_from`, single and batched continuation and speculative replay each arrange
  normalization, final hooks, selected logits and softcap handling. The block math
  already converges on `block` and the GPU lowering in `run_rows`.
* `run_batch` calculates offsets and prefix lengths for captures that the cached
  overload computes again. It also builds a throwaway KV batch. Prefill creates
  empty entries for every inactive sequence in every planner slice.
* The two cached paths separately validate caches, reserve GPU slots, synchronize
  histories and commit K/V. CPU batching splits the captured K/V into temporary
  tensors before copying them into each cache. Read-only suffixes still collect
  those tensors. `forward_after` already delegates to the batch overload.
* `RowBatch` stores shared and per-segment K and V in four vectors, plus a second
  mapping to device offsets. Residual and head patching independently extract the
  same corrupted activations. No extra pass is needed to use them.
* Jobs stack residuals twice in separate forward and gradient routines.
  `BatchEdits` and `Hooks::add_segments` both expand local edit rows and
  translate them. Only jobs coalesce compatible named edits. Only segment hooks
  handle arbitrary functions, masks, pattern captures and positional filtering.
  Job and prompt captures both separate stacked activations.

## Semantics and constraints before the refactor

* The planner keeps prompts in order, packs patch sites by cost with layer joins,
  and schedules gradient steps separately. A patch starts at the affected block
  and token. Baseline K/V are already observed in float32. A cached model with
  fp16 weights rounds its new K/V after the user's hooks, including for suffixes.
* A single continuation can expose a rectangular full attention pattern and use
  grouped KV heads. A stacked pass has distinct key domains. Its pattern masks
  and selected queries remain segment-local. Shared batch captures precede
  per-sequence edits. Analysis captures follow the job's edits.
* A speculative repair preserves the stored later rows for replay. Generation
  tracks the earliest stale block, confirms hooks, and truncates rejected rows.
  A final-only change cannot alter history. PromptCache owns the matching text
  and moves its KVCache through generation.
* GPU slots were local to a `Gpu::Seq`. Persistent K/V, transient residuals and
  recorded operations shared one recorder. Reading a prefix mutated its workspace.
  The cached fused schedule assumed a fixed batch and wrote every region at every
  block. Backward and Jacobian passes need their own saved activations.

## After

```text
forward / forward_from             -> single_pass ----------------------+
forward_cached(single) / rerun_cached -> single_pass + use(KVCache) ----+
forward_after -> forward_cached(batch) -> token_segments + use(KVBatch) +
run_batch / prefill -> plan_prompts -> token_segments ------------------+
patches / ablations / means -> run_job -> plan_job -> segments ---------+
planned residual reads / repairs -> segments + use(KVBatch) -----------+
                                                                       |
                                                               Forward::run
                                                                       |
                                   layout -> map hooks -> prepare state and input
                                                                       |
forward_rows / forward_rows_final ----------------------------> Forward::blocks
                                                                       |
                                                      Model::run_rows (CPU or GPU)
                                                                       |
                                         final readout and selection -> commit_state

run_with_cache -> add_store -> forward
rerun_final -> logits_from_final
attribution steps -> plan_gradient_steps -> Forward::layout + input -> gradients_rows
```

Generation still decides which tokens to run, when to repair speculative state
and when to stop. `prepare_patch` still computes the baselines. Residual and head
patching supply the affected interval and edit. Mixed patching selects sites and
uses the same exact jobs to verify them. Reference means supply tokens directly.
The gradient path retains the embedding intervention used for its interpolation.

## Replacements

| Before | Now |
|---|---|
| `run_from` CPU loop, cached readout branches, row pass readouts | `Forward::blocks` calls `run_rows` and collects the requested result |
| `JobPass`, `JobRunner` and separate gradient stacking | `Segment` and `Forward::layout` / `input`, with `run_job` adapting the planner's items |
| `BatchEdits` and independent segment mapping | `Hooks::add_segments` for both, with explicit ordering barriers and row-local merging |
| Prompt offsets, copied token groups, prefill placeholders and throwaway prompt caches | `token_segments` over planner slices with explicit result destinations |
| Separate capture splitters for jobs, batch prompts and per-segment callbacks | `take_rows` for contiguous and selected rows, including heads-first tensors |
| `prefix_k`, `prefix_v`, `seg_prefix_k`, `seg_prefix_v`, `kv`, `kbase` and `append` in `RowBatch` | `StateView`, paired `LayerKV` references, a source index and `StateUpdate` |
| `StepKV`, `use_gpu_cache`, batch device setup and the extra CPU split before `KVCache::append` | `prepare_state`, `prepare_device` and `commit_state`, with strided writes from the stack |
| Two GPU capacity representations | One region-offset table in `model/kv.h` for single and batched cache storage |
| Cache-owned recorder and shared scratch slots | Persistent `Gpu::Buffer` allocations bound to each pass's private `Gpu::Seq` |
| Full-batch GPU attention and unconditional region writes | Active row and tile counts, with writes limited to the segments that entered the block |

## Resident histories and joined requests

The internal entry point is `detail::Forward`. A planner supplies segments sorted
by `layer`. Token segments, if present, come first at layer zero. A residual
segment supplies its own `start`, the exact number of preceding positions to read
from `source`. Set the result destination on each segment for `Output::logits`.

```cpp
detail::Forward pass{model, segments, detail::Output::logits};
pass.use(history, detail::StateUpdate::discard);
pass.run();
```

Use `overwrite` for independent repairs, one segment per region. A pass has a
single update policy. For example, if requests of lengths 2, 35 and 3 start at
blocks 0, 2 and 4, the first block processes two rows. Block 2 processes 37 and
block 4 processes 40. Inactive segments have no callbacks, no attention tiles
and no KV writes. The same schedule accepts different prefix lengths, including
different views of one read-only region. Attention row and tile metadata are
laid out once in segment order. Each recorded operation carries its own bounds.

Each pass binds its layer buffers into its own slot table. Read-only suffixes
can overlap during GPU work, CPU computation and hook delivery. Synchronization
covers preparing the prefix mirrors and checking them. If another reader needs a
different GPU context, the old storage stays alive through the first pass.
Metal defers recycling superseded FP16 buffers until submitted work completes.
A hook or capture flush can split the recording. The rest of that block completes
before a later block can grow its scratch.

## Reducing execution work after the refactor

The follow-up to `4969a11` changes the work performed within a request. It
keeps the same entry points, planner and public interfaces.

| Work avoided | How the request is executed |
|---|---|
| Rebuilding the Python hook-name set for every prompt | Share a lazy name set within the call, scoped to the current model. |
| Running later blocks for a read-only capture | Stop after the last requested block when there are no logits or external hooks. Keep final normalization for `hook_final`. |
| Uploading the corrupted K/V at each block of each patch batch | Bind one FP32 copy per job on the device. The CPU path keeps the original observations. |
| Computing the full vocabulary at every baseline position | Unembed the predictor for patch scoring. Seed attribution there while retaining full backward dependencies. |
| Delivering complete activations for sparse capture requests | Gather the requested rows on the GPU before asynchronous delivery. Full observers still see the complete activation. |

Residency and fusion are independent. In a local Llama 3.2 1B test, fusing all
blocks of every parallel head-patching batch increased latency, even though it
reduced submission counts. Parallel jobs with more batches than workers now
submit by block with the same resident K/V. The execution-request regression
compares that schedule with a fused batch at different starting layers.

On seven small configurations in both weight precisions, comparisons against
`4969a11` matched all 3,996 captured tensors and selected logit outputs and all
56 mixed-patching site masks byte for byte on each of CPU and Metal. The
maximum absolute differences in raw effects were 3.73e-7 on CPU and 1.91e-6
on Metal. For normalized effects they were 4.18e-6 and 8.78e-5. On a 16-token
Qwen3 4B FP16 example, the largest raw and normalized differences were 1.91e-6
and 1.60e-4. Predictor-only unembedding changes the matrix shape and can change
rounding. Comparing the same Qwen example with `3ff2191`, which already used
predictor-only unembedding, gave byte-identical outputs for residual, head,
mixed and hybrid patching as well as early and sparse captures.

## Remaining boundaries

* Ordinary appends start at layer zero, since a new row needs every layer's KV.
  A failed GPU repair leaves affected positions stale until replay or truncation.
  Concurrent suffix readers need separate stores and thread-safe callbacks.
  Writers and direct cache access remain exclusive.
* Existing token-only APIs continue to start at layer zero. The mixed-layer
  request is internal. Exact patch jobs borrow observed FP32 K/V on the host
  or share a read-only device copy across batches. Neither needs an extra prefill.
* A single continuation with a full pattern callback keeps its CPU attention
  path. `rerun_final` still needs only the unembedding. The gradient and Jacobian
  programs retain their own saved activations and backward math.
* Public signatures and Python interfaces are unchanged. C++ consumers must
  rebuild because the private cache, batch and hook entry layouts changed. An internal
  caller that tries to append across a stale tail, skip a stale row, or resume
  above its invalidated block now gets an exception. `keys()` and `values()`
  continue to expose the physical rows for inspection.
* The comparisons below cover this Mac and the tested model configurations.
  They establish no general latency, throughput or memory guarantee.

## Verification of the original refactor

The regression in `tests/unit/analysis.cpp` is selectable with
`build/tfi_tests --filter "model execution requests"`. It compares joined
jobs with complete intervened passes, checks capture order and repeated row
selection, checks both K and V for immutable prefixes, and compares replay and
truncation to fresh continuations in fp32 and fp16. Two readers of a cold batch
rendezvous in a hook to verify overlap.

`build/tfi_tests --filter "cached layer join"` compares mixed entry layers and
prefix lengths with independent passes. It covers both GPU attention schedules,
duplicate output rows, layer-filtered edits, masks, patterns, CPU and GPU repairs,
invalid writes, interrupted execution and FP16 overflow retry. The backend test
also attempts a write through a read-only binding.

| Local check | Result |
|---|---|
| Include boundaries and separate CMake shared-library links | 68 files checked, all seven layers linked |
| Release CMake and CTest | 6 of 6 passed |
| Strict Make build and CPU suite, 8 threads with KV consistency checks | 594,751 checks passed |
| Metal-enabled suite, 8 threads with KV consistency checks | 8,622,274 checks passed |
| Python suite including bindings, golden, Hugging Face and CLI tests | 647 passed |
| CPU AddressSanitizer with UndefinedBehaviorSanitizer, then ThreadSanitizer | 579,577 and 579,578 checks passed, respectively |
| AddressSanitizer and UndefinedBehaviorSanitizer golden and CLI tests | 152 passed |
| Induction example | 100 training steps, export, head analysis and circuit analysis passed |

A separate local comparison built `6678e32` and `7d96650` with identical
compiler flags. For each device it serialized tensor ranks, shapes and float data
from the seven `configs()` fixtures in `tests/unit/common.h`, each in fp32 and
fp16 with model seed 77. It checked full and resumed logits, activations, K/V,
selected and repeated rows, prefixed prompts, ablation and exact and mixed
patching. The two builds matched byte for byte on **3,430 tensors per device**,
including **224 raw and normalized patch matrices**. CPU and Metal were each
compared with their own output before the GPU workspace and Layer Join changes.
This comparison covers the existing API. Joined requests are checked against
separate passes at the project's numerical tolerances.

## Local Metal measurements of the original refactor

The fixture used `random_model` from `tests/unit/common.h` with seed 31 and
`tiny` configured for 6 layers, width 128, 4 query heads, 2 KV heads, vocabulary
512 and a 512-token context. It used FP16 weights, forced GPU placement and a
128-token prefix from `seq(128, 99)`. The three suffixes had lengths 4, 7 and 3
with seeds 54, 55 and 56. For residual requests, the inputs were those suffixes'
`hook_resid_pre` rows from blocks 0, 2 and 4 respectively. All three requests
read the same history, kept all logits and ran without capture or intervention
during timing. Decode truncated a separate warmed cache to 128 and appended
token 44 on each iteration.

The figures are medians of five process medians per build, interleaved. Each
workload had eight warmups and 51 timed calls per process. Times include CPU
preparation and GPU completion. The FP16 run counter recorded no retries.

| Workload | `6678e32` | `7d96650` | Submissions per call |
|---|---:|---:|---:|
| Single-token decode | 0.851 ms | 0.874 ms | 1 |
| Three token suffixes in one batch | 0.925 ms | 0.904 ms | 1 |
| Three residual requests run separately | 1.881 ms | 1.909 ms | 3 |
| Same residual requests joined | Unsupported | 0.909 ms | 1 |

On this fixture, joining reduced elapsed time by 52% relative to three separate
requests on the same build. Decode measured 2.7% slower, with overlapping
process-median ranges of 0.814–0.889 ms and 0.808–0.901 ms. Median peak
process RSS was 32.97 MiB and 33.13 MiB respectively. RSS covers the process
as a whole, including the extra joined workload on the new build. The test
does not isolate GPU memory or establish performance for large models.

In a separate check, all 7,168 logits of the three joined requests passed
`check_close` against independent requests in each precision. Changing matrix
shapes can change rounding. The largest absolute differences were 0.0270 in
FP16 (reference maximum magnitude 41.83 for that segment) and 0.000127 in
FP32 (41.29). The existing-API byte comparison above keeps the shapes fixed.
