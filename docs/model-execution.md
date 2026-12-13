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

## Differences to preserve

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
* GPU slots are local to a `Gpu::Seq`. Its persistent K/V, transient residuals and
  recorded operations must be addressable by the same submissions. Reading a
  prefix still mutates workspace. Joining a cached fused pass would need different
  buffer scheduling. Backward and Jacobian passes need their own saved activations.

## After

```text
forward / forward_from             -> single_pass ----------------------+
forward_cached(single) / rerun_cached -> single_pass + use(KVCache) ----+
forward_after -> forward_cached(batch) -> token_segments + use(KVBatch) +
run_batch / prefill -> plan_prompts -> token_segments ------------------+
patches / ablations / means -> run_job -> plan_job -> segments ---------+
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

## Remaining boundaries

* `GpuKV` moved into the model layer. The backend API and Metal kernels are unchanged.
  The lowering owns temporary slot selection, recorded operations, capture delivery
  and retry protection. `Gpu::Seq` still owns the buffers in one slot namespace.
  Separating the physical allocation would require buffer sharing across sequences
  or copying the history. Neither is needed for this refactor. One cache or batch
  still requires exclusive access.
* The fused schedule, rounding of new K/V, storage ownership and writeback policy
  are independent decisions. A transient prompt batch has no device history.
  A suffix can use a resident history without writing it. Layer joins retain the
  per-block schedule. Internal last-row pruning remains conditional on the hooks.
* A single continuation with a full pattern callback keeps its CPU attention
  path. `rerun_final` still needs only the unembedding. The gradient and Jacobian
  programs retain their own saved activations and backward math.
* Public signatures and Python interfaces are unchanged. C++ consumers must
  rebuild because the private cache and hook entry layouts changed. An internal
  caller that tries to append across a stale tail, skip a stale row, or resume
  above its invalidated block now gets an exception. `keys()` and `values()`
  continue to expose the physical rows for inspection.
* The comparisons below cover this Mac and the tested model configurations.
  They establish no general latency, throughput or memory guarantee.

## Verification

The regression in `tests/unit/analysis.cpp` is selectable with
`build/tfi_tests --filter "model execution requests"`. It compares joined
jobs with complete intervened passes, checks capture order and repeated row
selection, checks both K and V for immutable prefixes, and compares replay and
truncation to fresh continuations in fp32 and fp16.

| Local check | Result |
|---|---|
| Include boundaries and separate CMake shared-library links | 68 files checked, all seven layers linked |
| Release CMake and CTest | 6 of 6 passed |
| Strict Make build and CPU suite, 8 threads with KV consistency checks | 518,733 checks passed |
| Metal-enabled suite, 8 threads with KV consistency checks | 8,408,473 checks passed |
| Python suite including bindings, golden, Hugging Face and CLI tests | 647 passed |
| CPU AddressSanitizer with UndefinedBehaviorSanitizer, then ThreadSanitizer | 503,560 checks passed in each build |
| AddressSanitizer and UndefinedBehaviorSanitizer golden and CLI tests | 152 passed |
| Induction example | 100 training steps, export, head analysis and circuit analysis passed |

A separate local comparison built `d1620f4` and `49df43e` with identical
compiler flags. For each device it serialized tensor ranks, shapes and float data
from the seven `configs()` fixtures in `tests/unit/common.h`, each in fp32 and
fp16 with model seed 77. It checked full and resumed logits, activations, K/V,
selected and repeated rows, prefixed prompts, ablation and exact and mixed
patching. The two builds matched byte for byte on **3,430 tensors per device**,
including **224 raw and normalized patch matrices**. CPU and Metal were each
compared with their own pre-refactor output.
