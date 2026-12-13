# Architecture

[Back to the README](../README.md)

The engine, tfi, is one library built from layers. Each layer may use only the layers below it.
The command line (`tools/indra.cpp`) and the Python bindings (`python/tfi/_tfi.cpp`) are thin
drivers over the public API in `include/tfi/`. Models reach the engine only as files: safetensors
and a config, written by `indranet.export` or the Hugging Face converter (`python/indranet_hf`).

## Layers

| Layer | Directory | What it holds | May use |
|---|---|---|---|
| support | `src/support/` | JSON, fp16 conversion, vector math, what limited precision did and its messages (`numerics.h`), threads (`parallel.h`: `parallel_for`, `side_by_side`; `set_num_threads`), the engine's settings and their config files (`settings.h`) | nothing |
| text | `src/text/` | UTF-8, Unicode tables, the split-pattern regex, tokenizers | support |
| core | `src/core/` | tensors, the float32 matrix multiply and symmetric eigen-decomposition (`gemm.h`), the memory kept for captures (`buffers.h`), weights (fp32 and fp16, memory mapping), configs, safetensors files | support |
| backend | `src/backend/` | the GPU backend interface (`backend.h`: `Gpu`, the op programs `Gpu::Seq` records, `Gpu::Batch`), its backend-neutral side (`backend.cpp`), each backend in a folder of its own (`metal/`), chunked GPU work, the device setting (`set_device`) | core, support |
| model | `src/model/` | Model math and named hooks (`model.cpp`), forward requests and row mapping (`execution.cpp`), KV storage (`kv.cpp`), backward math (`grad.cpp`), GPU lowering (`gpu_lowering.cpp`), prompt and analysis adapters (`batch.cpp`, `jobs.cpp`), planning and placement | backend, core, text, support |
| analysis | `src/analysis/` | logit lens, Jacobian lens (`jlens.cpp`), DLA, patching, attribution and mixed patching, ablation, circuits | model and below |
| generation | `src/generation/` | sampling, `generate`, speculative decoding, the prompt-cache runtime | analysis and below |

Each public header belongs to the layer that implements it: `json.h`, `device.h`, `numerics.h` and `settings.h` to support,
`tokenizer.h` to text, `tensor.h`, `weight.h`, `config.h` and `safetensors.h` to core,
`model.h` and `batch.h` to model, `analysis.h` and `jlens.h` to analysis, and `generate.h` and `runtime.h` to generation.
Internal headers live next to their sources and are included by path (`"model/ops.h"`). Those
paths are never part of the public API.

## How the layers are checked

Two checks back each other up. Both read the layers from `CMakeLists.txt` (`TFI_LAYERS`,
`tfi_deps_<layer>`):

- **Includes:** `tools/check_layers.py` (the ctest test `layers`) checks that every `#include` in
  `src/` and `include/tfi/` stays within its layer or below.
- **Links:** with `-DTFI_CHECK_LAYERS=ON`, CMake also builds each layer as a shared library linked
  only to the layers below it. A call into a layer above then fails to link, even when the caller
  declared the function itself. CI builds this on every push.

```bash
python3 tools/check_layers.py
cmake -S . -B build-layers -DTFI_CHECK_LAYERS=ON -DTFI_BUILD_TOOLS=OFF && cmake --build build-layers
```

A new source file goes in its layer's directory, and CMake and make pick it up there. A file
anywhere else in `src/` stops CMake with an error.

## Model execution

`Model` defines embeddings, blocks, normalization and unembedding. `detail::Forward`
in [execution.h](../src/model/execution.h) describes one pass. A `Segment` borrows
tokens or residual rows, or owns a residual tensor. It specifies its first position,
length, first block, hooks, history source and requested rows. `Forward::layout` maps
the segments to one `RowBatch`. The same layout drives embedding positions, edits,
attention, captures, logits and cache writes.

| Caller | Input | History and update |
|---|---|---|
| `forward`, `forward_from` | Tokens or residuals at a block boundary | Discard |
| `run_batch` | A planner slice of prompts | Discard, with optional read-only prefixes |
| `prefill`, `forward_cached` | Active token lists | Append to each sequence, including when no logits are requested |
| `forward_after` | Suffixes | Read a prefix by index, discard new K/V |
| Exact or mixed patching | Residuals starting at the affected layer and token | Read observed baseline K/V through the preceding position |
| Ablation and means | Residuals or reference tokens | Discard |
| `rerun_cached` | One residual row | Overwrite that position from the selected block onward |
| Internal planned pass with `Forward::use` and a `KVBatch` | Segments in entry-layer order | Read shared prefixes of independent lengths or repair distinct regions |

`Forward::run` maps hooks, prepares storage and calls `Forward::blocks`. That function
runs `Model::run_rows` and collects the requested output. Public logits expose every
row to `hook_final` before selection. Internal patch jobs can ask for just the last
logits and omit unused work after the last attention if no later hook needs those rows.
Ablation can take normalized residuals and unembed them later. `forward_rows`
and `forward_rows_final` are adapters for already stacked residuals.

For a read-only `run_batch` with captures, no logits and no external hooks,
`RowBatch::stop` is the exclusive block limit. An embedding alone runs zero
blocks. A request for `hook_final` retains the final norm. Later layers' RoPE
context limits still apply. Prefill and repair always finish every required block.

Exact, mixed and attribution patching truncate their baseline inputs at the
predictor. They capture full activations and unembed one row. An attribution
step seeds the backward pass on that row and propagates through all positions.
Arbitrary `run_with_gradients` callbacks still receive the full logits matrix.
Computing a one-row matrix product can round differently from selecting a row
after a full product. A small clean–corrupt gap can amplify that difference in
normalized patch effects.

`StateView` maps a segment to one source. Its `start` in the row layout limits the
visible history independently of the source's capacity. Host sources pair `KVRef`
keys and values by layer. On the GPU the same index selects a `GpuKV` region.
`ActivationCache` stores observations. Patching borrows its baseline K/V without
prefilling again. `KVCache` and `KVBatch` own persistent state. After user hooks,
cached computations round K/V to the storage precision before attention, even
for a read-only suffix. CPU writes are staged and validated before commit.

A speculative overwrite keeps the stored tail for replay. `size()` still describes
stored positions. `valid_` marks the usable prefix and `stale_from_` records the
lowest block that must be repaired next. Appending across a stale tail is rejected.
Generation controls replay, truncation, sampling and the `PromptCache` lifecycle.
A change confined to `hook_final` uses `rerun_final` to unembed one row and
leaves every cache entry valid.

See the [execution audit and call graphs](model-execution.md) for the migration
and remaining special cases.

## GPU backends

The model and the analyses reach a GPU through [backend.h](../src/backend/backend.h).

- `Gpu` provides matrix multiplies (`linear` and `linear_many`) and reports
  device capabilities, including support for different attention head sizes.
- `Gpu::Buffer` holds persistent device data. A pass binds it to a free slot with
  `Gpu::Seq::bind`. A read-only binding rejects writes by recorded operations.
- `Gpu::Seq` records operations for a submission, including normalization,
  attention, backward operations and KV writes. Each `Gpu::Seq::Op` names the
  slots it uses. Metal uses `Gpu::Seq::reads` and `writes` to plan FP16 outputs.
- `Gpu::Batch` runs independent multiplies and reductions in chunks.

The model owns GPU cache layout in [kv.h](../src/model/kv.h). `GpuKV` holds K/V buffers
for each layer and one region-offset table for all layers. `KVBatch::reserve` gives
prefill and generation a size hint. Each pass gets a private `Gpu::Seq` for the
operation list, scratch buffers and capture slots. Metal retains bound buffers until
the recording is released and pools scratch separately. A transient `run_batch`
pass can use the same fused schedule without allocating persistent K/V.

For exact patch jobs with GPU attention, the first batch needing a prefix
uploads the observed FP32 keys and values once. Other batches in the job bind
those buffers read-only, each with its own workspace and layer joins. The
baseline and new rows keep their original precision even with FP16 weights.
Serial jobs and parallel jobs that fit in one wave can fuse blocks. With more
batches than workers, parallel jobs submit by block so their work can interleave.
Both schedules retain last-row pruning. Batches running attention on the CPU
borrow the original host observations, including in hybrid placement.

Several `forward_after` or prefixed `run_batch` calls can read the same
`KVBatch` concurrently. A per-batch mutex protects lazy copies between devices
and consistency checks. Each pass pins its selected storage in `StateView` and
runs outside that lock. Give each pass its own capture destinations. Updates,
resizing, copying and direct access to the underlying caches require exclusive
access. A standalone `KVCache` retains its single-caller contract.

### Cached Layer Join

A planned request can read existing histories at different positions or overwrite
stored rows starting at different blocks. Each layer uses the active prefix of
the ordered segments. That prefix controls RoPE length checks, QKV, FP16 rounding,
attention tiles, masks, pattern captures and writeback. The GPU copies late
residuals from `kJoin` immediately before their entry block. One uninterrupted
cached pass records all blocks and the requested logits in a single submission.
Hook callbacks and full capture banks can split a pass. An interrupted joined
block finishes before a later block can reuse scratch needed for FP32 retry.

A read-only request can refer to the same region repeatedly. An overwrite
requires one writer per region and existing KV at every affected position.
Each writer invalidates its own tail before device writes. Only successfully
completed rows become valid. CPU fallback stages the active rows at each layer
and writes each segment from its entry layer onward. A new position still needs
KV from every block, so ordinary append starts at block zero.

### Backend selection and verification

Backends implement [backend_impl.h](../src/backend/backend_impl.h) in their own
folders. Metal (`src/backend/metal/`) is the current implementation. `Gpu::create`
selects a device at runtime. Set `TFI_BACKEND` to its name or `none` for CPU.
Only a backend's folder may include its GPU API's headers. Only `src/backend/`
and the CPU linear algebra in `src/core/tensor.cpp` may test `TFI_WITH_METAL`
or `TFI_USE_ACCELERATE`. The layer checker enforces these boundaries.

`TFI_BACKEND=<name> build/tfi_tests --group gpu` checks the backend against CPU
results. GPU tests are skipped when a device is unavailable. The analysis group
also exercises shared prefixes, cached joins and speculative repair on each
available device.

## The planner and the job executor

`src/model/planner.h` keeps consecutive prompts together under the configured row
and logit limits. For patching and ablation, `plan_job` instead groups items by
cost, asks placement once per job and schedules the most expensive batches first.
Patching may fill a batch with sites from successive layers. `RowBatch::join`
records each segment's entry block. Earlier blocks operate on the active rows
only. The analysis selects the sites and prunes impossible effects.

`run_job` in `src/model/jobs.cpp` builds a forward request for each planned batch
and runs independent batches in parallel. `JobBatch` makes the planner's item order
and the execution layout available to the caller. Prompt captures run after
shared edits and before local edits. Job captures observe the edited segment.
`Hooks::add_segments` translates local rows and can combine compatible exact-name
edits across disjoint segments. It preserves the ordering of callbacks, captures,
masks and edits within each segment.

The Python bindings validate hook dictionaries and capture names against
one lazy, model-specific name set per call. The GPU can pack sparse rows
directly into the asynchronous capture slot when the batch collector is the
only observer at that point in the edit sequence. `CaptureRows` maps the
selected rows back to each active segment in caller order, including empty
and repeated selections. Q, K and V are transposed to heads-first on delivery.
Sparse captures, selected logits and last-block pruning use `Gpu::Seq::gather`.
It skips empty selections, copies contiguous ranges and uses one Metal dispatch
for other row lists.
Callbacks and stores that need the whole activation keep the full path.
Attention patterns use the separate query-row operation described below.

`run_gradient_batches` reuses the layout and input preparation, then calls
`gradients_rows` with the activations needed for backward computation.
`run_weights_job` handles independent weight products and repeats a pass in
float32 on fp16 overflow. `tools/check_layers.py` keeps row-level execution out
of `src/analysis/`.

## CPU or GPU

Every rule that chooses between the CPU and the GPU for a pass lives in `src/model/placement.h`:
- single passes;
- cached and generated passes;
- the linear layers, unembedding, blocks and attention of batched passes;
- gradient passes;
- whether attribution patching's gradient runs use the GPU;
- the Jacobian lens's backward passes.

Analyses and the model ask placement instead of comparing sizes themselves. That way, passes that
must agree are always placed alike. Attribution patching's clean and corrupted runs are one
example: their metrics must equal exact patching's, bit for bit.

The rules weigh a pass's size against the model's. A pass goes to the GPU from `gpu_rows(m, fp16)` rows: 256
(`placement.gpu_min_rows`), or fewer for a model whose layers are large enough that the rows times one layer's
weights reach `placement.gpu_row_work_fp16` (or `_fp32`). Models of up to about 4M weights a layer keep the 256; a
12x768 model starts at 142 rows, Llama 3.2 1B at 17, Qwen3 4B at 10, Qwen3 8B at 6. Batched passes with float32 multiplies unembed on the CPU (`placement.gpu_unembed_rows_fp32`), where
MPS was 3 times slower.

The thresholds the rules compare against are settings ([settings.md](settings.md)): numbers a config file can change
without rebuilding, listed in `src/support/settings.h` and read where they are used (`gpu_min_rows`, `gpu_min_work`
in placement.h). The GPU's capabilities (`Gpu::caps`, which kernels a head size can use) stay in `src/backend/`. The tests' switches for these rules (`set_gpu_attention` and the
others) are in placement.h too.

The GPU computes what the CPU computes. `gpu_lowering.cpp` records each block, and its backward
pass, as `Gpu::Seq` operations, from the same weights and config as `Model::block` and grad.cpp's
backward pass. The unit tests hold the two to each other (see [testing.md](testing.md)).

Hooks reach a GPU pass in two ways. Captures with no hook function (`Hooks::add_store`, `run_with_cache`) and
declarative interventions (`Hooks::add_intervention`) become ops of the pass (`Hooks::device_steps`): a capture is
a copy into a capture slot, handed to the store after the run on another thread while the next layer runs; an
intervention is the backend's `edit` op, or its `project` op for a projection (`Intervention::Op::project`: the
rows' spans gathered, c = Qᵀ(x − t) and Q c by two fp32 multiplies, written back). An attention mask
(`Intervention::Op::mask` at hook_pattern) is no edit of a pattern, which a GPU pass doesn't make: attention runs as
always, then the `attention_mask` op makes the masked (row, head) pairs' output again, the masked keys left out of
the weighted sum but kept in the softmax's sum; on the CPU the weights are zeroed in each attention path. A batched
pass's per-sequence hooks (`forward_cached` with one `Hooks` per sequence: `run_batch`'s `prompt_hooks`,
`generate_batch`) join the pass's own (`Hooks::add_segments`): interventions on their sequence's rows, masks in its
positions, hook functions and captures on a slice of its rows. Interventions given sequence positions
(`Intervention::positions`) become ones given rows where a pass is set up (`Hooks::at_positions`: forward from 0,
forward_cached from the cache's length, each segment of a batched pass from its start), left out of a pass that runs
none of them. Some rows of a pattern (`Hooks::add_pattern_rows`,
`run_batch`'s captures of hook_pattern) are made apart from the attention, from q and k for those rows alone: on
the CPU per row, on the GPU by the `attention_rows` op into a capture slot, masks applied as it is handed over. The store's memory is reused (core/buffers.h): a cache passed again is
refilled in its entries' memory, and memory given back (`tfi::recycle`; the Python bindings give back the arrays of
activations once dropped) is kept mapped, up to `memory.capture_pool_bytes`, for the next captures of its size. A hook function instead ends the run at its hook point, reads the
activation to the host and uploads what the function leaves, which costs a round trip per hook point (and on a
device with memory of its own, a copy each way).
