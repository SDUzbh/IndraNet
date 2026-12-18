# Architecture

[Back to the README](../README.md)

The engine, tfi, is one library built from layers. Each layer may use only the layers below it.
The command line (`tools/indra.cpp`) and the Python bindings (`python/tfi/_tfi.cpp`) are thin
drivers over the public API in `include/tfi/`. `TransformerModel::load` reads a safetensors file with
the model config in its metadata, written by `indranet.export` or the Hugging Face converter
(`python/indranet_hf`). C++ callers can also construct a `TransformerModel` from a config and a map of tensors.

## Layers

| Layer | Directory | What it holds | May use |
|---|---|---|---|
| support | `src/support/` | JSON, fp16 conversion, vector math, precision diagnostics, threading (`parallel.h`), settings and config files (`settings.h`) | nothing |
| text | `src/text/` | UTF-8, Unicode tables, the split-pattern regex, tokenizers | support |
| core | `src/core/` | tensors, the float32 matrix multiply and symmetric eigen-decomposition (`gemm.h`), the memory kept for captures (`buffers.h`), weights (fp32 and fp16, memory mapping), configs, safetensors files | support |
| backend | `src/backend/` | GPU interface (`backend.h`), shared operations (`backend.cpp`), Metal implementation (`metal/`), chunked GPU work, device selection (`device.cpp`) | core, support |
| model | `src/model/` | Transformer inference and gradients (`transformer/`), sparse autoencoders and transcoders (`sparse/`), linear probes (`probe/`) | backend, core, text, support |
| analysis | `src/analysis/` | logit lens, Jacobian lens (`jlens.cpp`), DLA, patching, attribution and mixed patching, ablation, circuits | model and below |
| generation | `src/generation/` | sampling, `generate`, speculative decoding, the prompt-cache runtime | analysis and below |

`PUBLIC_OWNER` in [check_layers.py](../tools/check_layers.py) assigns each
public header to a layer. For example, `device.h` belongs to support because
it declares `set_num_threads`. The backend implements its `set_device` function.
Internal headers live next to their sources and are included by path (`"model/transformer/ops.h"`). Those
paths are never part of the public API.

### Model implementations

- [TransformerModel](../include/tfi/transformer.h) consumes tokens or residual rows.
  [transformer/](../src/model/transformer/) owns the blocks and hooks, row execution,
  KV storage, batch planning, placement, gradients and GPU lowering.
- [SparseModel](../include/tfi/sparse.h) consumes activation rows.
  [sparse/](../src/model/sparse/) loads a trained SAE or transcoder. Its
  [execution code](../src/model/sparse/execution.cpp) uses the core CPU products
  or the backend's `Gpu::linear` and `Gpu::Seq::linear_t`. Model copies share
  weights and a lazy GPU context. Each dense GPU decode has its own recorder.
  One feature-major decoder supports dense products, parallel CPU sparse
  reconstruction and individual feature deltas for transformer hooks.
  [Training](sparse.md) stays in `python/indranet/sparse/`.
- [ProbeModel](../include/tfi/probe.h) maps activation rows to class scores or
  regression values. [Probe training](probes.md) fits one affine map in Python.
  [Native inference](../src/model/probe/) applies that map to rows supplied by
  the caller. The model stores the hook name so callers can capture the same
  activation used for training.

All three implementations use the core tensor and safetensors APIs. The
sparse encoder and probe share [affine products](../src/model/affine.cpp),
including input checks, file validation, batch sizing, device choice and
GPU retries. The sparse model alone selects active features and decodes them.
On the training side, [activation capture](../python/indranet/_activations.py)
selects token rows and batches them for both learners. Each learner supplies
its targets and loss.

### How callers reach the transformer

The public headers describe the available operations. The internal components
below keep token policy and analysis metrics separate from how a pass runs.

| Request | Caller | Model path |
|---|---|---|
| Decode one stream | `generate` → `DecodeRuntime::next` | `forward_cached` with one KV cache |
| Decode several streams | `generate_batch` | `forward_cached` with a KV batch and one hook set per active stream |
| Verify draft tokens | `Speculative::advance` | Cached forward, then truncation, `rerun_cached` or `rerun_final` as needed |
| Read a logit or Jacobian lens | `lens.cpp`, `jlens.cpp` | Capture or reuse residuals → `run_vocabulary` |
| Attribute a logit to components | `attribution.cpp` | Capture or reuse activations → `run_layer_projections` |
| Patch selected sites or ablate heads | `patching.cpp`, `ablation.cpp` | `run_job` → planned segments → `Forward` |
| Estimate patch effects from gradients | `patching.cpp` | `run_gradient_job` → individual or stacked gradient passes |
| Score attention paths or weight circuits | `attention.cpp`, `circuits.cpp` | Captured patterns or weight products through `run_weights_job` |

In [analysis](../src/analysis/), `analysis.cpp` holds common metrics and
per-prompt row selection. Each algorithm chooses its hook points, interventions,
pruning and reductions. For example, mixed patching ranks estimates and submits
only the selected sites for exact verification. The model schedules both jobs.

In [generation](../src/generation/), `generate.cpp` owns the public loops.
`runtime.cpp` owns a single stream's prompt cache, confirmed tokens and delivery.
`speculative.cpp` borrows that session's KV cache and sampler for proposals,
acceptance and repair. Only speculative sessions allocate draft state.
`sampling.cpp` supplies the sampler and shared `StopRules`. A stop token appears
in the output and trace before its stream retires. Batch sampling keeps the
original prompt index for the seed even after earlier streams finish.
`TraceRecorder::attach` in `trace.h` registers observations after user edits.

## How the layers are checked

Both checks read the layers from `CMakeLists.txt` (`TFI_LAYERS`, `tfi_deps_<layer>`).

- **Include checks** in `tools/check_layers.py` (the CTest test `layers`) verify that each local include in
  `src/` and `include/tfi/` stays within its layer or below. They also reject direct
  includes of transformer planner and placement headers in analysis.
- **Link checks** use `-DTFI_CHECK_LAYERS=ON`. CMake builds each layer as a shared library linked
  only to the layers below it. A call into a layer above then fails to link, even when the caller
  declared the function itself. CI builds this on pushes to `main` and on pull requests.

```bash
python3 tools/check_layers.py
cmake -S . -B build-layers -DTFI_CHECK_LAYERS=ON -DTFI_BUILD_TOOLS=OFF && cmake --build build-layers
```

Make and CMake pick up `.cpp` files in a layer's directory and one directory below it.
CMake rejects sources at those depths outside the registered layers.
Nested backend sources such as `src/backend/metal/metal.mm` are listed explicitly in both builds.

## Transformer execution

`TransformerModel` defines embeddings, blocks, normalization and unembedding. `detail::Forward`
in [execution.h](../src/model/transformer/execution.h) describes one pass. A `Segment` borrows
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
runs `TransformerModel::run_rows` and collects the requested output. Public logits expose every
row to `hook_final` before selection. Internal patch jobs can ask for just the last
logits and omit unused work after the last attention if no later hook needs those rows.
For a logit difference, `Job::logit_tokens` selects the two unembedding rows
once per job. The executor requests `last_final` and applies the selected
weights and final logit softcap to each batch. Log-probability metrics still
use the full vocabulary for normalization.
Ablation can take normalized residuals and unembed them later. Internal callers
with a prepared layout pass `last_logits` or `final_rows` to `Forward::blocks`.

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

`StateView` maps each segment to a source. `RowBatch::start` gives the length of
the visible history independently of the source's capacity. Host sources pair `KVRef`
keys and values by layer. On the GPU the same index selects a `GpuKV` region.
`ActivationCache` stores observations. Patching borrows its baseline K/V without
prefilling again. `KVCache` and `KVBatch` own persistent state. After user hooks,
cached computations round K/V to the storage precision before attention, even
for a read-only suffix. CPU writes are staged and validated before commit.

A speculative overwrite keeps the stored tail for replay. `size()` still describes
stored positions. `valid_` marks the usable prefix and `stale_from_` records the
lowest block affected by an overwrite. Repair stale positions in order, starting
at that block or earlier, or truncate the tail. Until then, an append or a token
suffix that would read the whole cache is rejected. A planned residual pass can
still read any shorter prefix within `valid_`.
Generation controls replay, truncation, sampling and the `PromptCache` lifecycle.
A change confined to `hook_final` uses `rerun_final` to unembed one row and
leaves every cache entry valid.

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

The model owns GPU cache layout in [kv.h](../src/model/transformer/kv.h). `GpuKV` holds K/V buffers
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
folders. Metal (`src/backend/metal/`) is the current implementation. Both builds
enable it by default on macOS 26 with the macOS 26 SDK or newer. To omit Metal
from a fresh build, use `make METAL=0` or configure CMake with `-DTFI_METAL=OFF`.

`Gpu::create` tries the compiled backends at runtime. `TFI_BACKEND=metal` selects
Metal and `TFI_BACKEND=none` disables discovery. Requesting an unbuilt name
raises an error during discovery. The device policy is separate. The default
is `Device::Both`, or `Device::Cpu` with `TFI_NO_GPU=1`. An explicit `set_device`
overrides that default. `Device::Gpu` requires a working device.

Only a backend's folder may include its GPU API's headers. Only `src/backend/`
and the CPU linear algebra in `src/core/tensor.cpp` may test `TFI_WITH_METAL`
or `TFI_USE_ACCELERATE`. The layer checker enforces these boundaries.

`TFI_BACKEND=metal build/tfi_tests --group gpu` checks a Metal build against CPU
results. Registry, chunking and placement tests run even without GPU hardware.
Device comparisons require an available GPU. The analysis group
also exercises shared prefixes, cached joins and speculative repair on each
available device.

## The planner and the job executor

In [planner.cpp](../src/model/transformer/planner.cpp), `plan_prompts` keeps consecutive
prompts together under the configured row limit. With all logits requested,
the default limit also accounts for logit memory. A positive `max_rows` overrides
both limits. A longer prompt runs alone. For patching and ablation, `plan_job`
packs items by layer and row count, asks placement once per job and schedules
the most expensive batches first.
Patching may fill a batch with sites from successive layers. `RowBatch::join`
records each segment's entry block. Earlier blocks operate on the active rows
only. The analysis selects the sites and prunes impossible effects.

`run_job` in `src/model/transformer/jobs.cpp` builds a forward request for each planned batch
and runs independent batches in parallel. `JobBatch` makes the planner's item order
and the execution layout available to the caller. Ordinary prompt captures run
after shared edits and before local edits. Pattern captures include both shared
and local masks. Job captures observe the edited segment.
`Hooks::add_segments` in [hooks.cpp](../src/model/transformer/hooks.cpp)
translates local rows and can combine compatible exact-name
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

`run_gradient_job` takes the clean and corrupted baselines, interpolation
hooks and the metric derivative. When the first gradient step runs on the
CPU, it can supply the corrupted baseline. A GPU gradient pass uses FP32
inputs even with FP16 weights, so a separate forward pass preserves the
baseline precision in that case. The executor runs independent steps in
parallel and submits stacked GPU batches in sequence to limit memory use.
Each batch reuses the forward layout and input preparation, then calls
`gradients_rows`. Analysis averages gradients in step order.
For last-position metrics, large GPU batches gather one final residual per
segment and run the unembedding and its backward product in chunks bounded by
`batching.logits_bytes` and `gpu.chunk_flops`. They reuse the logits buffer
for derivatives. Callbacks still see one row at a time in segment order.
Small products and single segments keep the per-segment CPU calculation.

`run_with_cache` and `capture_sequence` share the usual single-sequence
request. Full captures use the activation store after any edits, including
attention patterns when requested. The lens grid keeps every position.
Single-position DLA and the logit and Jacobian lenses select one capture row.
These analyses request zero output logits from the forward pass.

### Projection execution

[projection.cpp](../src/model/transformer/projection.cpp) runs products on
rows supplied by the caller. The planner sets chunk and tail sizes, and
placement decides GPU eligibility. Forward, gradient and lens paths share
the CPU unembedding operation or record the GPU product into the enclosing
pass with `record_unembed`. The enclosing pass controls input precision,
submission and when to apply the logit softcap.

`run_vocabulary` and `run_layer_projections` use `projection_chunks` to prepare
rows, reuse GPU buffers and submit FP32 products. A single `Gpu::Seq` stays on
the submitting thread. Slot 0 holds the input. Layer projections consume
their outputs in order before the next chunk starts.

All lens readouts use `run_vocabulary`. Single-prompt and generation trace
readouts stay serial on the CPU. Batch and grid readouts can stack groups
and process independent rows in parallel. The chunk size respects 256 rows,
`batching.max_rows` and the shared logit byte limit, with a minimum of one
row. GPU vocabulary products also respect `gpu.chunk_flops`. `VocabularyRows`
keeps each group's original multiply size separate from these limits so a
short chunk cannot switch between direct dots and GEMM and change token ranks.

Lens Grid and batched Logit Lens can prepare the next input independently of
the previous readout. When multiple GPU chunks are needed, more than one CPU
worker is available and two full chunks fit in `batching.logits_bytes`, the
planner selects two output slots. While the GPU writes one, the CPU reads
the other for softcap, softmax, token selection and ranks. The executor waits
for that readout before starting the next one or reusing its slot. Otherwise
it uses one output slot and keeps the same chunk size.

If a GPU submission fails, the previous readout finishes before the buffers
are released. Mixed mode computes the failed chunk from its prepared input
on the CPU and keeps later chunks on the CPU. GPU-only mode propagates the
error. Neither mode retries a callback.

Direct logit attribution stacks the directions after applying each prompt's
own final norm scale. `run_layer_projections` reads each
layer's output projection once per chunk,
using CPU matrix multiplication or `Gpu::Seq::linear_t` for all layers in one
submission. The fitted Jacobian lens also batches selected token directions.
Its matrix can have a shorter lifetime than the model, so `project_external`
stages it once per GPU call in a `Gpu::Batch` outside the model's weight cache.
Both projections keep FP32 inputs and outputs with either FP16 or FP32 weights.

### Attention and circuits

Two-hop head scoring packs the writer and reader attention probabilities
for each intermediate position into tiles. The CPU multiplies these tiles
with double accumulation, using Accelerate where available. Only pairs
with the writer in an earlier layer compete for the top five. A tie at
or above the cutoff uses the full sort to preserve the original ordering.

`run_weights_job` handles independent weight products and repeats a pass in
float32 on fp16 overflow. `tools/check_layers.py` keeps row-level execution out
of `src/analysis/`.

## CPU or GPU

[placement.h](../src/model/transformer/placement.h) declares the placement rules and
[placement.cpp](../src/model/transformer/placement.cpp) implements them. The model and
analyses share these rules so that, for example, attribution patching can use
the same clean and corrupted baselines as exact patching.

In the default `Device::Both` mode, `gpu_rows(m, fp16)` gives a row threshold.
Divide the [row work setting](settings.md#placement) for the multiply precision
by the average number of matrix weights per block, round up and clamp to
`[1, placement.gpu_min_rows]`. With the defaults, a model with 10 million such
weights per block has a threshold of 100 rows. Placement also depends on the pass.

- A single forward pass normally needs enough rows and enough total work to
  start the GPU. Once started, it can also take shorter passes of at least two
  rows based on layer size or work per layer. With `placement.gpu_start=1`,
  models at or above `placement.decode_weights` use these rules from the start.
  The first call with one empty `KVCache` follows the single-pass rule.
- Continuations, `KVBatch` calls, `prefill` and `run_batch` can use the GPU when
  either the row threshold or `placement.decode_weights` is met. The fused path
  requires GPU attention support for every layer and includes the requested
  logits. A full pattern callback on a single continuation uses CPU attention.
- Patching and ablation count the work of eligible batches toward GPU startup.
  Blocks can run on the GPU while attention runs on the CPU. For a separate
  batched unembedding, `placement.gpu_unembed_rows_fp32` normally keeps float32
  work on the CPU. GPU-only mode bypasses this threshold.
- `run_with_gradients` uses single-pass placement. Attribution steps have their
  own batch plan, counting a forward and backward pass as three forward passes
  for startup. Jacobian lens pullbacks count rows across all directions.

`gpu_lowering.cpp` records blocks and their backward passes as `Gpu::Seq`
operations using the same weights and config as the CPU. The
[unit tests](testing.md) compare the paths. The backend reports device
capabilities through `Gpu::caps` and separate attention kernel queries.

### Hooks on the GPU

`Hooks::device_steps` preserves the order of captures and declarative
interventions. Captures can copy into a slot for asynchronous delivery.
A callback that can change an activation stops the GPU pass at that point,
reads the activation to the host and sends the result back. A declarative
edit uses `edit` or, for a projection, `project`. The latter gathers the
selected spans, computes c = Qᵀ(x − t) and Q c with two float32 multiplies,
then writes the result back.

`Hooks::at_positions` translates sequence positions into local rows, taking
each segment's cached prefix into account. In a batch, put position-based
edits in the per-sequence hooks. `Hooks::add_segments` maps them into the
stack and restricts masks and callbacks to each sequence.

At `attn.hook_pattern`, the GPU can apply a mask without storing the full
pattern. The `attention_mask` operation recomputes the affected row and head
outputs, excluding masked keys from the weighted sum while keeping them in
the softmax denominator. The CPU zeroes their weights after softmax.
`Hooks::add_pattern_rows` and `run_batch` can capture selected queries over
all keys, including prefix keys. The GPU's `attention_rows` operation computes
those rows from Q and K, and the capture receives them with masks applied.

Stores reuse matching entries in an existing cache. The Python bindings
return released activation arrays through `tfi::recycle`. The pool in
[core/buffers.h](../src/core/buffers.h) retains up to
`memory.capture_pool_bytes` for subsequent captures of the same size.
