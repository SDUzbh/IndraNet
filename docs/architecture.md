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
| model | `src/model/` | `Model` and its hooks; the CPU forward pass and KV caches (`model.cpp`); the backward pass (`grad.cpp`); the GPU lowering of batched and gradient passes (`gpu_lowering.cpp`); many prompts per pass (`batch.cpp`); the planner, which cuts a job of many passes (prompt lists, patching, ablation, attribution's steps) into row batches (`planner.cpp`), and the job executor that runs them for the analyses (`jobs.cpp`); where each pass runs (`placement.cpp`) | backend, core, text, support |
| analysis | `src/analysis/` | logit lens, Jacobian lens (`jlens.cpp`), DLA, patching, attribution and mixed patching, ablation, circuits | model and below |
| generation | `src/generation/` | sampling, `generate`, speculative decoding, the prompt-cache runtime | analysis and below |

Each public header belongs to the layer that implements it: `json.h`, `device.h`, `numerics.h` and `settings.h` to support,
`tokenizer.h` to text, `tensor.h`, `weight.h`, `config.h` and `safetensors.h` to core,
`model.h` to model, `analysis.h` and `jlens.h` to analysis, and `generate.h` and `runtime.h` to generation.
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

## GPU backends

The model and the analyses reach a GPU only through `src/backend/backend.h`:
- `Gpu`: a backend's matrix multiplies (`linear`, `linear_many`) and what it offers (`caps()`, which attention
  kernels a head size can use);
- `Gpu::Seq`: an op program of whole layers (linear, norm, activation, RoPE, attention and their backward passes,
  KV appends), recorded backend-neutrally and handed to the backend to run as one submission, the residual
  stream staying on the device in slots the CPU reads and writes between runs. Each operation is a struct of its
  own with named slots (`Gpu::Seq::Op`, a `std::variant`), and `Gpu::Seq::reads` / `writes` give the slots it
  reads and writes, for a backend's scheduling (Metal plans its fp16 outputs from them);
- `Gpu::Batch`: independent multiplies and reductions, run in chunks (`chunks.h`);
- `GpuKV`: a KV cache's copy on the device, or a `KVBatch`'s: every sequence's keys and values in one buffer per
  layer, a region each, sized to what the sequence will hold (`KVBatch::reserve`: run_batch's tokens,
  generate_batch's prompt and `max_new_tokens`, prefill's prompts) or what it holds and room to grow.

A whole sequence's pass (forward, run_with_cache), and a KV cache's, with attention on the device is one submission,
the final norm and unembedding included: the residual stream rotates through four slots, a layer never writing one
that the run it is in read first (a run ends early when a hook function stops the pass or the capture slots fill),
so a run repeated in float32 (fp16 out of range) finds what it read. Other passes run a submission per block, the
CPU's attention or hooks in between. Suffixes (`Model::forward_after`, `run_batch` with a prefix from `prefill`) are
a `KVBatch` pass that reads the batch and appends nothing: several segments may read one sequence's region, each
computing only its own rows.

A backend implements the side in `backend_impl.h` in a folder of its own. Metal (`src/backend/metal/`) is the
only one so far; `Gpu::create` picks the first one built that finds a device (`TFI_BACKEND` names one, or
`none`), and with none every pass runs on the CPU. Only a backend's folder may include its GPU API's headers
(`tools/check_layers.py` checks it), and only `src/backend/` and the CPU's linear algebra (`src/core/tensor.cpp`)
may test the platform macros (`TFI_WITH_METAL`, `TFI_USE_ACCELERATE`): the rest asks at runtime (`Gpu::create`,
`Gpu::any_built`). The CPU is the reference every backend is tested against: a backend passes the `gpu` group
(`TFI_BACKEND=<name> build/tfi_tests --group gpu`), which skips its GPU tests in a build without one.

## The planner and the job executor

Jobs of many passes go through one planner, `src/model/planner.h`: a list of prompts (`run_batch`), exact
patching of the residual stream or of heads, head ablation and reference means, and attribution patching's steps.
A job is a set of items, each a run of rows from a layer to the last (a prompt, a patched position or head, a step).
The planner packs them into row batches of at most the job's setting (`batching.max_rows`, `patching.*_batch_rows`),
most expensive first, and asks placement once per job whether the batches go to the GPU. Patching's batches take
sites of several layers when one layer's leave room (short prompts, chosen sites): each pass's rows join the
batched pass at their own layer (`RowBatch::join`; the layers before run without them).

The analyses don't run those batches themselves: the job executor (`src/model/jobs.h`) does. An analysis describes
each pass in its own terms (the layer and position it starts at, its input rows, its interventions on its own rows,
the run it branches from) and what it wants back (the last row's logits, the rows after the final norm, captured
activations, gradients); `run_job` plans the batches, chooses the device and fp16 multiplies, stacks the rows,
moves the interventions to them, runs the batches in parallel and hands each pass its output
(`run_gradient_batches` for attribution patching's steps). Analyses with no row batches (composition scores) give
`run_weights_job` their multiply-adds: it chooses the GPU and repeats a run in float32 when fp16 overflows.
`src/analysis/` names no row batch or row pass (`tools/check_layers.py` checks it).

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
