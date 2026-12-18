# Building and the APIs

[Back to the README](../README.md) · [C++](#c-api) · [Python](#python-bindings) · [Hook shapes](#hook-shapes) · [Batches](#batches-and-prefixes) · [Analysis](#analysis)

Use `tfi` to run and inspect an exported model. The separate
[`indranet` package](../python/README.md) builds and trains PyTorch models.
The [converter](../python/indranet_hf/README.md) accepts supported Hugging Face checkpoints.

## Build

Run these commands from the repository root. Choose the targets you need.

```bash
make                    # build/indra, build/libtfi.a, build/tfi_tests and build/tfi_golden
make test               # C++ unit tests
make install            # library, headers and tfi.pc under PREFIX (default /usr/local)
python -m pip install . # install the compiled tfi bindings and NumPy
```

For an in-place development build, install `python -m pip install -e "python[dev]"`
and run `make python PYTHON=python` with that environment active. This builds
`python/tfi/_tfi*.so` using CMake and nanobind. Pytest puts `python/` on the
import path. For other scripts, use `PYTHONPATH=python` or install the bindings.

With CMake 3.21 or newer, run `cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release`
followed by `cmake --build build-cmake --parallel`. On macOS the default build
uses Accelerate and Metal and needs macOS 26 and its SDK or newer. To omit
Metal, use `make METAL=0` in a clean build or configure CMake with
`-DTFI_METAL=OFF`. Other platforms use the portable CPU implementation.

`build/indra config` lists [settings](settings.md). The default device `both`
lets the planner choose CPU or GPU by workload. `cpu` disables GPU execution.
`gpu` requires a working GPU backend and sends supported operations there.
Use `--device` with the CLI, `tfi.set_device` in Python or `set_device` from
[device.h](../include/tfi/device.h) in C++.

### Example checkpoint

Both examples use the same two-layer model and integer token IDs. Install
`python -m pip install -e python` for this export step. The weights are random,
so use this example to check shapes and calls. For text, use a checkpoint
with a [tokenizer or vocabulary](models.md#text-input).

```python
import torch
from indranet import DecoderLM
from indranet.export import export_model

torch.manual_seed(0)
model = DecoderLM.from_preset("tiny").eval()
export_model(model, "tiny.safetensors")
```

## C++ API

Save this as `app.cpp` next to the example checkpoint. The first pass captures
a residual stream. Two suffixes then share one prefix. Only the second suffix
has an ablated attention head.

```cpp
#include <iostream>
#include "tfi/analysis.h"
#include "tfi/batch.h"
#include "tfi/generate.h"
#include "tfi/jlens.h"
#include "tfi/runtime.h"
#include "tfi/transformer.h"

int main() {
    using namespace tfi;
    TransformerModel m = TransformerModel::load("tiny.safetensors");
    Tokens clean{5, 17, 3, 5, 17}, corrupt{5, 17, 8, 5, 17};
    ActivationCache acts;
    auto keep = [](const std::string& name) { return name == "blocks.1.hook_resid_pre"; };
    Tensor logits = m.run_with_cache(clean, acts, keep);
    Tensor replay = m.forward_from(1, acts.at("blocks.1.hook_resid_pre"));
    std::cout << logits.size(0) << " rows, " << replay.size(1) << " logits per row\n";

    KVCache kv;
    m.forward_cached({5, 17, 3}, kv);
    Tensor last = m.forward_cached({5, 17}, kv, nullptr, true);
    std::cout << "Cached logit gap = " << logit_metric(last, 0, 3, 9) << '\n';

    KVBatch prefix = prefill(m, {{5, 17, 3}});
    Hooks ablate;
    ablate.add_intervention("blocks.0.attn.hook_z",
                            Intervention::set_head(0, m.layer_cfg(0).head_dim()));
    BatchOptions batch;
    batch.prefix = &prefix;
    batch.prefix_of = {0, 0};
    batch.prompt_hooks = {nullptr, &ablate};
    batch.capture = keep;
    batch.capture_rows = BatchRows::last;
    BatchResult pair = run_batch(m, {{5, 17}, {5, 17}}, batch);
    std::cout << "Head ablation changes the last logit gap by "
              << logit_metric(pair.logits[1], 0, 3, 9) - logit_metric(pair.logits[0], 0, 3, 9) << '\n';

    ActivationCache grads;
    metric_gradients(m, clean, 4, 3, 9, grads, keep);
    PatchResult mix = mixed_patch_heads(m, clean, corrupt, 4, 3, 9, 2, 1);
    std::cout << "Clean minus corrupt = " << mix.gap() << '\n';

    GenerateOptions options;
    options.max_new_tokens = 3;
    PromptCache history;
    options.prompt_cache = &history;
    Tokens reply = generate(m, clean, options);
    std::cout << reply.size() << " tokens generated\n";
}
```

### Link the example

In your project's `CMakeLists.txt`, use `FetchContent` to get IndraNet and
link `tfi::tfi` for the include path, C++20 and platform libraries.

```cmake
include(FetchContent)
FetchContent_Declare(indranet GIT_REPOSITORY https://github.com/SDUzbh/IndraNet GIT_TAG main)
FetchContent_MakeAvailable(indranet)
add_executable(app app.cpp)
target_link_libraries(app PRIVATE tfi::tfi)
```

For a local checkout, replace the first three lines with
`add_subdirectory(path/to/IndraNet)`. Set `TFI_BUILD_TOOLS=ON` to also build
the CLI and tests. After `cmake --install build-cmake`, you can use
`find_package(tfi REQUIRED)` instead.

With `make install` and `pkg-config` installed, compile directly with
`c++ app.cpp $(pkg-config --cflags --libs tfi) -o app` and run `./app`.

### Public headers

| Header | API |
|---|---|
| [transformer.h](../include/tfi/transformer.h) | `TransformerModel::load`, `forward`, `forward_from`, `run_with_cache`, `run_with_gradients`, hooks and KV caches |
| [batch.h](../include/tfi/batch.h) | `BatchOptions`, `BatchRows`, `run_batch` and `prefill` |
| [analysis.h](../include/tfi/analysis.h) | Lenses, attribution, patching, head scores, ablation and weight analysis |
| [jlens.h](../include/tfi/jlens.h) | `JacobianLens`, fit and merge operations and token vectors |
| [sparse.h](../include/tfi/sparse.h) | `SparseModel`, [sparse autoencoder and transcoder inference](#sparse-models) |
| [probe.h](../include/tfi/probe.h) | `ProbeModel`, [classification and regression on activation rows](#probes) |
| [generate.h](../include/tfi/generate.h) and [runtime.h](../include/tfi/runtime.h) | `generate`, `generate_batch`, `PromptCache`, traces and stepwise `DecodeRuntime::next` |
| [weight.h](../include/tfi/weight.h) | `TransformerModel::weight` returns a `Weight`. Read matrices as FP32 with `rows`, `cols` or `to_tensor` and FP32 norm scales and biases with `f32`. |
| [numerics.h](../include/tfi/numerics.h) | `NumericReport` and `numeric_messages` describe precision warnings and fallbacks. |

`Hooks::add` calls a function taking `(const std::string& name, Tensor& activation)`.
Edit the tensor in place. `add_capture` observes values and `add_store` writes
selected activations to an `ActivationCache`. Keep the store alive through
the pass. Reuse its buffers or return them with `recycle(std::move(acts))`.
Use `add_intervention` to apply an edit without a host callback.

In C++, `TransformerModel::forward_cached` appends to one `KVCache` or to several
sequences in a `KVBatch`. In a batch, an empty token list skips that sequence.
`TransformerModel::forward_after` reads a `KVBatch` without extending it. Use `run_batch`
for [row selection and captures](#batches-and-prefixes) across suffixes.

## Python bindings

The Python snippets below run in order after the example export. Load with
`fp16=True` to request [half-precision storage](models.md#file-formats).
Use `help(tfi.TransformerModel.run_batch)` or `help(tfi.patch)` for installed signatures.

```python
import numpy as np
import tfi

m = tfi.TransformerModel.load("tiny.safetensors")
clean = [5, 17, 3, 5, 17]
corrupt = [5, 17, 8, 5, 17]
site = "blocks.1.hook_resid_pre"
z = "blocks.0.attn.hook_z"
pattern = "blocks.0.attn.hook_pattern"
logits, acts = m.run_with_cache(clean, names=[site, z, pattern])
assert logits.shape == (len(clean), m.vocab_size)
assert acts[pattern].shape == (m.layer_heads[0], len(clean), len(clean))
replay = m.forward_from(1, acts[site])
np.testing.assert_allclose(replay, logits, rtol=1e-4, atol=1e-5)
```

| Call | Result |
|---|---|
| `m.forward(tokens, last_only=False)` | Float32 logits shaped `(T, V)`. With `last_only=True` only the last row is unembedded, giving `(1, V)`. |
| `m.run_with_cache(tokens, names=None)` | `(logits, activations)`. Omit `names` to capture every point, pass a list to select names or `[]` to capture none. `last_only` changes only the logits. |
| `m.forward_from(layer, resid)` | Replay from a `(T, d_model)` block input at position zero. Layer `m.n_layers` runs final normalization and readout only. |
| `m.embed(tokens)`, `m.final_norm(resid)`, `m.logits_from_final(normed)` | Embedding, final normalization and unembedding with any final logit softcap. |
| `m.forward_cached(tokens, cache)` | Append to a `tfi.KVCache`. Only new rows produce logits and run hooks. |
| `m.weight_names()`, `m.weight(name)` | List available weights or read one as a float32 array. |
| `m.tokenize(text, add_special_tokens=True)`, `m.decode(ids)`, `m.token_str(id)` | Convert text, sequences or individual IDs with the model's vocabulary or tokenizer. |

`T` is the number of input rows and `V` is `m.vocab_size`. Use contiguous
float32 arrays for residuals and projection bases. Captured arrays own their
buffers. After release, the engine can reuse them within the
`memory.capture_pool_bytes` limit. Native passes release the GIL and Python
callbacks reacquire it.

## Hook shapes

Use `m.hook_names()` to check the names for this checkpoint. Block names
start with `blocks.<layer>.` and use zero-based indices. These shapes are
for a single engine pass. `H` and `Hkv` are the layer's query and KV head
counts, `D` is its head width and `K` includes any earlier keys.

| Hook | Shape | Meaning |
|---|---|---|
| `hook_embed`, `hook_pos_embed`, `hook_final` | `(T, d_model)` | Model-level embeddings, positional embeddings when present, and final normalized rows |
| `hook_resid_pre`, `hook_resid_mid`, `hook_resid_post` | `(T, d_model)` | Block input, intermediate residual and block output |
| `hook_attn_in`, `hook_attn_out`, `hook_mlp_in`, `hook_mlp_out` | `(T, d_model)` | Sublayer inputs and outputs. MLP hooks require an MLP. |
| `attn.hook_q` | `(H, T, D)` | Queries after any QK normalization and RoPE |
| `attn.hook_k`, `attn.hook_v` | `(Hkv, T, D)` | Keys after any QK normalization and RoPE, and values |
| `attn.hook_pattern` | `(H, T, K)` | Query weights over keys |
| `attn.hook_z` | `(T, H, D)` | Per-head output before the output projection |
| `mlp.hook_pre`, `mlp.hook_up`, `mlp.hook_post` | `(T, d_mlp)` | Gated MLPs expose the gate preactivation, raw up projection and gated product. Plain MLPs expose only the input and output of the activation. |

### Interventions and observations

A Python hook takes `(activation, name)`. It receives a float32 copy and
can edit it in place or return a replacement of the same shape.
`captures={name: callback}` on a single forward or generation call observes
the activation after edits. The engine ignores the return value and can
deliver GPU observations later in the pass.

```python
def knock_out(a, name):
    a[:, 0, :] = 0

head_dim = acts[z].shape[-1]
ablate = tfi.Intervention.set_head(0, head_dim)
edited = m.forward(clean, hooks={z: ablate})
np.testing.assert_allclose(edited, m.forward(clean, hooks={z: knock_out}),
                           rtol=1e-4, atol=1e-5)

direction = np.ones(m.d_model, dtype=np.float32) * 0.01
push = tfi.Intervention("add", direction, positions=[len(clean) - 1])
basis, _ = np.linalg.qr(acts[site][:2].T)
swap = tfi.Intervention.project(np.ascontiguousarray(basis),
                                targets=acts[site][[-1]], rows=[-1])
patched = m.forward(corrupt, hooks={site: swap})
mask = tfi.Intervention.mask([(4, 0, 2)], heads=[0])
masked = m.forward(clean, hooks={pattern: mask})
```

- `Intervention(op, values, rows=None, offset=0, length=0, positions=None)`
  supports `"add"`, `"multiply"` and `"set"`. A zero length extends to the end
  of the row. Values can be a scalar, one span or a span per edited position.
  `Intervention.add(vector)` and `Intervention.scale(factor)` apply to all rows.
- `rows` indexes the current pass. Negative indices count from its end. Use
  `positions` instead to edit nonnegative absolute sequence positions only
  when the pass visits them. An empty edit selector applies to every row.
  Do not repeat indices or combine the two selectors.
- `project(Q)` removes the component in the orthonormal columns of `Q`.
  With `targets` it replaces that component. `complement=True` acts on the
  orthogonal complement. The engine assumes the columns are orthonormal.
- `mask` accepts `(query, key_start, key_end)` or
  `(query_start, query_end, key_start, key_end)`. Ends are exclusive.
  It zeros post-softmax weights without renormalization. Omit `heads` to
  apply to every query head. Batched passes accept only masks at the pattern
  hook. Use `names` to read the masked patterns in `run_batch`.

## Batches and prefixes

`m.run_batch(prompts, ...)` takes a list of nonempty token lists or strings.
It stacks rows without padding. The return value is a pair of lists in prompt
order, one logit array and one activation dictionary per prompt. In C++ these
are `BatchResult::logits` and `BatchResult::activations`.

| Python argument | Default | Selection |
|---|---|---|
| `logits` | `"last"` | `"all"`, `"last"`, `"positions"` or `"none"`. The last option skips unembedding and returns `(0, V)` per prompt. |
| `names` | `None` | No captures by default in `run_batch`. Supply exact hook names to collect activations. |
| `rows` | `"all"` | Same four modes, applied to captures independently of logits. Called `capture_rows` in C++. |
| `positions` | `None` | One list per prompt when either selection uses `"positions"`. Order, repeated indices and empty lists are preserved. Negative indices count from the end. |
| `hooks` | `None` | A dictionary acts on each stacked pass. A list contains one dictionary or `None` per prompt. |
| `max_rows` | `0` | Use the configured row budget. A prompt longer than the budget runs alone. |
| `prefix`, `prefix_of` | `None` | Use a previously computed `KVBatch` and map each suffix to a sequence in it. |

```python
prefix = m.prefill([clean[:3]])
scores, states = m.run_batch(
    [clean[3:], clean[3:]], prefix=prefix, prefix_of=[0, 0],
    hooks=[None, {z: ablate}], names=[site, pattern], rows="last",
)
np.testing.assert_allclose(scores[0], logits[-1:], rtol=1e-4, atol=1e-5)
assert states[0][pattern].shape == (m.layer_heads[0], 1, len(clean))
assert prefix.lengths == [3]

empty, chosen = m.run_batch(
    [clean, corrupt], logits="none", names=[site],
    rows="positions", positions=[[-1, 0, -1], []],
)
assert empty[0].shape == (0, m.vocab_size)
assert chosen[1][site].shape == (0, m.d_model)
```

`prefill` computes keys and values without logits. Several suffixes can read the
same prefix without extending it. Python defaults to a one-to-one mapping when
the counts match. In C++, set `BatchOptions::prefix_of` explicitly. Use token
IDs for suffixes if tokenizing a string would insert a second start token.
Output row indices are local to the suffix. An intervention's `positions` and
mask spans are absolute, including the prefix. Pattern keys include the prefix.

Ordinary batch captures see shared edits before per-prompt hooks run.
Pattern captures observe the masked weights. A shared callback sees the
entire stack, so its last row belongs to the last prompt in that pass.
Use a list of hooks for one last-row edit per prompt. With named captures,
`logits="none"` and no external hooks, execution can stop after the last
requested block. `hook_final` still requires the final norm.

Use a separate `KVCache` for incremental reads and writes. Its `keys(layer)`
and `values(layer)` have shape `(Hkv, positions, D)`, including earlier chunks.
`copy()` makes an independent Python cache. `truncate(n)` keeps the first
`n` positions and `clear()` resets the cache. For a batch, inspect `lengths`
and call `keys(i, layer)` or `values(i, layer)` on the object from `prefill`.
Concurrent read-only suffix calls need separate stores and thread-safe
callbacks. Keep writes and direct cache inspection exclusive.

```python
kv = tfi.KVCache()
m.forward_cached(clean[:3], kv)
tail = m.forward_cached(clean[3:], kv, last_only=True)
np.testing.assert_allclose(tail, scores[0], rtol=1e-4, atol=1e-5)
assert kv.size == len(clean)
```

## Analysis

Patch two equal-length token sequences. The predictor position refers to
the row whose logits score the **next** token. Python accepts `pos=-1` for
the final row. The metric is the target logit minus the other logit if
`other` is supplied, or the target log probability if `other=-1`.

```python
metric, grads = tfi.metric_gradients(m, corrupt, pos=-1, target=3, other=9,
                                     names=[site])
result = tfi.patch(m, clean, corrupt, "heads", pos=-1, target=3, other=9,
                   method="mixed", steps=2, verify=2)
assert result["effect"].shape == (m.n_layers, m.max_heads)
measured = result["exact"].astype(bool)
print(result["effect"][measured])
```

- `site` accepts `"resid_pre"`, `"resid_mid"`, `"resid_post"`, `"attn_out"`,
  `"mlp_out"` or `"heads"`. Rows index blocks and columns index positions
  or heads. Missing sites have NaN effects.
- `method="exact"` is the default. `"attribution"` estimates the effect
  with gradients (`steps` defaults to 1). `"mixed"` replaces up to `verify`
  estimates with exact results (`verify` defaults to 10). Only mixed results
  include the original `estimate` matrix and the `exact` indicator matrix.
- `effect` is the change from `corrupt_metric`. `values` divides it by
  `clean_metric - corrupt_metric`. Check `normalized` before using
  `values`. A negligible gap gives NaNs. See [methods and limits](methods.md)
  for the threshold, rounding and interpretation.

| Task | Python calls |
|---|---|
| Score logits | `logit_metric`, `next_token_loss` |
| Read residual predictions | `logit_lens`, `logit_lens_batch`, `lens_grid` |
| Attribute a logit or gap | `direct_logit_attribution`, `direct_logit_attribution_batch` |
| Inspect heads | `head_scores`, `head_weights`, `head_ablation`. Mean ablation needs reference sequences. |
| Inspect weight paths | `composition_scores`, `composition_random_baseline`, `ov_copying_scores` |
| Fit and read a [Jacobian lens](methods.md#jacobian-lens) | `fit_jacobian_lens`, `JacobianLens.load`, `jacobian_lens` |
| Get token directions | `lens.token_vector(model, layer, token)` or `lens.token_vectors(model, layer, token_ids)` from a fitted lens, `jacobian_token_vectors` directly from prompts |
| Inspect files and text | `read_metadata`, `Tokenizer.from_json` |
| Configure execution | `device`, `set_device`, `num_threads`, `set_num_threads` and the [settings API](settings.md) |

`lens_grid(model, tokens, k=5)` reads every predictor at every logit-lens stage.
Python returns a dictionary. C++ returns a `tfi::LensGrid` with flat arrays in
stage-major order. For `S` stage labels in `stages` and `T` input tokens,
`top_tokens` and `top_probs` have shape `(S, T, k)`, with `k` clamped to
`[1, vocab_size]`. Lens results list tokens by decreasing probability, with
lower token IDs first on ties. Tokens tied in probability share the same rank.
The `(S, T)` arrays `next_prob` and `next_rank` describe
the next input token. The final column has no target and contains NaN and
−1 respectively.

### Sparse models

Load an [exported dictionary](sparse.md) with `tfi.SparseModel.load(path, fp16=False)`
or `tfi::SparseModel::load(path, tfi::WeightFormat::fp32)`. Both APIs expose `kind`, `input_hook`,
`output_hook`, `d_in`, `d_out`, `width` and `k` as Python properties or
C++ getters. Python accepts NumPy matrices and C++ accepts `Tensor` values.
The encoder and dense decoder follow the device setting. See
[precision and placement](sparse.md#choosing-inference-precision) for half
weights, GPU fallback counts and CPU sparse reconstruction.

| Method | Input | Output |
|---|---|---|
| `encode(x)` | `(N, d_in)` | `(N, width)` with at most k positive features per row |
| `decode(z)` | `(N, width)` including edited codes | `(N, d_out)` |
| `reconstruct(x)` | `(N, d_in)` | `(N, d_out)` using only selected decoder directions |
| `feature_delta(index, amount)` | Zero-based feature and signed change | `(d_out,)` to add at `output_hook` |

See [training and feature editing](sparse.md#edit-a-feature-in-the-original-transformer)
for an end-to-end example.

### Probes

Load a [trained probe](probes.md) with `tfi.ProbeModel.load(path, fp16=False)`
or `tfi::ProbeModel::load(path, tfi::WeightFormat::fp32)`. The model exposes
`kind`, `input_hook`, `d_in` and `d_out` as Python properties or C++ getters.
`predict(x)` takes an `(N, d_in)` NumPy array or C++ `Tensor` and returns
`(N, d_out)`. For `linear` and `centroid`, use the largest score in each row
to pick a class. For `regression`, read the values directly.

## Generation

```python
new, steps = tfi.generate(m, clean, max_new_tokens=3, trace=True)
assert len(new) == len(steps)
base, steered = tfi.generate_batch(m, [clean, clean], max_new_tokens=3,
                                    hooks=[None, {site: push}])
```

`generate` returns new token IDs. `trace=True` adds one record per generated
token. See [generation](generation.md) for sampling, prompt reuse, callbacks,
batch restrictions and speculative decoding.
