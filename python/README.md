# indranet: models to study

`indranet` is IndraNet's Python side. It builds and trains the decoder-only transformers that the
[`indra` command line and the tfi engine](../README.md) take apart, and exports them for it. Every
architecture choice comes from one config, and every interesting activation passes through a named
hook point. The [compiled `tfi` bindings](../docs/api.md) use the same names
for built-in components. The two Python packages have separate installs.

```bash
python -m pip install -e "python[dev]"  # repository root, PyTorch models and test dependencies
make python PYTHON=python               # optional in-place tfi build for the binding tests
```

```python
import torch
from indranet import DecoderLM, ModelConfig

model = DecoderLM.from_preset("tiny", n_kv_heads=2).eval()
sequence = torch.tensor([[5, 17, 3, 5, 17, 3]])
tokens, targets = sequence[:, :-1], sequence[:, 1:]
out = model(tokens, targets=targets, use_cache=True)
assert out.logits.shape == (1, 5, model.cfg.vocab_size)
assert len(out.kv_cache) == model.cfg.n_layers
continued = model.generate(tokens, max_new_tokens=3, temperature=0)
assert continued.shape == (1, 8)
```

`DecoderLM.forward` takes integer tensors shaped `(batch, time)`. Supply
next-token targets already shifted as above. A target of `-100` excludes a
position from the loss. `DecoderLM.generate` returns the prompt followed by
the new IDs. Its default temperature is 1.0. The engine's `tfi.generate`
defaults to greedy decoding and returns only new IDs.

## What you can configure

| Area | Field | Options (default first) |
|---|---|---|
| Norm | `norm`, `norm_position` | `rmsnorm` / `layernorm` / `none`; `pre` / `post` / `sandwich` |
| Positions | `positional` | `rope` / `alibi` / `learned` / `sinusoidal` / `none` (NoPE); `rope_theta`, `rope_fraction` (partial rotary) |
| | `rope_scaling` | None, or Hugging Face's RoPE scaling: `{"type": "linear" / "dynamic" / "llama3" / "yarn" / "longrope", ...}` (keys in `indranet.config.ROPE_SCALING`) |
| Attention | `n_kv_heads`, `d_head` | MHA (None), GQA (k), MQA (1); head size independent of `d_model` |
| | `qk_norm`, `sliding_window`, `attn_logit_softcap`, `attn_scale`, `use_sdpa` | Optional per-head normalization, local attention, score cap, scale and fused attention |
| MLP | `mlp`, `activation`, `d_mlp` | `swiglu` / `geglu` / `glu` / `mlp` / `none`; `gelu`, `gelu_tanh`, `relu`, `relu2`, `silu`, `tanh` |
| Block | `parallel_residual`, `bias`, `dropout`, `attn_dropout` | `bias`: `False` / `True` / the parts that have biases, from `qkv`, `o`, `mlp`, `norm` (LayerNorm), e.g. `["qkv"]` as Qwen2 |
| Model | `tie_embeddings`, `embed_scale`, `final_logit_softcap`, `init_std`, `scale_residual_init` | Weight tying, input scaling, output cap and initialization |
| Per layer | `layer_overrides={i: {...}}` | any per-layer field, e.g. alternating sliding-window/global attention |

Presets: `llama`, `gpt2`, `vanilla` (original post-LN Transformer), `gemma2`,
`attn_only_2l`, `gelu_2l` (small interpretability models), `tiny`.

Configs validate on creation and round-trip through JSON (`cfg.save(path)`, `ModelConfig.load(path)`).
For example, `DecoderLM(ModelConfig(layer_overrides={0: {"mlp": "none"}}))`
makes the first layer attention-only. See [config.py](indranet/config.py)
for dimensions, defaults and the fields that may vary by layer.

`rope_scaling` uses transformers' formulas, so a converted Llama 3.1, Phi-3.5 or Gemma 3 computes
what it does there. Two types change their frequencies once a sequence is longer than
`original_max_position_embeddings`: `dynamic` (plain RoPE up to that length) and `longrope` (its
short factors up to there). Both the model and the engine compute those exactly up to that length
and refuse longer sequences.

## Adding your own components

Every component is looked up by name in a registry, so registering one makes it usable from a config:

```python
import torch
from torch import nn
from indranet import register, DecoderLM, ModelConfig

@register("norm", "scalenorm")
class ScaleNorm(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.g = nn.Parameter(torch.tensor(dim ** 0.5))
    def forward(self, x):
        return self.g * x / x.norm(dim=-1, keepdim=True).clamp(min=1e-5)

custom = DecoderLM.from_preset("tiny", norm="scalenorm")
```

Registries and factory signatures: `norm(dim, cfg)`, `activation()`, `mlp(cfg)` (return `None` for
no MLP), `attention(cfg, layer_idx)`, `positional(cfg)` (subclass `EmbeddingPositional` or
`AttentionPositional`). `indranet.available()` lists everything registered.

## Hooks

`model.hook_names()` lists the available `HookPoint` names. The following
examples use the `tiny` model and tokens from the first example.

```python
out, cache = model.run_with_cache(tokens)                        # all activations
cache["blocks.1.attn.hook_pattern"]                              # (B, H, T, T)
cache["blocks.0.hook_mlp_in"], cache["blocks.0.hook_mlp_out"]    # transcoder training pairs

def zero_head_3(z, name):                                        # z: (B, T, H, D)
    z = z.clone()
    z[:, :, 3] = 0
    return z

with model.hooks({"blocks.1.attn.hook_z": zero_head_3}):         # temporary intervention
    ablated = model(tokens).logits
```

See the [hook shape table](../docs/api.md#hook-shapes). PyTorch adds a
leading batch dimension to the engine shapes except at `hook_pos_embed`,
which is shared across the batch and exists only for embedding-level
positions. Query and key hooks run after any QK normalization and RoPE.
Value hooks see the projected values.

In a gated MLP, `mlp.hook_pre` is the gate preactivation, `mlp.hook_up` is
the raw up projection and `mlp.hook_post` is their gated product after
applying the activation to the gate. Each is shaped `(B, T, d_mlp)`.
Plain MLPs omit `hook_up`. Attention-only blocks omit all MLP hooks.

With `use_sdpa=True`, attention uses PyTorch's fused `scaled_dot_product_attention`
when the pattern has no hooks and attention logits have no softcap. Capturing
`hook_pattern` requests the explicit path.

## Export for the engine

```python
from indranet.export import export_model
vocab = [f"<{i}>" for i in range(model.cfg.vocab_size)]
export_model(model, "model.safetensors", vocab=vocab)
export_model(model, "model-f16.safetensors", dtype="float16")
export_model(model, "model-bf16.safetensors", dtype="bfloat16")
```

An optional `vocab` supplies one display string per ID. Try
`build/indra tokenize model.safetensors --text "<5><17>"` from the repository
root. The engine matches the longest vocabulary entry at each step.

With `dtype="float16"`, every 2-D weight (embeddings, projections, unembedding) is rounded to the
nearest fp16 value, exactly as `indra --fp16` rounds a float32 file; norm scales and biases stay
float32. A weight with a value outside fp16's range stays float32, with a warning. The example
scripts take `--fp16` for the same: `induction_heads.py --export path --fp16` and
`arithmetic.py export ... --fp16`. `dtype="bfloat16"` does the same in bf16 (rounded like
`.bfloat16()`; only a value that rounds to infinity keeps a weight float32); `indra` loads it as
float32 exactly, and `indra --fp16` converts it to fp16.

Pretrained Hugging Face checkpoints don't go through `indranet`: the separate converter in
[indranet_hf/](indranet_hf/README.md) writes the same file format from them, with numpy only.

Then `build/indra info model.safetensors` from the repository root. Only built-in components can
be exported; `indranet.export.export_reference` writes the PyTorch activations the golden tests
compare against.

## Training

`indranet.training` has an optimizer and learning-rate schedule helper, enough for the small models
in [examples/](../examples/). There is no production training loop.

### Probes

`indranet.probe` fits classifiers, regressors and nearest-centroid probes on
labeled activations. Train on a stream of prompts from a frozen transformer or
on saved rows, then export the learned map for `tfi.ProbeModel`. See the
[probe walkthrough](../docs/probes.md) for label shapes and evaluation.

### Sparse autoencoders and transcoders

`indranet.sparse.SAE` reconstructs a named activation. A
`Transcoder` predicts a block's MLP output from its input. Both train on
streamed activation rows or precomputed pairs and export standalone weights
for `tfi.SparseModel`. See the [training and intervention walkthrough](../docs/sparse.md).

## Tests

```bash
pytest python/tests/test_model.py      # from the repository root
```

The tests cover a grid of norm × position × encoding × MLP combinations plus GQA/MQA, sliding
window, softcaps, parallel residual and layer overrides. Each combination is checked for causality,
KV-cache vs full-forward equality, and fused vs explicit attention equality.
`python/tests/test_golden.py` builds the engine and checks it against PyTorch on every hook point.
`python/tests/test_tfi.py` builds the Python bindings (`make python`; needs `pip install nanobind`)
and checks them against PyTorch.
