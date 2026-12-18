"""tfi: Python bindings for IndraNet's C++ interpretability engine.

Install them with ``pip install git+https://github.com/SDUzbh/IndraNet`` (or ``pip install .`` in a checkout;
needs CMake and a C++20 compiler), then::

    import tfi

    model = tfi.TransformerModel.load("model.safetensors")            # indranet.export or indranet_hf files
    tokens = model.tokenize("The capital of France is")
    logits, cache = model.run_with_cache(tokens, names=["blocks.0.attn.hook_pattern"])
    cache["blocks.0.attn.hook_pattern"].shape                # (heads, T, T), float32 numpy

    def zero_head_3(z, name):                                # hooks may edit activations
        z[:, 3, :] = 0                                       # hook_z is (T, heads, d_head)
    model.forward(tokens, hooks={"blocks.0.attn.hook_z": zero_head_3})
    model.forward(tokens, hooks={"blocks.0.attn.hook_z": tfi.Intervention.set_head(3, d_head)})  # the same, made by
                                                                                    # the pass itself (on the GPU)

    tfi.lens_grid(model, tokens)                             # logit lens, every position
    tfi.direct_logit_attribution(model, tokens, pos=-1, target=model.tokenize(" Paris", False)[0])
    tfi.patch(model, clean, corrupt, "resid_pre", pos=-1, target=t, other=o, method="attribution")

    new = tfi.generate(model, "The capital of France is", max_new_tokens=20)   # KV cache; hooks= apply
    model.decode(new)                                                          # at every step

Arrays come back as float32 numpy arrays (no copy of the engine's buffers); results of the analyses are
dicts of arrays and lists. Engine calls release the GIL. The functions mirror include/tfi/analysis.h.
"""
try:
    from ._tfi import (  # noqa: F401
        Intervention, JacobianLens, KVCache, ProbeModel, PromptCache, SparseModel, Tokenizer, TransformerModel,
        composition_random_baseline, composition_scores, device,
        direct_logit_attribution, direct_logit_attribution_batch, fit_jacobian_lens, generate, generate_batch,
        head_ablation, head_scores, head_weights, jacobian_lens, jacobian_token_vectors, lens_grid, logit_lens,
        logit_lens_batch, logit_metric, metric_gradients, next_token_loss, num_threads, ov_copying_scores, patch,
        read_metadata, reload_settings, reset_setting, set_device, set_num_threads, set_settings, setting, settings,
        settings_json,
    )
except ImportError as e:  # pragma: no cover - depends on the build
    raise ImportError(f"the tfi bindings are not built ({e}); run `pip install .` in the repository root, "
                      "or `make python` to build them in place (needs CMake and `pip install nanobind`)") from e

__all__ = [
    "Intervention", "JacobianLens", "KVCache", "ProbeModel", "PromptCache", "SparseModel", "Tokenizer", "TransformerModel",
    "composition_random_baseline", "composition_scores", "device", "direct_logit_attribution",
    "direct_logit_attribution_batch", "fit_jacobian_lens",
    "generate", "generate_batch", "head_ablation", "head_scores", "head_weights", "jacobian_lens",
    "jacobian_token_vectors", "lens_grid", "logit_lens", "logit_lens_batch", "logit_metric", "metric_gradients",
    "next_token_loss", "num_threads", "ov_copying_scores", "patch", "read_metadata", "reload_settings",
    "reset_setting", "set_device", "set_num_threads", "set_settings", "setting", "settings", "settings_json",
]
