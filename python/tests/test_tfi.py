"""The Python bindings (python/tfi): built with `make python`, checked against PyTorch and the engine's own
invariants. Skipped when CMake or nanobind is missing."""
import importlib.util
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from indranet import DecoderLM, ModelConfig
from indranet.export import export_model

ROOT = Path(__file__).resolve().parents[2]
V = 61

pytestmark = pytest.mark.skipif(shutil.which("cmake") is None or importlib.util.find_spec("nanobind") is None,
                                reason="needs CMake and nanobind (pip install nanobind)")


@pytest.fixture(scope="module")
def tfi():
    subprocess.run(["make", "-s", "-C", str(ROOT), "python", f"PYTHON={sys.executable}"], check=True,
                   stdout=subprocess.DEVNULL)
    import tfi
    return tfi


def tiny(**kw) -> ModelConfig:
    base = dict(vocab_size=V, d_model=32, n_layers=2, n_heads=4, max_seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


def exported(tmp_path, name="m", vocab=None, **kw):
    torch.manual_seed(0)
    model = DecoderLM(tiny(**kw)).eval()
    path = tmp_path / f"{name}.safetensors"
    export_model(model, path, vocab=vocab)
    return model, path


TOKENS = [5, 9, 13, 2, 7, 5, 9, 13, 2]
CORRUPT = [5, 9, 40, 2, 7, 5, 9, 13, 2]


def test_model_exports(tfi):
    assert {"TransformerModel", "SparseModel"} <= set(tfi.__all__)
    assert tfi.TransformerModel is not tfi.SparseModel
    assert not hasattr(tfi, "Model")


@pytest.mark.parametrize("kw", [dict(), dict(norm="layernorm", positional="learned", mlp="mlp", bias=True),
                                dict(n_kv_heads=2, qk_norm=True, layer_overrides={1: {"n_heads": 2}})],
                         ids=["llama", "gpt2", "mixed"])
def test_forward_and_cache_match_pytorch(tfi, tmp_path, kw):
    model, path = exported(tmp_path, **kw)
    m = tfi.TransformerModel.load(str(path))
    assert m.n_layers == 2 and m.vocab_size == V and m.d_model == 32
    assert m.layer_heads == [4, 2 if "layer_overrides" in kw else 4]
    assert sorted(m.hook_names()) == sorted(model.hook_names())
    with torch.no_grad():
        out, ref = model.run_with_cache(torch.tensor([TOKENS]))
    logits, cache = m.run_with_cache(TOKENS)
    assert logits.dtype == np.float32 and logits.shape == (len(TOKENS), V)
    np.testing.assert_allclose(logits, out.logits[0].numpy(), atol=1e-4)
    np.testing.assert_allclose(m.forward(TOKENS), logits, atol=0)
    np.testing.assert_allclose(m.forward(TOKENS, last_only=True), logits[-1:], rtol=1e-5, atol=1e-6)
    last, part = m.run_with_cache(TOKENS, names=["hook_final"], last_only=True)
    assert last.shape == (1, V) and part["hook_final"].shape == (len(TOKENS), 32)
    assert set(cache) == set(ref)
    for name, act in ref.items():  # PyTorch's have a batch dimension (but hook_pos_embed's)
        a = act.numpy()
        np.testing.assert_allclose(cache[name], a[0] if a.ndim == cache[name].ndim + 1 else a, atol=1e-4, err_msg=name)
    # Dropped arrays give their memory back to the engine; the next captures take it and overwrite it whole.
    want = {name: a.copy() for name, a in cache.items()}
    for a in cache.values():
        a.fill(np.nan)
    del cache
    _, again = m.run_with_cache(TOKENS)
    for name, a in want.items():
        np.testing.assert_array_equal(again[name], a, err_msg=name)
    some = ["blocks.1.attn.hook_pattern", "hook_final"]
    _, part = m.run_with_cache(TOKENS, names=some)
    assert sorted(part) == sorted(some)
    with pytest.raises(ValueError, match="no hook point named"):
        m.run_with_cache(TOKENS, names=["blocks.9.hook_resid_pre"])


def test_hooks(tfi, tmp_path):
    model, path = exported(tmp_path)
    m = tfi.TransformerModel.load(str(path))
    _, cache = m.run_with_cache(TOKENS)

    def zero_head(z, name):  # in place
        z[:, 1, :] = 0

    def zero_head_returned(z, name):  # by returning a new array (float64 is converted)
        z = z.astype(np.float64)
        z[:, 1, :] = 0
        return z

    def torch_zero(z, name):
        z = z.clone()
        z[:, :, 1, :] = 0
        return z

    with torch.no_grad(), model.hooks({"blocks.0.attn.hook_z": torch_zero}):
        want = model(torch.tensor([TOKENS])).logits[0].numpy()
    for fn in (zero_head, zero_head_returned):
        got = m.forward(TOKENS, hooks={"blocks.0.attn.hook_z": fn})
        np.testing.assert_allclose(got, want, atol=1e-4)
    # The hook sees the activation as it is at that point, and its name.
    seen = {}
    m.forward(TOKENS, hooks={"blocks.1.hook_resid_pre": lambda a, n: seen.update({n: a.copy()})})
    np.testing.assert_allclose(seen["blocks.1.hook_resid_pre"], cache["blocks.1.hook_resid_pre"], atol=0)
    # run_with_cache stores activations after the hooks ran.
    _, hooked = m.run_with_cache(TOKENS, names=["blocks.0.attn.hook_z"], hooks={"blocks.0.attn.hook_z": zero_head})
    assert not hooked["blocks.0.attn.hook_z"][:, 1].any()
    # forward_from with block 1's cached input reproduces forward.
    np.testing.assert_allclose(m.forward_from(1, cache["blocks.1.hook_resid_pre"]), m.forward(TOKENS), atol=1e-5)
    np.testing.assert_allclose(m.embed(TOKENS), cache["blocks.0.hook_resid_pre"], atol=0)
    final = m.final_norm(cache["blocks.1.hook_resid_post"])
    np.testing.assert_allclose(m.logits_from_final(final), m.forward(TOKENS), atol=1e-5)

    # Interventions: the same edits, made by the pass itself.
    d_head = cache["blocks.0.attn.hook_z"].shape[2]
    got = m.forward(TOKENS, hooks={"blocks.0.attn.hook_z": tfi.Intervention.set_head(1, d_head)})
    np.testing.assert_allclose(got, want, atol=1e-4)
    steer = np.linspace(-0.1, 0.1, cache["blocks.0.hook_resid_post"].shape[1]).astype(np.float32)
    def add_steer(a, name):
        a += steer
    np.testing.assert_allclose(
        m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": tfi.Intervention.add(steer)}),
        m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": add_steer}), atol=0)
    e = tfi.Intervention("multiply", 2.0, rows=[0, -1], offset=1, length=2)
    assert (e.op, e.rows, e.offset, e.length, list(e.values)) == ("multiply", [0, -1], 1, 2, [2.0])
    def double_some(a, name):
        a[[0, -1], 1:3] *= 2
    np.testing.assert_allclose(m.forward(TOKENS, hooks={"hook_embed": e}),
                               m.forward(TOKENS, hooks={"hook_embed": double_some}), atol=0)
    with pytest.raises(ValueError, match="op must be"):
        tfi.Intervention("nope", 1.0)
    with pytest.raises(ValueError, match="values for spans"):
        m.forward(TOKENS, hooks={"hook_embed": tfi.Intervention("set", [1.0, 2.0, 3.0])})
    with pytest.raises(ValueError, match="hook_pattern"):
        m.forward(TOKENS, hooks={"blocks.0.attn.hook_pattern": tfi.Intervention.scale(2.0)})
    # Projections: a subspace removed; another run's component off the subspace swapped in at some positions.
    resid = cache["blocks.0.hook_resid_post"]
    d = resid.shape[1]
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((d, 3)))  # float64: taken as float32
    P = (Q @ Q.T).astype(np.float32)  # (float64 matmuls warn spuriously with numpy 2.0 on Accelerate)
    def remove(a, name):
        a -= a @ P
    np.testing.assert_allclose(m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": tfi.Intervention.project(Q)}),
                               m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": remove}), atol=1e-4)
    donor = (resid[::-1] * 0.5 + 0.1)[[0, -1]].astype(np.float32)
    e = tfi.Intervention.project(Q, targets=donor, complement=True, rows=[0, -1])
    assert e.op == "project" and e.complement and e.basis.shape == (d, 3) and e.rows == [0, -1]
    def swap(a, name):
        a[[0, -1]] = a[[0, -1]] @ P + donor - donor @ P
    np.testing.assert_allclose(m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": e}),
                               m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": swap}), atol=1e-4)
    with pytest.raises(ValueError, match="targets for spans"):
        m.forward(TOKENS, hooks={"hook_embed": tfi.Intervention.project(Q, targets=donor)})

    with pytest.raises(ValueError, match="boom"):
        m.forward(TOKENS, hooks={"hook_embed": lambda a, n: (_ for _ in ()).throw(ValueError("boom"))})
    with pytest.raises(ValueError, match="returned shape"):
        m.forward(TOKENS, hooks={"hook_embed": lambda a, n: a[:2]})
    with pytest.raises(ValueError, match="no hook point named"):
        m.forward(TOKENS, hooks={"hook_nope": zero_head})
    with pytest.raises(ValueError, match="not callable"):
        m.forward(TOKENS, hooks={"hook_embed": 3})


def test_analyses(tfi, tmp_path):
    model, path = exported(tmp_path)
    m = tfi.TransformerModel.load(str(path))
    logits = m.forward(TOKENS)
    T = len(TOKENS)

    # Logit lens: lens_grid at each position agrees with logit_lens; its last stage is the model's output.
    grid = tfi.lens_grid(m, TOKENS, k=4)
    assert grid["stages"] == ["embed", "L0.attn", "L0.mlp", "L1.attn", "L1.mlp"]
    assert grid["top_tokens"].shape == (5, T, 4) and grid["top_tokens"].dtype == np.int64
    for pos in (0, 4, T - 1):
        entries = tfi.logit_lens(m, TOKENS, pos=pos, target=7, k=4)
        for s, e in enumerate(entries):
            assert e["stage"] == grid["stages"][s]
            assert list(grid["top_tokens"][s, pos]) == e["top_tokens"]
            np.testing.assert_allclose(grid["top_probs"][s, pos], e["top_probs"], atol=1e-6)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    np.testing.assert_allclose(grid["next_prob"][-1, :-1], p[np.arange(T - 1), TOKENS[1:]], atol=1e-5)
    assert np.isnan(grid["next_prob"][:, -1]).all() and (grid["next_rank"][:, -1] == -1).all()
    assert tfi.logit_lens(m, TOKENS, pos=-1)[-1]["top_tokens"][0] == int(logits[-1].argmax())

    # DLA sums to the logit difference.
    d = tfi.direct_logit_attribution(m, TOKENS, pos=-1, target=7, other=3)
    assert len(d["labels"]) == len(d["values"])
    assert d["actual"] == pytest.approx(float(logits[-1, 7] - logits[-1, 3]), abs=1e-4)
    assert d["sum"] == pytest.approx(d["actual"], abs=1e-4)
    assert tfi.logit_metric(logits, T - 1, 7, 3) == pytest.approx(d["actual"], abs=1e-5)

    # Patching the last residual stream at the measured position restores the clean metric exactly.
    r = tfi.patch(m, TOKENS, CORRUPT, "resid_post", pos=-1, target=7, other=3)
    assert r["values"].shape == (2, T) and r["row_labels"] == ["L0", "L1"] and r["normalized"]
    assert r["values"][1, -1] == pytest.approx(1.0, abs=1e-4)
    heads = tfi.patch(m, TOKENS, CORRUPT, "heads", pos=-1, target=7, other=3, method="mixed", verify=3)
    assert heads["values"].shape == (2, 4) and heads["exact"].sum() == 3 and heads["estimate"].shape == (2, 4)
    atp = tfi.patch(m, TOKENS, CORRUPT, "resid_pre", pos=-1, target=7, other=3, method="attribution", steps=2)
    assert atp["effect"].shape == (2, T)
    with pytest.raises(ValueError, match="method must be"):
        tfi.patch(m, TOKENS, CORRUPT, "heads", pos=-1, target=7, method="fast")

    # Zero-ablating a head is the loss of the model with that head's hook_z zeroed.
    abl = tfi.head_ablation(m, TOKENS, mode="zero")
    assert abl.shape == (2, 4)
    base = tfi.next_token_loss(logits, TOKENS)

    def zero(z, name):
        z[:, 2, :] = 0
    ablated = tfi.next_token_loss(m.forward(TOKENS, hooks={"blocks.1.attn.hook_z": zero}), TOKENS)
    assert abl[1, 2] == pytest.approx(ablated - base, abs=1e-4)

    metric, grads = tfi.metric_gradients(m, TOKENS, pos=-1, target=7, other=3, names=["blocks.1.hook_resid_post"])
    assert metric == pytest.approx(d["actual"], abs=1e-4) and grads["blocks.1.hook_resid_post"].shape == (T, 32)
    assert not grads["blocks.1.hook_resid_post"][:-1].any()  # only the measured position matters there

    scores = tfi.head_scores(m, segment_len=6, n_samples=2)
    assert scores["induction"].shape == (2, 4) and len(scores["top_two_hop"]) > 0
    comp = tfi.composition_scores(m)
    assert len(comp["labels"]) == 8 and comp["q"].shape == (8, 8)
    assert tfi.ov_copying_scores(m, max_tokens=32).shape == (2, 4)
    w = tfi.head_weights(m, 0, 1)
    assert w["W_Q"].shape == (8, 32) and w["W_O"].shape == (32, 8)
    state = model.state_dict()
    for name in ("blocks.0.attn.o_proj.weight", "blocks.1.ln1.weight"):
        np.testing.assert_allclose(m.weight(name), state[name].numpy(), atol=0)
    assert "embed.weight" in m.weight_names()
    with pytest.raises(IndexError):
        tfi.logit_lens(m, TOKENS, pos=T)


@pytest.mark.parametrize("fp16", [False, True])
def test_lens_chunks_and_single_capture(tfi, tmp_path, fp16):
    _, path = exported(tmp_path, n_layers=3, positional="learned", norm="layernorm", bias=True)
    m = tfi.TransformerModel.load(str(path), fp16=fp16)
    prompts = [TOKENS, [2, 5], CORRUPT, [3]]
    positions, targets = [-2, 0, 3, -1], [V - 1, -1, 0, 5]
    # Two vocabulary rows per chunk cuts across stage and prompt boundaries.
    try:
        tfi.set_settings({"batching.logits_bytes": 2 * V * 4})
        batch = tfi.logit_lens_batch(m, prompts, pos=positions, target=targets, k=4)
        for prompt, pos, target, entries in zip(prompts, positions, targets, batch):
            grid = tfi.lens_grid(m, prompt, k=4)
            single = tfi.logit_lens(m, prompt, pos=pos, target=target, k=4)
            assert [e["stage"] for e in entries] == grid["stages"]
            for i, (a, b) in enumerate(zip(entries, single)):
                assert a["top_tokens"] == b["top_tokens"] == grid["top_tokens"][i, pos].tolist()
                np.testing.assert_allclose(a["top_probs"], grid["top_probs"][i, pos], atol=1e-6)
                if target >= 0:
                    assert a["target_rank"] == b["target_rank"]
                    assert a["target_prob"] == pytest.approx(b["target_prob"], abs=1e-6)
                else:
                    assert "target_prob" not in a and "target_rank" not in a
            dla = tfi.direct_logit_attribution(m, prompt, pos, 7, 5)
            logits = m.forward(prompt)
            assert dla["actual"] == pytest.approx(float(logits[pos, 7] - logits[pos, 5]), abs=1e-5)
    finally:
        tfi.reset_setting("batching.logits_bytes")
    assert tfi.lens_grid(m, [1], k=0)["top_tokens"].shape == (7, 1, 1)
    assert tfi.lens_grid(m, [1], k=V + 1)["top_tokens"].shape == (7, 1, V)
    with pytest.raises(ValueError):
        tfi.lens_grid(m, [])


def test_vocab_tokenizer_and_settings(tfi, tmp_path):
    vocab = [chr(ord("a") + i % 26) + (str(i // 26) if i >= 26 else "") for i in range(V)]
    _, path = exported(tmp_path, vocab=vocab)
    m = tfi.TransformerModel.load(str(path), fp16=True)
    assert m.fp16 and not m.has_tokenizer and m.vocab == vocab
    assert m.tokenize("abc") == [0, 1, 2] and m.token_str(2) == "c"
    meta = tfi.read_metadata(str(path))
    assert meta["format"] == "indranet" and "config" in meta
    tok = tfi.Tokenizer.from_json('{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]}}')
    assert tok.encode("abab") == [2, 2]
    before = tfi.device()
    try:
        tfi.set_device("cpu")
        assert tfi.device() == "cpu"
        with pytest.raises(ValueError, match="device must be"):
            tfi.set_device("tpu")
    finally:
        tfi.set_device(before)
    threads = tfi.num_threads()
    tfi.set_num_threads(2)
    assert tfi.num_threads() == 2
    tfi.set_num_threads(threads)


def test_settings(tfi):
    """The engine's settings: the defaults are config/tfi.json's, set_settings overrides and reset_setting drops it,
    and an unknown key or a bad value is a ValueError."""
    import json
    shipped = json.loads((ROOT / "config" / "tfi.json").read_text())
    s = tfi.settings()
    assert {f"{sec}.{k}" for sec, keys in shipped.items() if sec != "schema" for k in keys} == set(s)
    for sec, keys in shipped.items():
        if sec != "schema":
            for k, v in keys.items():
                assert s[f"{sec}.{k}"]["default"] == v and s[f"{sec}.{k}"]["help"]
    key = "patching.batch_rows"
    before = tfi.setting(key)
    try:
        tfi.set_settings({key: 64})
        assert tfi.setting(key) == 64 and tfi.settings()[key]["source"] == "set_setting"
        assert json.loads(tfi.settings_json(True))["patching"][key.split(".")[1]] == 64
    finally:
        tfi.reset_setting(key)
    assert tfi.setting(key) == before
    with pytest.raises(ValueError, match="unknown setting"):
        tfi.set_settings({"patching.batch_rowz": 64})
    with pytest.raises(ValueError, match="whole number"):
        tfi.set_settings({key: 1.5})
    doc = (ROOT / "docs" / "settings.md").read_text()
    assert all(f"| `{k}` |" in doc for k in s), "docs/settings.md lists every setting"


def test_releases_the_gil(tfi, tmp_path):
    """Two threads run the engine at once and get the same answers as one after the other."""
    _, path = exported(tmp_path, d_model=64, n_layers=4, max_seq_len=512)
    m = tfi.TransformerModel.load(str(path))
    seq = list(np.random.default_rng(0).integers(0, V, 256))
    want = m.forward(seq)
    out = [None, None]

    def work(i):
        out[i] = m.forward(seq)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for o in out:
        np.testing.assert_allclose(o, want, atol=0)


@pytest.mark.parametrize("kw", [dict(), dict(norm="layernorm", positional="learned", mlp="mlp", bias=True),
                                dict(n_kv_heads=2, qk_norm=True, positional="alibi", sliding_window=4,
                                     layer_overrides={1: {"n_heads": 2}})],
                         ids=["llama", "gpt2", "mixed"])
def test_generate_matches_pytorch(tfi, tmp_path, kw):
    """Greedy generation with the KV cache = PyTorch's argmax over a full forward pass at every step, and
    indranet's own generate (its KV cache)."""
    model, path = exported(tmp_path, **kw)
    m = tfi.TransformerModel.load(str(path))
    got = tfi.generate(m, TOKENS, max_new_tokens=12)
    seq = list(TOKENS)
    with torch.no_grad():
        for _ in range(12):
            seq.append(int(model(torch.tensor([seq])).logits[0, -1].argmax()))
        ref = model.generate(torch.tensor([TOKENS]), 12, temperature=0)
    assert got == seq[len(TOKENS):]
    assert got == ref[0, len(TOKENS):].tolist()


def test_kv_cache(tfi, tmp_path):
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    seq = TOKENS + [3, 8, 1]
    want, acts = m.run_with_cache(seq)
    cache = tfi.KVCache()
    parts = [m.forward_cached(seq[:5], cache)] + [m.forward_cached([t], cache) for t in seq[5:]]
    np.testing.assert_allclose(np.concatenate(parts), want, rtol=1e-4, atol=1e-5)
    assert len(cache) == cache.size == len(seq)
    np.testing.assert_allclose(cache.keys(1), acts["blocks.1.attn.hook_k"], rtol=1e-4, atol=1e-5)
    assert cache.values(0).shape == (2, len(seq), 8)
    # A copy continues on its own; truncate rewinds.
    branch = cache.copy()
    branch.truncate(5)
    np.testing.assert_allclose(m.forward_cached(seq[5:], branch, last_only=True), want[-1:], rtol=1e-4, atol=1e-5)
    assert len(cache) == len(seq) and len(branch) == len(seq)
    # Hooks see the new rows; the pattern covers every key.
    seen = {}

    def keep(a, name):
        seen[name] = a.copy()

    c = tfi.KVCache()
    m.forward_cached(seq[:9], c)
    m.forward_cached(seq[9:], c, hooks={"blocks.0.attn.hook_pattern": keep, "blocks.1.hook_resid_post": keep})
    np.testing.assert_allclose(seen["blocks.0.attn.hook_pattern"], acts["blocks.0.attn.hook_pattern"][:, 9:, :],
                               rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(seen["blocks.1.hook_resid_post"], acts["blocks.1.hook_resid_post"][9:], rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        m.forward_cached([], c)


def test_batch_hook_names(tfi, tmp_path):
    _, path = exported(tmp_path, n_layers=3)
    _, small = exported(tmp_path, name="small", n_layers=1)
    m = tfi.TransformerModel.load(str(path))
    other = tfi.TransformerModel.load(str(small))
    prompts = [[1, 2], [3], [4, 5]]
    name = "blocks.2.hook_resid_post"
    hooks = [{}, None, {name: lambda a, n: a * 0}]
    logits, acts = m.run_batch(prompts, hooks=hooks, names=[name])
    np.testing.assert_allclose(logits[-1], m.forward(prompts[-1], hooks=hooks[-1])[-1:], atol=1e-5)
    assert all(name in c for c in acts)
    # Validate even the last dictionary, with the current model's hook points.
    with pytest.raises(ValueError, match="no hook point named 'blocks.2.hook_resid_post'"):
        other.run_batch(prompts, hooks=hooks, names=["hook_embed"])
    with pytest.raises(ValueError, match="no hook point named 'blocks.2.hook_resid_post'"):
        tfi.generate_batch(other, prompts, hooks=hooks, max_new_tokens=1)


def test_run_batch(tfi, tmp_path):
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    prompts = [TOKENS, [3, 8, 1], CORRUPT + [4, 4], [6]]
    names = ["blocks.0.attn.hook_k", "blocks.1.hook_resid_post"]
    want = [m.run_with_cache(p, names=names) for p in prompts]
    # Every row, two passes of at most 12 rows.
    logits, acts = m.run_batch(prompts, logits="all", names=names, max_rows=12)
    assert len(logits) == len(acts) == len(prompts)
    for (wl, wc), got, a in zip(want, logits, acts):
        np.testing.assert_allclose(got, wl, rtol=1e-4, atol=1e-5)
        assert set(a) == set(names)
        for n in names:
            np.testing.assert_allclose(a[n], wc[n], rtol=1e-4, atol=1e-5)
    # The defaults: last row's logits, nothing captured.
    logits, acts = m.run_batch(prompts)
    for (wl, _), got, a in zip(want, logits, acts):
        np.testing.assert_allclose(got, wl[-1:], rtol=1e-4, atol=1e-5)
        assert a == {}
    # Chosen positions (negative from the end); no logits; strings are tokenized.
    pos = [[0, -1], [1], [-2], [0, 0]]
    logits, acts = m.run_batch(prompts, logits="none", names=names, rows="positions", positions=pos)
    for (_, wc), got, a, p in zip(want, logits, acts, pos):
        assert got.shape == (0, m.vocab_size)
        np.testing.assert_allclose(a["blocks.1.hook_resid_post"], wc["blocks.1.hook_resid_post"][p], rtol=1e-4,
                                   atol=1e-5)
        np.testing.assert_allclose(a["blocks.0.attn.hook_k"], wc["blocks.0.attn.hook_k"][:, p], rtol=1e-4, atol=1e-5)
    # A hook on the stacked pass.
    def zero(a, name):
        a[:] = 0

    logits, _ = m.run_batch(prompts, logits="all", hooks={"blocks.0.hook_mlp_out": zero})
    for p, got in zip(prompts, logits):
        np.testing.assert_allclose(got, m.forward(p, hooks={"blocks.0.hook_mlp_out": zero}), rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        m.run_batch(prompts, logits="first")
    with pytest.raises(ValueError):
        m.run_batch(prompts, logits="positions")  # no positions
    with pytest.raises(ValueError):
        m.run_batch([[1], []])
    # The logit lens and DLA over prompt lists = one prompt at a time.
    lens = tfi.logit_lens_batch(m, prompts, pos=[-1, 1, 3, 0], target=7, k=3)
    dla = tfi.direct_logit_attribution_batch(m, prompts, pos=-1, target=[7, 8, 9, 10], other=3)
    for i, p in enumerate(prompts):
        want = tfi.logit_lens(m, p, pos=[-1, 1, 3, 0][i], target=7, k=3)
        assert len(lens[i]) == len(want)
        for a, b in zip(lens[i], want):
            assert a["stage"] == b["stage"] and a["target_rank"] == b["target_rank"]
            np.testing.assert_allclose(a["target_prob"], b["target_prob"], rtol=1e-4, atol=1e-6)
        d = tfi.direct_logit_attribution(m, p, pos=-1, target=7 + i, other=3)
        assert dla[i]["labels"] == d["labels"]
        np.testing.assert_allclose(dla[i]["values"], d["values"], rtol=1e-4, atol=1e-5)


def test_kv_cache_clamped(tfi, tmp_path):
    """An fp16 cache counts the keys and values it cut off at fp16's limit; generate warns about them."""
    _, path = exported(tmp_path)
    m16, m32 = tfi.TransformerModel.load(str(path), fp16=True), tfi.TransformerModel.load(str(path))

    def huge(a, name):
        return a * 1e6

    hooks = {"blocks.0.attn.hook_k": huge}
    c16, c32, plain = tfi.KVCache(), tfi.KVCache(), tfi.KVCache()
    m16.forward_cached(TOKENS, c16, hooks=hooks)
    m32.forward_cached(TOKENS, c32, hooks=hooks)
    m16.forward_cached(TOKENS, plain)
    assert c16.clamped > 0 and c16.clamped == int((np.abs(c16.keys(0)) == 65504).sum())
    assert c32.clamped == 0 and plain.clamped == 0
    with pytest.warns(RuntimeWarning, match="cut off at"):
        tfi.generate(m16, TOKENS, max_new_tokens=2, hooks=hooks)
    with pytest.warns(RuntimeWarning, match="cut off at"):
        tfi.generate_batch(m16, [TOKENS, TOKENS[:3]], max_new_tokens=2, hooks=[None, hooks])


def test_prompt_cache(tfi, tmp_path):
    """A PromptCache: the next turn reuses the earlier text and gives a fresh call's tokens; editing hooks refused."""
    _, path = exported(tmp_path)
    m = tfi.TransformerModel.load(str(path))
    pc = tfi.PromptCache()
    out1 = tfi.generate(m, TOKENS, max_new_tokens=6, prompt_cache=pc)
    assert pc.reused == 0 and pc.tokens == list(TOKENS) + out1[:-1] and len(pc) == len(pc.tokens)
    turn = list(TOKENS) + out1 + [5, 9, 2]
    out2 = tfi.generate(m, turn, max_new_tokens=6, prompt_cache=pc)
    assert pc.reused == len(TOKENS) + len(out1) - 1
    assert out2 == tfi.generate(m, turn, max_new_tokens=6)
    with pytest.raises(ValueError):
        tfi.generate(m, turn, prompt_cache=pc, hooks={"blocks.0.hook_attn_out": lambda a, name: a * 0})
    tfi.generate(m, turn, prompt_cache=pc, captures={"blocks.0.hook_resid_pre": lambda a, name: None})
    assert pc.reused == len(turn) - 1
    pc.clear()
    assert len(pc) == 0 and pc.tokens == []


def test_generate_options(tfi, tmp_path):
    vocab = [chr(ord("a") + i % 26) + (str(i // 26) if i >= 26 else "") for i in range(V)]
    _, path = exported(tmp_path, vocab=vocab)
    m = tfi.TransformerModel.load(str(path))
    assert m.eos_tokens == []
    greedy = tfi.generate(m, TOKENS, max_new_tokens=10)
    assert len(greedy) == 10
    assert tfi.generate(m, "abc", max_new_tokens=3) == tfi.generate(m, [0, 1, 2], max_new_tokens=3)
    assert m.decode([0, 1, 2]) == "abc"
    # Stops: a stop token (returned), the model's eos tokens, on_token returning False.
    assert tfi.generate(m, TOKENS, max_new_tokens=10, stop_tokens=[greedy[3]])[-1] == greedy[3]
    m.eos_tokens = [greedy[2]]
    assert len(tfi.generate(m, TOKENS, max_new_tokens=10)) <= 3
    assert tfi.generate(m, TOKENS, max_new_tokens=10, stop_at_eos=False) == greedy
    m.eos_tokens = []
    seen = []
    assert tfi.generate(m, TOKENS, max_new_tokens=10, on_token=lambda t: seen.append(t) or len(seen) < 4) == greedy[:4]
    assert seen == greedy[:4]
    # Sampling: reproducible from its seed; top_k=1 is greedy.
    a = tfi.generate(m, TOKENS, max_new_tokens=10, temperature=1.0, seed=7)
    assert a == tfi.generate(m, TOKENS, max_new_tokens=10, temperature=1.0, seed=7)
    assert tfi.generate(m, TOKENS, max_new_tokens=10, temperature=1.0, top_k=1) == greedy
    # Hooks apply at every step.
    def zero(a, name):
        a[:] = 0
    hooked = tfi.generate(m, TOKENS, max_new_tokens=6, hooks={"blocks.1.hook_attn_out": zero})
    seq = list(TOKENS)
    for _ in range(6):
        seq.append(int(m.forward(seq, hooks={"blocks.1.hook_attn_out": zero})[-1].argmax()))
    assert hooked == seq[len(TOKENS):]
    with pytest.raises(ValueError, match="temperature"):
        tfi.generate(m, TOKENS, temperature=-1.0)
    with pytest.raises(ValueError, match="top_p"):
        tfi.generate(m, TOKENS, top_p=0.0)

    def boom(t):
        raise RuntimeError("stop here")
    with pytest.raises(RuntimeError, match="stop here"):
        tfi.generate(m, TOKENS, on_token=boom)


def _hf_decoder(style):
    """The decoder models of each kind ship: byte-level, or Llama 2's SentencePiece decoder (without the
    final Strip where the encoder prepends no ▁, as Gemma's). tokenizers' Metaspace decoder is left out:
    it drops every ▁ of the first token, not just the one the encoder added."""
    from tokenizers import decoders
    if style in ("llama2_legacy", "llama2_metaspace", "metaspace_split", "gemma"):
        steps = [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
        return decoders.Sequence(steps + ([] if style == "gemma" else [decoders.Strip(" ", 1, 0)]))
    return decoders.ByteLevel()


def test_tokenizer_decode_matches_tokenizers(tfi):
    """Tokenizer.decode = tokenizers' decode with the decoder each kind of model ships, for every kind of
    tokenizer the engine implements, special tokens kept and skipped."""
    pytest.importorskip("tokenizers")
    import json
    from test_hf import TOKENIZER_STYLES, TOKENIZER_TEXTS, MULTILINE_TEXTS, _tokenizer
    for style in TOKENIZER_STYLES:
        hf, d = _tokenizer(style)
        hf.decoder = _hf_decoder(style)
        stored = {k: d.get(k) for k in ("normalizer", "pre_tokenizer", "model", "post_processor", "added_tokens")}
        tok = tfi.Tokenizer.from_json(json.dumps(stored))
        for text in TOKENIZER_TEXTS + MULTILINE_TEXTS:
            for special in (True, False):
                ids = hf.encode(text, add_special_tokens=special).ids
                for skip in (False, True):
                    assert tok.decode(ids, skip) == hf.decode(ids, skip_special_tokens=skip), (style, text, special, skip)


def test_generate_trace_and_captures(tfi, tmp_path):
    """generate(trace=True): per new token its probability (= the full pass's), top tokens, logit lens, DLA
    adding up to its logit, and each head's most attended positions; captures read without editing."""
    model, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    new, steps = tfi.generate(m, TOKENS, max_new_tokens=4, trace=True, trace_top_k=3, trace_attention=2)
    assert new == tfi.generate(m, TOKENS, max_new_tokens=4) and len(steps) == 4
    seq = list(TOKENS)
    for tok, st in zip(new, steps):
        assert st["token"] == tok and st["position"] == len(seq) - 1
        logits = m.forward(seq)[-1].astype(np.float64)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        assert st["prob"] == pytest.approx(p[tok], rel=1e-4) and st["logprob"] == pytest.approx(np.log(p[tok]), abs=1e-3)
        assert len(st["top_tokens"]) == 3 and st["top_tokens"][0] == int(p.argmax())
        lens = st["lens"]
        assert lens["stages"][0] == "embed" and lens["stages"][-1] == "L1.mlp" and len(lens["prob"]) == 5
        assert lens["rank"][-1] == 0 and lens["top"][-1] == tok  # the last stage is the model's own (greedy) choice
        dla = st["dla"]
        assert dla["sum"] == pytest.approx(dla["actual"], rel=1e-3, abs=1e-3) and len(dla["labels"]) == len(dla["values"])
        assert sorted(st["attention"]) == sorted(f"L{l}H{h}" for l in range(2) for h in range(4))
        assert all(len(a["positions"]) == 2 and a["weights"][0] >= a["weights"][1] for a in st["attention"].values())
        seq.append(tok)
    # captures: called on every pass, the prompt's rows then one per new token; what they return is ignored
    shapes = []
    out = tfi.generate(m, TOKENS, max_new_tokens=3,
                       captures={"blocks.1.hook_resid_post": lambda a, n: shapes.append(a.shape) or np.zeros_like(a)})
    assert out == new[:3] and shapes == [(len(TOKENS), 32), (1, 32), (1, 32)]
    want, acts = m.run_with_cache(TOKENS, names=["blocks.0.hook_mlp_out"])
    got = {}
    logits = m.forward(TOKENS, captures={"blocks.0.hook_mlp_out": lambda a, n: got.setdefault(n, a.copy())})
    np.testing.assert_array_equal(logits, want)
    np.testing.assert_array_equal(got["blocks.0.hook_mlp_out"], acts["blocks.0.hook_mlp_out"])
    with pytest.raises(ValueError, match="post-norm"):
        _, post = exported(tmp_path, name="post", norm_position="post", norm="layernorm")
        tfi.generate(tfi.TransformerModel.load(str(post)), TOKENS, max_new_tokens=2, trace=True)


def test_attention_masks(tfi, tmp_path):
    """Intervention.mask = a numpy hook zeroing the same pattern entries: one prompt, run_batch with a mask per prompt
    (a list of hook dicts), generate_batch."""
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    prompts = [TOKENS, [3, 8, 1, 5, 2, 9], CORRUPT + [4, 4]]
    name = "blocks.1.attn.hook_pattern"

    def zeroing(spans, heads=None):  # the hook doing what Intervention.mask(spans, heads) does
        def hook(P, n):
            hs = slice(None) if heads is None else heads
            for s in spans:
                q0, q1, k0, k1 = (s[0], s[0] + 1, s[1], s[2]) if len(s) == 3 else s
                P[hs, q0:q1, k0:k1] = 0
        return hook
    cuts = [[(len(TOKENS) - 1, 1, 4)], [(2, 6, 0, 2)], [(1, 4, 0, 1), (len(CORRUPT) + 1, 2, 5)]]
    heads = [None, [1], [0, 1]]
    want = [m.forward(p, hooks={name: zeroing(c, h)}) for p, c, h in zip(prompts, cuts, heads)]
    masks = [tfi.Intervention.mask(c, heads=h) for c, h in zip(cuts, heads)]
    assert masks[1].op == "mask" and masks[1].spans == [[2, 6, 0, 2]] and masks[1].heads == [1]
    assert masks[0].spans == [[len(TOKENS) - 1, len(TOKENS), 1, 4]]
    np.testing.assert_allclose(m.forward(TOKENS, hooks={name: masks[0]}), want[0], rtol=1e-4, atol=1e-5)
    assert np.abs(want[0] - m.forward(TOKENS)).max() > 1e-3
    logits, _ = m.run_batch(prompts, logits="all", hooks=[{name: e} for e in masks])
    for got, w in zip(logits, want):
        np.testing.assert_allclose(got, w, rtol=1e-4, atol=1e-5)
    # None for a prompt without; one dict: the same mask (positions) in every prompt.
    logits, _ = m.run_batch(prompts, logits="all", hooks=[None, {name: masks[1]}, None])
    np.testing.assert_allclose(logits[0], m.forward(TOKENS), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(logits[1], want[1], rtol=1e-4, atol=1e-5)
    logits, _ = m.run_batch(prompts[1:2] * 2, logits="all", hooks={name: masks[1]})
    for got in logits:
        np.testing.assert_allclose(got, want[1], rtol=1e-4, atol=1e-5)
    # Hook functions per prompt see only their prompt's rows.
    seen = []
    def halve(a, n):
        seen.append(a.shape[0])
        a *= 0.5
    logits, _ = m.run_batch(prompts, logits="all", hooks=[None, {"blocks.0.hook_mlp_out": halve}, None])
    assert seen == [len(prompts[1])]
    np.testing.assert_allclose(logits[1], m.forward(prompts[1], hooks={"blocks.0.hook_mlp_out": lambda a, n: a * 0.5}),
                               rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(logits[2], m.forward(prompts[2]), rtol=1e-4, atol=1e-5)
    # generate_batch: a generated token's query cut from the prompt's start = generate() with the mask alone.
    late = {name: tfi.Intervention.mask([(len(TOKENS) + 1, 0, 3)])}
    got = tfi.generate_batch(m, [TOKENS, prompts[1]], max_new_tokens=4, hooks=[late, None])
    assert got == [tfi.generate(m, TOKENS, max_new_tokens=4, hooks=late), tfi.generate(m, prompts[1], max_new_tokens=4)]
    with pytest.raises(ValueError, match="one dict per prompt"):
        m.run_batch(prompts, hooks=[None])
    with pytest.raises(ValueError, match="span"):
        tfi.Intervention.mask([(1, 2)])
    with pytest.raises(ValueError, match="hook_pattern"):
        m.forward(TOKENS, hooks={"blocks.0.hook_resid_post": masks[0]})
    with pytest.raises(ValueError, match="hook_pattern"):  # a hook function there: not in a batched pass
        m.run_batch(prompts, hooks=[{name: zeroing(cuts[0])}, None, None])


def test_run_batch_patterns(tfi, tmp_path):
    """run_batch with hook_pattern in names: each prompt's chosen rows of its pattern = run_with_cache's, masks too."""
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    prompts = [TOKENS, [3, 8, 1, 5, 2, 9], [6]]
    names = ["blocks.0.attn.hook_pattern", "blocks.1.attn.hook_pattern", "blocks.1.hook_resid_post"]
    hooks = [{"blocks.0.attn.hook_pattern": tfi.Intervention.mask([(2, len(TOKENS), 0, 2)])}, None, None]
    want = [m.run_with_cache(p, names=names[:2], hooks=h)[1] for p, h in zip(prompts, hooks)]
    _, acts = m.run_batch(prompts, logits="none", names=names, rows="last", hooks=hooks)
    for w, a, p in zip(want, acts, prompts):
        assert set(a) == set(names)
        for n in names[:2]:
            assert a[n].shape == (w[n].shape[0], 1, len(p))
            np.testing.assert_allclose(a[n], w[n][:, -1:], rtol=1e-4, atol=1e-6)
    pos = [[0, -1, 3], [2], [0]]
    _, acts = m.run_batch(prompts, logits="none", names=names[:1], rows="positions", positions=pos, hooks=hooks)
    for w, a, p in zip(want, acts, pos):
        np.testing.assert_allclose(a[names[0]], w[names[0]][:, p], rtol=1e-4, atol=1e-6)
    assert np.all(acts[0][names[0]][:, 1, 0:2] == 0)  # the mask: the last query to keys 0, 1


def test_run_batch_suffixes(tfi, tmp_path):
    """prefill + run_batch(prefix=): each suffix's results = its whole prompt's, its own hooks too; the batch kept."""
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    prefixes = [TOKENS, [3, 8, 1, 5, 2]]
    pc = m.prefill(prefixes)
    assert len(pc) == 2 and pc.lengths == [len(TOKENS), 5]
    keys = pc.keys(1, 0).copy()
    suffixes, of = [[6], [9, 4], [7]], [0, 0, 1]
    whole = [prefixes[i] + s for s, i in zip(suffixes, of)]
    names = ["blocks.1.attn.hook_pattern", "blocks.1.hook_resid_post"]
    hooks = [{"blocks.1.attn.hook_pattern": tfi.Intervention.mask([(len(whole[0]) - 1, len(whole[0]), 0, 2)])},
             None, {"blocks.0.hook_resid_post": tfi.Intervention("add", [0.5] * m.d_model, rows=[-1])}]
    want_l, want_a = m.run_batch(whole, names=names, rows="last", hooks=hooks)
    got_l, got_a = m.run_batch(suffixes, names=names, rows="last", hooks=hooks, prefix=pc, prefix_of=of)
    for w, g, wa, ga in zip(want_l, got_l, want_a, got_a):
        np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-5)
        for n in names:
            assert ga[n].shape == wa[n].shape
            np.testing.assert_allclose(ga[n], wa[n], rtol=1e-4, atol=1e-6)
    assert pc.lengths == [len(TOKENS), 5]
    np.testing.assert_array_equal(pc.keys(1, 0), keys)
    one = m.run_batch([[6], [7]], prefix=pc)  # prefix_of defaults to one prefix per prompt
    np.testing.assert_allclose(one[0][1], m.run_batch([prefixes[1] + [7]])[0][0], rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        m.run_batch(suffixes, prefix=pc)  # three suffixes, two prefixes, no prefix_of


def test_intervention_positions(tfi, tmp_path):
    """Intervention(positions=): the sequence positions a pass runs; in generate_batch a prompt position steers the
    prompt's pass only (= a function editing passes of more than one row); in forward = rows."""
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    v = np.linspace(-1, 1, m.d_model).astype(np.float32)
    name = "blocks.0.hook_resid_post"
    e = tfi.Intervention("add", v, positions=[1, 4])
    assert e.positions == [1, 4] and e.rows == []
    np.testing.assert_allclose(m.forward(TOKENS, hooks={name: e}),
                               m.forward(TOKENS, hooks={name: tfi.Intervention("add", v, rows=[1, 4])}), rtol=1e-5)
    prompts = [TOKENS, [3, 8, 1]]

    def step0(a, _name):
        a = np.array(a)
        if a.shape[0] > 1:
            a[-1] += v
        return a

    want = tfi.generate_batch(m, prompts, max_new_tokens=5, hooks=[{name: step0} for _ in prompts])
    got = tfi.generate_batch(m, prompts, max_new_tokens=5,
                             hooks=[{name: tfi.Intervention("add", v, positions=[len(p) - 1])} for p in prompts])
    assert got == want
    with pytest.raises(ValueError):
        tfi.Intervention("add", v, rows=[0], positions=[1])


def test_generate_batch(tfi, tmp_path):
    """generate_batch: sequence i = generate() with seed + i; hooks per sequence or for all; captures see each
    sequence's own rows; traces per sequence."""
    model, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    prompts = [TOKENS, [3, 8, 1], [7] * 6]
    assert tfi.generate_batch(m, prompts, max_new_tokens=5) == [tfi.generate(m, p, max_new_tokens=5) for p in prompts]
    sampled = tfi.generate_batch(m, prompts, max_new_tokens=5, temperature=1.0, seed=4)
    assert sampled == [tfi.generate(m, p, max_new_tokens=5, temperature=1.0, seed=4 + i) for i, p in enumerate(prompts)]

    def zero(a, name):
        a[:] = 0
    hooked = tfi.generate_batch(m, prompts, max_new_tokens=5, hooks=[None, {"blocks.1.hook_attn_out": zero}, None])
    assert hooked[0] == tfi.generate(m, prompts[0], max_new_tokens=5)
    assert hooked[1] == tfi.generate(m, prompts[1], max_new_tokens=5, hooks={"blocks.1.hook_attn_out": zero})
    assert tfi.generate_batch(m, prompts, max_new_tokens=5, hooks={"blocks.1.hook_attn_out": zero}) == \
        [tfi.generate(m, p, max_new_tokens=5, hooks={"blocks.1.hook_attn_out": zero}) for p in prompts]
    rows = {i: [] for i in range(3)}
    caps = [{"blocks.0.hook_resid_post": (lambda i: lambda a, n: rows[i].append(a.shape[0]))(i)} for i in range(3)]
    tfi.generate_batch(m, prompts, max_new_tokens=3, captures=caps)
    assert rows == {0: [len(TOKENS), 1, 1], 1: [3, 1, 1], 2: [6, 1, 1]}  # each its prompt, then one row per step
    new, traces = tfi.generate_batch(m, prompts, max_new_tokens=4, trace=True)
    assert len(traces) == 3 and all(len(t) == 4 for t in traces)
    for p, toks, t in zip(prompts, new, traces):
        _, one = tfi.generate(m, p, max_new_tokens=4, trace=True)
        assert [s["token"] for s in t] == toks == [s["token"] for s in one]
        assert [s["prob"] for s in t] == pytest.approx([s["prob"] for s in one], rel=1e-4)
    with pytest.raises(ValueError, match="one per prompt"):
        tfi.generate_batch(m, prompts, hooks=[None])


def test_generate_speculative(tfi, tmp_path):
    """speculate=K: greedy output = plain greedy whoever proposes (prompt lookup, another model, the model
    itself), with hooks and the trace too; stats counts the steps; sampling keeps the model's distribution."""
    _, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    torch.manual_seed(1)
    other_path = tmp_path / "draft.safetensors"
    export_model(DecoderLM(tiny(d_model=16, n_layers=1)).eval(), other_path)
    draft = tfi.TransformerModel.load(str(other_path))
    plain = tfi.generate(m, TOKENS, max_new_tokens=12)
    for k in (1, 4):
        for d in (None, draft, m):
            stats = {}
            assert tfi.generate(m, TOKENS, max_new_tokens=12, speculate=k, draft=d, stats=stats) == plain
            assert stats["steps"] + stats["accepted"] == 12 and stats["accepted"] <= stats["drafted"]
            if d is m:
                assert stats["accepted"] == stats["drafted"]
    assert tfi.generate(m, TOKENS, max_new_tokens=12, speculate=3, ngram=1) == plain

    def half(a, name):
        a *= 0.5
    hooks = {"blocks.0.hook_attn_out": half}
    assert tfi.generate(m, TOKENS, max_new_tokens=8, hooks=hooks, speculate=3, draft=m) == \
        tfi.generate(m, TOKENS, max_new_tokens=8, hooks=hooks)
    new, steps = tfi.generate(m, TOKENS, max_new_tokens=6, trace=True, speculate=3, draft=draft)
    new0, steps0 = tfi.generate(m, TOKENS, max_new_tokens=6, trace=True)
    assert new == new0 and [s["position"] for s in steps] == [s["position"] for s in steps0]
    assert [s["prob"] for s in steps] == pytest.approx([s["prob"] for s in steps0], rel=1e-4)
    for s, s0 in zip(steps, steps0):
        np.testing.assert_allclose(s["lens"]["prob"], s0["lens"]["prob"], rtol=1e-4, atol=1e-6)
    # Hooks that keep state or pick a row: the same text, calls and state as without speculation.
    def counting():
        seen = []

        def edit(a, name):
            seen.append(a.shape)
            if len(seen) % 3 == 0:
                a[-1] *= -1
        return {"blocks.0.hook_attn_out": edit}, seen

    def carrying():
        kept = []

        def use(a, name):
            kept.append(a.shape)
            if len(kept) > 1:
                a += 0.5 * np.tanh(saved[0])

        saved = [None]

        def save(a, name):
            saved[0] = a[-1].copy()
        return {"blocks.0.hook_attn_out": use, "blocks.1.hook_resid_post": save}, kept
    for make in (counting, carrying):
        hooks, seen = make()
        want = tfi.generate(m, TOKENS, max_new_tokens=10, hooks=hooks)
        calls = list(seen)
        for d in (None, draft, m):
            hooks, seen = make()
            stats = {}
            assert tfi.generate(m, TOKENS, max_new_tokens=10, hooks=hooks, speculate=4, draft=d, stats=stats) == want
            assert seen == calls and calls[0][0] == len(TOKENS) and "reruns" in stats
    # Sampling: the second token, the first one a step can propose, follows the model's distribution.
    softmax = lambda logits: torch.softmax(torch.tensor(logits, dtype=torch.float64) / 2.0, 0).numpy()
    first = softmax(m.forward(TOKENS)[-1])
    p = sum(first[a] * softmax(m.forward(TOKENS + [a])[-1]) for a in range(V))
    n = 3000
    for d in (None, draft):
        counts = np.zeros(V)
        for seed in range(n):
            counts[tfi.generate(m, TOKENS, max_new_tokens=3, temperature=2.0, seed=seed, speculate=2, draft=d)[1]] += 1
        assert np.all(np.abs(counts / n - p) <= 5 * np.sqrt(p * (1 - p) / n) + 1e-3)
    with pytest.raises(ValueError, match="draft needs speculate"):
        tfi.generate(m, TOKENS, draft=draft)
    with pytest.raises(ValueError, match="ngram"):
        tfi.generate(m, TOKENS, speculate=2, ngram=0)


def test_jacobian_lens(tfi, tmp_path):
    from indranet.export import residual_jacobians

    model, path = exported(tmp_path, n_layers=3)
    m = tfi.TransformerModel.load(str(path))
    prompts = [TOKENS, CORRUPT, [1, 2, 3, 4], TOKENS[:8]]  # the third has no valid position
    ref = [residual_jacobians(model, torch.tensor(t), 3) for t in (prompts[0], prompts[1], prompts[3])]
    want = [torch.stack([r[layer] for r in ref]).mean(0).numpy() for layer in range(2)]
    seen = []
    lens = tfi.fit_jacobian_lens(m, prompts, skip_first=3, max_len=9, progress=lambda i, n: seen.append((i, n)))
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert lens.layers == [0, 1] and lens.n_prompts == 3 and lens.d_model == 32
    for layer in range(2):
        np.testing.assert_allclose(lens.jacobian(layer), want[layer], atol=1e-5)

    lens.save(str(tmp_path / "lens.safetensors"))
    loaded = tfi.JacobianLens.load(str(tmp_path / "lens.safetensors"))
    np.testing.assert_allclose(loaded.jacobian(1), lens.jacobian(1), rtol=1e-3, atol=1e-6)

    _, cache = m.run_with_cache(TOKENS, names=["blocks.1.hook_resid_post"])
    h = cache["blocks.1.hook_resid_post"]
    np.testing.assert_allclose(lens.transport(1, h), h @ want[1].T, atol=1e-4)
    np.testing.assert_allclose(lens.transport(1, h[2]), want[1] @ h[2], atol=1e-4)
    entries = tfi.jacobian_lens(m, lens, TOKENS, pos=-1, target=7, k=4)
    assert [e["stage"] for e in entries] == ["L0", "L1", "L2"] and len(entries[0]["top_tokens"]) == 4
    assert entries[-1]["top_tokens"] == tfi.logit_lens(m, TOKENS, pos=-1, k=4)[-1]["top_tokens"]
    with torch.no_grad():
        logits = model.ln_final(torch.tensor(want[1] @ h[-1])[None]) @ model.embed.weight.T
    assert entries[1]["top_tokens"][0] == int(logits.argmax())

    # Some tokens' vectors, without the whole lens: rows of W_U J.
    v = tfi.jacobian_token_vectors(m, prompts, [7, 3], skip_first=3, max_len=9)
    assert v.shape == (2, 2, 32)
    np.testing.assert_allclose(v[1, 0], lens.token_vector(m, 1, 7), atol=1e-5)
    np.testing.assert_allclose(v[1, 0], m.weight("embed.weight")[7] @ want[1], atol=1e-4)
    ids = [7, 3, 7]
    vectors = lens.token_vectors(m, 1, token_ids=ids)
    np.testing.assert_allclose(vectors, v[1, [0, 1, 0]], atol=1e-5)
    np.testing.assert_allclose(vectors, m.weight("embed.weight")[ids] @ want[1], atol=1e-4)
    assert lens.token_vectors(m, 1, []).shape == (0, m.d_model)
    assert lens.token_vectors(m, 1, [3]).shape == (1, m.d_model)
    with pytest.raises(IndexError):
        lens.token_vectors(m, 1, [3, m.vocab_size])
    with pytest.raises(IndexError):
        lens.token_vectors(m, 2, ids)

    halves = [tfi.fit_jacobian_lens(m, p, layers=[1], skip_first=3, max_len=9) for p in (prompts[:2], prompts[2:])]
    merged = tfi.JacobianLens.merge(halves)
    assert merged.n_prompts == 3 and merged.layers == [1]
    np.testing.assert_allclose(merged.jacobian(1), want[1], atol=1e-5)

    def stop(done, total):  # raising stops the fit; the checkpoint resumes it
        if done == 2:
            raise KeyError("stop")
    ck = str(tmp_path / "fit.checkpoint")
    with pytest.raises(KeyError):
        tfi.fit_jacobian_lens(m, prompts, skip_first=3, max_len=9, checkpoint=ck, checkpoint_seconds=0, progress=stop)
    resumed = []
    again = tfi.fit_jacobian_lens(m, prompts, skip_first=3, max_len=9, checkpoint=ck,
                                  progress=lambda i, n: resumed.append(i))
    assert resumed == [3, 4]
    np.testing.assert_array_equal(again.jacobian(0), lens.jacobian(0))
    with pytest.raises(IndexError):
        lens.jacobian(2)
    # A prompt with a NaN in its Jacobian is left out, with a warning.
    with torch.no_grad():
        model.embed.weight[50] = float("nan")
    export_model(model, tmp_path / "nan.safetensors")
    bad = tfi.TransformerModel.load(str(tmp_path / "nan.safetensors"))
    with pytest.warns(RuntimeWarning, match="NaN or an infinity: 1$"):
        left = tfi.fit_jacobian_lens(bad, [TOKENS, [50] * 9, CORRUPT], skip_first=3)
    assert left.n_prompts == 2 and np.isfinite(left.jacobian(0)).all()
    assert left.save(str(tmp_path / "left.safetensors")) == []
    runs, fell_back = m.half_counts  # an fp32 model: no fp16 work
    assert (runs, fell_back) == (0, 0)
    with pytest.raises(ValueError):
        tfi.fit_jacobian_lens(m, [[1, 2]], skip_first=3)


@pytest.mark.parametrize("kind", ["linear", "centroid", "regression"])
@pytest.mark.parametrize("dtype,fp16", [("float32", False), ("float16", False), ("float32", True)])
def test_probe_export_and_native_capture(tfi, tmp_path, kind, dtype, fp16):
    from indranet.probe import CentroidProbe, LinearProbe, RegressionProbe, activation_batches, fit_batches

    source, path = exported(tmp_path, n_kv_heads=2)
    native = tfi.TransformerModel.load(str(path))
    hook = "blocks.0.attn.hook_k"
    cls = {"linear": LinearProbe, "centroid": CentroidProbe, "regression": RegressionProbe}[kind]
    probe = cls(16, 2, input_hook=hook)
    prompts = [[4, 1, 2], [2], [1, 5]]
    for rows in ("all", "last"):
        labels = [torch.tensor(seq) % 2 for seq in prompts]
        if kind == "regression":
            labels = [torch.stack([y, 2 * y], 1).float() for y in labels]
        if rows == "last":
            labels = [y[-1] for y in labels]
        x, y = next(activation_batches(native, prompts, labels, probe, rows=rows))
        ref, targets = next(activation_batches(source, prompts, labels, probe, rows=rows))
        torch.testing.assert_close(x, ref, rtol=1e-4, atol=2e-6)
        torch.testing.assert_close(y, targets)
    fit_batches(probe, [(x, y)])
    path = tmp_path / "probe.safetensors"
    probe.export(path, dtype=dtype)
    m = tfi.ProbeModel.load(str(path), fp16=fp16)
    assert (m.kind, m.input_hook, m.d_in, m.d_out, m.fp16) == (kind, hook, 16, 2, fp16)
    assert m.weight_bytes == 32 * (2 if fp16 else 4) + 8
    w = probe.linear.weight.detach()
    if dtype == "float16" or fp16:
        w = w.half().float()
    expected = torch.nn.functional.linear(x, w, probe.linear.bias.detach())
    np.testing.assert_allclose(m.predict(x.numpy()), expected.numpy(), atol=2e-6, rtol=1e-5)
    assert m.predict(np.empty((0, 16), np.float32)).shape == (0, 2)
    with pytest.raises(ValueError):
        m.predict(np.ones((1, 15), np.float32))


@pytest.mark.parametrize("kind", ["sae", "transcoder"])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("fp16", [False, True])
def test_sparse_training_export_and_feature_edit(tfi, tmp_path, kind, dtype, fp16):
    from indranet.sparse import SAE, Transcoder, activation_batches

    torch_model, path = exported(tmp_path, n_kv_heads=2)
    m = tfi.TransformerModel.load(str(path))
    prompts = [TOKENS, CORRUPT[:5], CORRUPT]
    learner = (SAE(32, 48, 5, hook="blocks.0.hook_resid_mid") if kind == "sae"
               else Transcoder(32, 48, 5, layer=0))
    x, y = next(activation_batches(m, prompts, learner))
    px, py = next(activation_batches(torch_model, prompts, learner))
    torch.testing.assert_close(x, px, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(y, py, rtol=1e-4, atol=2e-6)
    learner.fit(m, prompts, calibrate=True)
    sparse_path = tmp_path / "features.safetensors"
    learner.export(sparse_path, dtype=dtype)
    sparse = tfi.SparseModel.load(str(sparse_path), fp16=fp16)
    assert sparse.fp16 == fp16
    assert sparse.weight_bytes == 2*32*48*(2 if fp16 else 4) + (32+48)*4
    assert (sparse.kind, sparse.input_hook, sparse.output_hook) == (kind, learner.input_hook, learner.output_hook)
    assert (sparse.d_in, sparse.d_out, sparse.width, sparse.k) == (32, 32, 48, 5)

    # Compare to the exact storage precision. Rounding can change the top-k boundary.
    def stored(w):
        return w.half().float() if fp16 or dtype == "float16" else w

    with torch.no_grad():
        enc = learner.encoder.weight / learner.input_scale
        bias = learner.encoder.bias - enc @ learner.input_center
        v, i = (x @ stored(enc).T + bias).topk(learner.k)
        ref = torch.zeros(len(x), learner.width).scatter(1, i, v.relu())
        W = stored(learner.decoder.weight * learner.output_scale)
        expected = ref @ W.T + (learner.decoder.bias * learner.output_scale + learner.output_center)
        if dtype == "float32" and not fp16:
            torch.testing.assert_close(learner(x), expected)
    z = sparse.encode(x.numpy())
    np.testing.assert_allclose(z, ref.numpy(), atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(sparse.decode(z), expected.numpy(), atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(sparse.reconstruct(x.numpy()), expected.numpy(), atol=2e-6, rtol=1e-5)

    # A feature ablation retains the original reconstruction error.
    last = len(TOKENS) - 1
    j = int(z[last].argmax())
    delta = sparse.feature_delta(j, -float(z[last, j]))
    edited = z[last:last+1].copy()
    edited[0, j] = 0
    baseline_error = y[last].numpy() - sparse.decode(z[last:last+1])[0]
    out = sparse.output_hook
    got = {}
    m.forward(TOKENS, hooks={out: tfi.Intervention("add", delta, rows=[-1])},
              captures={out: lambda a, name: got.setdefault(name, a.copy())})
    np.testing.assert_allclose(got[out][:-1], y[:last].numpy(), rtol=1e-4, atol=2e-6)
    np.testing.assert_allclose(got[out][-1], sparse.decode(edited)[0] + baseline_error, atol=2e-6, rtol=1e-4)


def test_sparse_tie_breaking_and_attention_layout(tfi, tmp_path):
    from indranet.sparse import SAE, activation_batches

    reference, path = exported(tmp_path, n_kv_heads=2)
    native = tfi.TransformerModel.load(str(path))
    for hook, d in [("attn.hook_k", 16), ("attn.hook_z", 32)]:
        s = SAE(d, 8, 3, hook="blocks.0." + hook)
        for rows in ("all", "last"):
            prompts = [TOKENS, CORRUPT[:4]]
            a, _ = next(activation_batches(reference, prompts, s, rows=rows))
            b, _ = next(activation_batches(native, prompts, s, rows=rows))
            torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)
    with torch.no_grad():
        s.encoder.weight.zero_()
        s.encoder.bias.fill_(1)
    f = tmp_path / "ties.safetensors"
    s.export(f)
    loaded = tfi.SparseModel.load(str(f))
    assert not loaded.fp16
    np.testing.assert_array_equal(loaded.encode(a.numpy()), s.encode(a).detach().numpy())


def test_sparse_decoder_overflow(tfi, tmp_path):
    from indranet.sparse import SAE

    learner = SAE(1, 1, 1, hook="hook_final")
    with torch.no_grad():
        learner.encoder.weight.fill_(1)
        learner.decoder.weight.fill_(2)
    path = tmp_path / "overflow.safetensors"
    learner.export(path)
    m = tfi.SparseModel.load(str(path))
    # The input and feature are finite. Only the decoder product overflows.
    x = np.array([[np.finfo(np.float32).max]], dtype=np.float32)
    np.testing.assert_array_equal(m.encode(x), x)
    for operation in (m.decode, m.reconstruct):
        with pytest.raises(ValueError, match="sparse decoder output"):
            operation(x)


def test_sparse_cpu_chunks_and_edited_features(tfi, tmp_path):
    from indranet.sparse import Transcoder

    # 129 rows of 1024 scores cross the parallel threshold. Leave a final short chunk.
    torch.manual_seed(51)
    learner = Transcoder(16, 1024, 7, layer=2)
    path = tmp_path / "transcoder.safetensors"
    learner.export(path)
    m = tfi.SparseModel.load(str(path), fp16=True)
    x = np.random.default_rng(3).standard_normal((265, 16), dtype=np.float32)
    old_device, old_threads = tfi.device(), tfi.num_threads()
    try:
        tfi.set_device("cpu")
        tfi.set_num_threads(1)
        z = m.encode(x)
        y = m.reconstruct(x)
        np.testing.assert_allclose(y, m.decode(z), atol=2e-6, rtol=1e-5)
        tfi.set_num_threads(3)
        tfi.set_settings({"batching.max_rows": 129})
        np.testing.assert_allclose(m.encode(x), z, atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(m.reconstruct(x), y, atol=2e-6, rtol=1e-5)
        z[:, 73] -= 2.
        np.testing.assert_allclose(m.decode(z), y + m.feature_delta(73, -2.), atol=2e-6, rtol=1e-5)
        assert m.half_counts == (0, 0)
        assert m.encode(x[:0]).shape == (0, 1024)
        assert m.reconstruct(x[:0]).shape == m.decode(z[:0]).shape == (0, 16)
    finally:
        tfi.reset_setting("batching.max_rows")
        tfi.set_num_threads(old_threads)
        tfi.set_device(old_device)
