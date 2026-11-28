"""Golden tests: the C++ forward pass (the tfi engine) must reproduce PyTorch on every hook point, and its
backward pass must reproduce PyTorch autograd's gradient at every hook point.

Builds the C++ engine (repository root) with make, exports models and reference activations, and runs
tfi_golden.
Skipped when no C++ toolchain is available.
"""
import ctypes
import itertools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from indranet import DecoderLM, ModelConfig, config_from_preset
from indranet.export import export_model, export_reference

ROOT = Path(__file__).resolve().parents[2]
V = 97

pytestmark = pytest.mark.skipif(shutil.which("make") is None or shutil.which("c++") is None,
                                reason="needs make and a C++ compiler")


@pytest.fixture(scope="module")
def tools():
    subprocess.run(["make", "-s", "-C", str(ROOT), "all"], check=True)
    return ROOT / "build"


def metal_device_available() -> bool:
    """Whether this host has a Metal device, asked of Metal itself (not of the engine under test)."""
    if sys.platform != "darwin":
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    except OSError:
        return False
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    return bool(metal.MTLCreateSystemDefaultDevice())


def tiny(**kw) -> ModelConfig:
    base = dict(vocab_size=V, d_model=32, n_layers=2, n_heads=4, max_seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


# RoPE scaling. Head size 8 (4 frequencies) and original_max_position_embeddings 16 put the
# frequencies on both sides of llama3's and yarn's thresholds within the 12 tokens tested.
ROPE_SCALINGS = [
    dict(rope_scaling=dict(type="linear", factor=4.0)),
    dict(rope_scaling=dict(type="dynamic", factor=4.0, original_max_position_embeddings=16)),
    dict(rope_scaling=dict(type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                           original_max_position_embeddings=16)),
    dict(rope_scaling=dict(type="yarn", factor=4.0, original_max_position_embeddings=16)),
    dict(rope_scaling=dict(type="yarn", factor=4.0, original_max_position_embeddings=64, beta_fast=8, beta_slow=0.5,
                           mscale=1.0, mscale_all_dim=0.5, truncate=False)),
    dict(rope_scaling=dict(type="longrope", short_factor=[1.0, 1.5, 2.5, 4.0], factor=4.0,
                           original_max_position_embeddings=16)),
    dict(rope_fraction=0.5, rope_scaling=dict(type="longrope", short_factor=[1.2, 3.0], attention_factor=1.3,
                                              original_max_position_embeddings=16)),
    dict(rope_scaling=dict(type="linear", factor=4.0), layer_overrides={1: {"rope_scaling": None}}),
]

GRID = [
    dict(norm=n, norm_position=p, positional=pos, mlp=m)
    for n, p, pos, m in itertools.product(
        ["rmsnorm", "layernorm"], ["pre", "post", "sandwich"],
        ["rope", "alibi", "learned", "sinusoidal", "none"], ["swiglu", "mlp", "none"])
]
EXTRA = [
    dict(n_kv_heads=1), dict(n_kv_heads=2), dict(qk_norm=True), dict(qk_norm=True, norm="layernorm", bias=True),
    dict(sliding_window=3), dict(sliding_window=3, positional="alibi"),
    dict(attn_logit_softcap=5.0, final_logit_softcap=10.0), dict(parallel_residual=True),
    dict(parallel_residual=True, mlp="none"), dict(rope_fraction=0.5), dict(d_head=16),
    *ROPE_SCALINGS,
    dict(bias=["qkv"]), dict(bias=["qkv"], n_kv_heads=2, qk_norm=True), dict(bias=["o", "mlp"], norm="layernorm"),
    dict(bias=["norm"], norm="layernorm", qk_norm=True, mlp="mlp"), dict(bias=["qkv", "o"], layer_overrides={1: {"bias": True}}),
    dict(bias=True, tie_embeddings=False, embed_scale=True), dict(mlp="geglu", activation="gelu_tanh"),
    dict(mlp="glu", activation="relu2"), dict(mlp="mlp", activation="tanh"), dict(norm="none"),
    dict(attn_scale=0.3), dict(n_heads=6, d_model=36),
    dict(d_mlp=0), dict(d_mlp=0, mlp="mlp"),  # 0: the default width, as indranet reads it (`d_mlp or default`)
    dict(layer_overrides={0: {"mlp": "none"}, 1: {"positional": "none", "sliding_window": 4}}),
    dict(positional="learned", layer_overrides={1: {"positional": "rope"}}),
    dict(layer_overrides={0: {"n_heads": 2}}),
    dict(n_layers=3, layer_overrides={0: {"n_heads": 2}, 2: {"n_heads": 8, "d_head": 2}}),
    dict(positional="none", d_head=1, layer_overrides={1: {"positional": "rope", "d_head": 2}}),
    dict(norm="layernorm", layer_overrides={1: {"norm_position": "post"}}),
]
MIXED_HEADS = dict(n_layers=3, layer_overrides={0: {"n_heads": 2}, 2: {"n_heads": 8, "d_head": 2}})


def _id(c):
    return ",".join(f"{k}={v}" for k, v in c.items()) or "default"


def _golden(tools, tmp_path, model, tokens, metric, tol="1e-4"):
    with torch.no_grad():  # sharpen attention so masking bugs show up
        for b in model.blocks:
            b.attn.q_proj.weight.mul_(10)
            b.attn.k_proj.weight.mul_(10)
    export_model(model, tmp_path / "model.safetensors")
    export_reference(model, tokens, tmp_path / "ref.safetensors", metric=metric, jacobian=2)
    r = subprocess.run([str(tools / "tfi_golden"), str(tmp_path / "model.safetensors"), str(tmp_path / "ref.safetensors"), tol],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("opts", GRID + EXTRA, ids=_id)
def test_cpp_matches_pytorch(tools, tmp_path, opts):
    torch.manual_seed(0)
    # Gradients of a logit difference at an inner position (later positions get zero gradient).
    _golden(tools, tmp_path, DecoderLM(tiny(**opts)), torch.randint(0, V, (12,)), metric=(10, 3, 5))


@pytest.mark.parametrize("name", ["llama", "gpt2", "vanilla", "gemma2", "attn_only_2l", "gelu_2l"])
def test_cpp_matches_pytorch_presets(tools, tmp_path, name):
    torch.manual_seed(0)
    model = DecoderLM(config_from_preset(name, vocab_size=V, max_seq_len=64, d_model=64, d_head=16, n_heads=4,
                                         n_kv_heads=None, n_layers=3))
    _golden(tools, tmp_path, model, torch.randint(0, V, (20,)), metric=(19, 3, -1))  # log-probability metric


@pytest.mark.parametrize("opts", [dict(), dict(norm="layernorm", positional="learned", mlp="mlp", bias=True),
                                  dict(tie_embeddings=False, n_kv_heads=2, qk_norm=True), MIXED_HEADS], ids=_id)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_export_matches_pytorch(tools, tmp_path, opts, dtype):
    """export_model(dtype="float16" / "bfloat16") files: the C++ side computes what PyTorch computes with
    the weight matrices rounded to that type, loading them as float32 and as fp16 (fp16 files: taken as
    they are; bf16 files: converted, which is exact for all but values under about 7.6e-6)."""
    torch.manual_seed(0)
    model = DecoderLM(tiny(**opts))
    with torch.no_grad():
        for b in model.blocks:  # sharpen attention, as _golden does
            b.attn.q_proj.weight.mul_(10)
            b.attn.k_proj.weight.mul_(10)
    export_model(model, tmp_path / "model.safetensors", dtype=dtype)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.copy_(p.to(getattr(torch, dtype)).float())
    export_reference(model, torch.randint(0, V, (12,)), tmp_path / "ref.safetensors", metric=(10, 3, 5))
    for fmt in ["fp32", "fp16"]:
        r = subprocess.run([str(tools / "tfi_golden"), str(tmp_path / "model.safetensors"), str(tmp_path / "ref.safetensors"),
                            "1e-4", fmt], capture_output=True, text=True)
        assert r.returncode == 0, fmt + "\n" + r.stdout + r.stderr


def test_golden_rejects_nan(tools, tmp_path):
    torch.manual_seed(0)
    model = DecoderLM(tiny())
    export_reference(model, torch.randint(0, V, (12,)), tmp_path / "ref.safetensors")
    with torch.no_grad():
        model.blocks[-1].mlp.down.weight.fill_(float("nan"))
    export_model(model, tmp_path / "model.safetensors")
    r = subprocess.run([str(tools / "tfi_golden"), str(tmp_path / "model.safetensors"), str(tmp_path / "ref.safetensors")],
                       capture_output=True, text=True)
    assert r.returncode == 1, r.stdout
    assert "DIFF     logits" in r.stdout


@pytest.mark.parametrize("opts", [dict(), dict(norm="layernorm", positional="learned", mlp="mlp", bias=True),
                                  MIXED_HEADS], ids=_id)
def test_cli_commands(tools, tmp_path, opts):
    torch.manual_seed(0)
    path = tmp_path / "model.safetensors"
    export_model(DecoderLM(tiny(**opts)), path)
    toks = ",".join(str(t) for t in [5, 9, 13, 2, 7, 5, 9, 13, 2])
    corrupt = ",".join(str(t) for t in [5, 9, 40, 2, 7, 5, 9, 13, 2])
    commands = {
        "info": ([], "hook points"),
        "run": (["--tokens", toks], "mean next-token loss"),
        "lens": (["--repeat-random", "6"], "logit lens"),
        "dla": (["--tokens", toks, "--target", "7", "--other", "3"], "sum of parts"),
        "heads": (["--seg", "6", "--samples", "2"], "two-hop induction"),
        "patch": (["--clean", toks, "--corrupt", corrupt, "--target", "7", "--site", "heads"], "activation patching"),
        "ablate": (["--tokens", toks, "--reference-random", "3"], "means over 3 reference sequences, one per position"),
        "circuits": ([], "OV path copying"),
    }
    for cmd, (args, expected) in commands.items():
        r = subprocess.run([str(tools / "indra"), cmd, str(path), *args], capture_output=True, text=True)
        assert r.returncode == 0, f"{cmd}: {r.stderr}"
        assert expected in r.stdout, f"{cmd}: {r.stdout}"
    bad = subprocess.run([str(tools / "indra"), "dla", str(path), "--tokens", toks], capture_output=True, text=True)
    assert bad.returncode == 1 and "missing --target" in bad.stderr
    # An option the command doesn't read is an error, not silently ignored.
    typo = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", corrupt, "--target", "7",
                           "--methdo", "attribution"], capture_output=True, text=True)
    assert typo.returncode == 1 and "patch has no option --methdo (did you mean --method?)" in typo.stderr
    other = subprocess.run([str(tools / "indra"), "run", str(path), "--tokens", toks, "--mode", "zero"],
                           capture_output=True, text=True)
    assert other.returncode == 1 and "run has no option --mode (it is an option of ablate)" in other.stderr
    zero = subprocess.run([str(tools / "indra"), "ablate", str(path), "--tokens", toks, "--mode", "zero"],
                          capture_output=True, text=True)
    assert zero.returncode == 0 and "zero-ablated" in zero.stdout
    # Mean ablation must not fall back to averaging over the input itself (that leaks later tokens).
    leak = subprocess.run([str(tools / "indra"), "ablate", str(path), "--tokens", toks], capture_output=True, text=True)
    assert leak.returncode == 1 and "reference sequences" in leak.stderr
    # Patching with no gap (identical inputs) explains itself and shows finite raw effects, not NaN.
    same = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", toks, "--target", "7"],
                          capture_output=True, text=True)
    assert same.returncode == 0 and "doesn't change this metric" in same.stdout
    table = same.stdout.split("\n\n", 1)[1]
    assert "0.000" in table and " . " not in table and "nan" not in table.lower()
    raw = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", corrupt,
                          "--target", "7", "--site", "heads", "--raw"], capture_output=True, text=True)
    assert raw.returncode == 0 and "raw effect of each patch" in raw.stdout
    for site in ["resid_pre", "heads"]:
        atp = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", corrupt, "--target", "7",
                              "--site", site, "--method", "attribution", "--steps", "3", "--compare"],
                             capture_output=True, text=True)
        assert atp.returncode == 0, atp.stderr
        assert "attribution patching" in atp.stdout and "agreement over" in atp.stdout
    mixed = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", corrupt, "--target", "7",
                            "--site", "heads", "--method", "mixed", "--verify", "3", "--compare"], capture_output=True, text=True)
    assert mixed.returncode == 0, mixed.stderr
    assert "mixed patching" in mixed.stdout and "the 3 largest estimates" in mixed.stdout
    assert mixed.stdout.split("exact patching for comparison")[0].count("*") == 4  # 3 marked entries + the legend
    # Swapping clean and corrupted flips the gap's sign; the summary's sizes must not depend on it.
    unverified = {}
    for order, (c, k) in {"as given": (toks, corrupt), "swapped": (corrupt, toks)}.items():
        out = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", c, "--corrupt", k, "--target", "7",
                              "--site", "heads", "--method", "mixed", "--verify", "3"], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        gap = float(out.stdout.split("gap ")[1].split()[0].strip("),"))
        unverified[order] = (gap, float(out.stdout.split("largest estimate left unverified: ")[1].split()[0]))
    assert unverified["as given"][0] * unverified["swapped"][0] < 0
    assert all(v > 0 for _, v in unverified.values()), unverified
    # --no-gpu and TFI_NO_GPU keep patching on the CPU; this model is too small to use the GPU anyway.
    patch_args = [str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", corrupt, "--target", "7"]
    default = subprocess.run(patch_args, capture_output=True, text=True)
    no_gpu = subprocess.run(patch_args + ["--no-gpu"], capture_output=True, text=True)
    env_no_gpu = subprocess.run(patch_args, capture_output=True, text=True, env={**os.environ, "TFI_NO_GPU": "1"})
    assert default.returncode == no_gpu.returncode == env_no_gpu.returncode == 0, no_gpu.stderr + env_no_gpu.stderr
    assert default.stdout == no_gpu.stdout == env_no_gpu.stdout
    help_text = subprocess.run([str(tools / "indra"), "--help"], capture_output=True, text=True).stdout
    assert "--no-gpu" in help_text and "--fp16" in help_text
    fp16 = subprocess.run(patch_args + ["--fp16"], capture_output=True, text=True)
    assert fp16.returncode == 0 and "--fp16" in fp16.stdout, fp16.stderr
    # --fp16 stores the weights in fp16 even without the GPU; --fp32 is the default.
    fp16_cpu = subprocess.run(patch_args + ["--fp16", "--no-gpu"], capture_output=True, text=True)
    assert fp16_cpu.returncode == 0 and "weights are stored in fp16" in fp16_cpu.stdout, fp16_cpu.stderr
    assert fp16_cpu.stdout.split("\n\n")[-1] != default.stdout.split("\n\n")[-1]  # really rounded
    # --device: cpu = --no-gpu; both is the default; gpu runs even this tiny model on the GPU (macOS).
    for dev, want in [("cpu", no_gpu.stdout), ("both", default.stdout)]:
        r = subprocess.run(patch_args + ["--device", dev], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout == want, r.stderr
    # GPU-only works exactly where there is a Metal device; elsewhere it is an error that says why.
    gpu = subprocess.run(patch_args + ["--device", "gpu"], capture_output=True, text=True)
    if metal_device_available():
        assert gpu.returncode == 0, gpu.stderr
    else:
        assert gpu.returncode == 1 and "GPU-only" in gpu.stderr, (gpu.returncode, gpu.stderr)
    bad = subprocess.run(patch_args + ["--device", "tpu"], capture_output=True, text=True)
    assert bad.returncode == 1 and "--device must be cpu, both or gpu" in bad.stderr
    clash = subprocess.run(patch_args + ["--device", "gpu", "--no-gpu"], capture_output=True, text=True)
    assert clash.returncode == 1 and "contradicts" in clash.stderr
    fp32 = subprocess.run(patch_args + ["--fp32"], capture_output=True, text=True)
    assert fp32.returncode == 0 and fp32.stdout == default.stdout
    both = subprocess.run(patch_args + ["--fp16", "--fp32"], capture_output=True, text=True)
    assert both.returncode == 1 and "not both" in both.stderr
    info16 = subprocess.run([str(tools / "indra"), "info", str(path), "--fp16"], capture_output=True, text=True).stdout
    info32 = subprocess.run([str(tools / "indra"), "info", str(path)], capture_output=True, text=True).stdout
    assert "weights       fp16" in info16 and "weights       float32" in info32
    run_args = [str(tools / "indra"), "run", str(path), "--tokens", toks]
    run16 = subprocess.run(run_args + ["--fp16"], capture_output=True, text=True)
    run32 = subprocess.run(run_args, capture_output=True, text=True)
    assert run16.returncode == 0 and "weights are stored in fp16" in run16.stdout
    loss = lambda out: float(out.split("mean next-token loss")[1].split()[0].strip(":"))  # noqa: E731
    assert loss(run16.stdout) == pytest.approx(loss(run32.stdout), rel=1e-2)
    ablate_args = [str(tools / "indra"), "ablate", str(path), "--tokens", toks, "--mode", "zero"]
    ablate = subprocess.run(ablate_args, capture_output=True, text=True)
    ablate_cpu = subprocess.run(ablate_args + ["--no-gpu"], capture_output=True, text=True)
    assert ablate.returncode == ablate_cpu.returncode == 0 and ablate.stdout == ablate_cpu.stdout, ablate_cpu.stderr
    ablate_fp16 = subprocess.run(ablate_args + ["--fp16", "--no-gpu"], capture_output=True, text=True)
    assert ablate_fp16.returncode == 0 and "weights are stored in fp16" in ablate_fp16.stdout
    bad_method = subprocess.run([str(tools / "indra"), "patch", str(path), "--clean", toks, "--corrupt", corrupt,
                                 "--target", "7", "--method", "fast"], capture_output=True, text=True)
    assert bad_method.returncode == 1 and "--method must be" in bad_method.stderr



@pytest.mark.parametrize("opts", [dict(), dict(norm="layernorm", positional="learned", mlp="mlp", bias=True),
                                  MIXED_HEADS], ids=_id)
def test_cli_generate(tools, tmp_path, opts):
    """indra generate: greedy = indranet's generate; token ids without a vocabulary, text with one; sampling
    is reproducible; options are checked."""
    torch.manual_seed(0)
    model = DecoderLM(tiny(**opts)).eval()
    path = tmp_path / "model.safetensors"
    export_model(model, path)
    prompt = [5, 9, 13, 2, 7]
    with torch.no_grad():
        want = model.generate(torch.tensor([prompt]), 10, temperature=0)[0, len(prompt):].tolist()
    gen = [str(tools / "indra"), "generate", str(path), "--tokens", ",".join(map(str, prompt))]
    r = subprocess.run(gen + ["--max-new", "10"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    shown, new = r.stdout.strip().split(" |")
    assert shown == ",".join(map(str, prompt)) and [int(t) for t in new.split()] == want
    assert "10 new tokens" in r.stderr
    stop = subprocess.run(gen + ["--max-new", "10", "--stop", str(want[3])], capture_output=True, text=True)
    assert [int(t) for t in stop.stdout.split(" |")[1].split()][-1] == want[3]
    sample = gen + ["--max-new", "10", "--temperature", "1", "--top-p", "0.9", "--seed", "4"]
    assert subprocess.run(sample, capture_output=True, text=True).stdout == subprocess.run(sample, capture_output=True, text=True).stdout
    traced = subprocess.run(gen + ["--max-new", "6", "--trace"], capture_output=True, text=True)
    assert traced.returncode == 0, traced.stderr
    table = traced.stdout.split("top-1 from")[1].strip().split("\n")[1:]
    assert len(table) == 6 and [int(r.split()[1]) for r in table] == want[:6]  # one row per new token, its id
    for bad, msg in [(["--temperature", "-1"], "temperature"), (["--top-p", "2"], "top_p"), (["--stop", "999"], "outside the vocabulary")]:
        r = subprocess.run(gen + bad, capture_output=True, text=True)
        assert r.returncode == 1 and msg in r.stderr, r.stderr
    # With a vocabulary: the text, then its continuation.
    vocab = [chr(ord("a") + i % 26) + (str(i // 26) if i >= 26 else "") for i in range(V)]
    export_model(model, tmp_path / "vocab.safetensors", vocab=vocab)
    r = subprocess.run([str(tools / "indra"), "generate", str(tmp_path / "vocab.safetensors"), "--text", "fjnch",
                        "--max-new", "10"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "fjnch" + "".join(vocab[t] for t in want) + "\n"

def test_export_rejects_custom_components(tmp_path):
    from torch import nn
    from indranet import register

    @register("norm", "export_test_norm")
    class Custom(nn.LayerNorm):
        def __init__(self, dim, cfg):
            super().__init__(dim)

    with pytest.raises(ValueError, match="no C\\+\\+ implementation"):
        export_model(DecoderLM(tiny(norm="export_test_norm")), tmp_path / "m.safetensors")


def test_cli_jlens(tools, tmp_path):
    """indra jlens-fit and indra lens --jlens, and published .pt lenses through indranet_hf.jlens."""
    from indranet.export import residual_jacobians
    from indranet_hf.jlens import convert_lens, main
    from indranet_hf.tensors import Shards

    torch.manual_seed(0)
    model = DecoderLM(tiny(n_layers=3))
    path, lens = tmp_path / "model.safetensors", tmp_path / "lens.safetensors"
    export_model(model, path)
    ids = torch.randint(0, V, (3, 12))
    (tmp_path / "prompts.txt").write_text("\n".join(",".join(map(str, r.tolist())) for r in ids) + "\n1,2\n")

    def indra(*args, ok=True):
        r = subprocess.run([str(tools / "indra"), *map(str, args)], capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r.stdout + r.stderr

    fit = ["jlens-fit", path, "--text-file", tmp_path / "prompts.txt", "--skip-first", 2, "--out", lens]
    out = indra(*fit, "--save-fp32")
    assert "fitted on 3 of 4 prompts" in out and "1 left out: fewer than 4 tokens" in out
    assert not (tmp_path / "lens.safetensors.checkpoint").exists()

    def load_file(f):
        shards = Shards([f])
        return {n: torch.from_numpy(shards.get(n).copy()) for n in shards.names()}

    got = load_file(lens)
    want = [torch.stack(J).mean(0) for J in zip(*[residual_jacobians(model, r, 2) for r in ids])]
    for layer in range(2):
        torch.testing.assert_close(got[f"J.{layer}"], want[layer], atol=1e-5, rtol=1e-4)
    out = indra("lens", path, "--jlens", lens, "--tokens", "1,2,3,4,5")
    assert "Jacobian lens (fitted on 3 prompts) at position 4" in out and "\nL0 " in out and "\nL2 " in out
    assert "logit lens" in indra("lens", path, "--tokens", "1,2,3,4,5")
    # --chunk: the text's 12 tokens as three prompts of 4; --layers; --random.
    (tmp_path / "one.txt").write_text(",".join(map(str, ids[0].tolist())))
    out = indra("jlens-fit", path, "--text-file", tmp_path / "one.txt", "--chunk", "--max-len", 4, "--skip-first", 2,
                "--layers", 1, "--out", lens)
    assert "1 layers, fitted on 3 of 3 prompts" in out
    assert "fitted on 2 of 2" in indra("jlens-fit", path, "--random", 2, "--max-len", 8, "--skip-first", 2, "--out", lens)
    # Errors.
    assert "missing --out" in indra("jlens-fit", path, "--random", 2, ok=False)
    assert "give --text-file F or --random N" in indra("jlens-fit", path, "--out", lens, ok=False)
    assert "layers 0 to 1" in indra(*fit, "--layers", 2, ok=False)
    assert "not a Jacobian lens file" in indra("lens", path, "--jlens", path, "--tokens", "1,2", ok=False)
    export_model(DecoderLM(tiny(d_model=64)), tmp_path / "other.safetensors")
    assert "d_model 32" in indra("lens", tmp_path / "other.safetensors", "--jlens", lens, "--tokens", "1,2", ok=False)

    # Warnings: a prompt with a NaN in its Jacobian; fp16 multiplies with gradients beyond fp16's range.
    nan = DecoderLM(tiny(n_layers=3))
    with torch.no_grad():
        nan.embed.weight[5] = float("nan")
    export_model(nan, tmp_path / "nan.safetensors")
    (tmp_path / "nan.txt").write_text("1,2,3,4,6,7\n1,5,3,4,6,7\n")
    out = indra("jlens-fit", tmp_path / "nan.safetensors", "--text-file", tmp_path / "nan.txt", "--skip-first", 2,
                "--out", tmp_path / "n.safetensors")
    assert "fitted on 1 of 2 prompts" in out and "NaN or an infinity: 1" in out
    if metal_device_available():
        large = DecoderLM(tiny(n_layers=3))
        with torch.no_grad():
            large.blocks[2].mlp.down.weight.mul_(3e5)
            for b in large.blocks:  # in the forward passes too, at the MLPs' hidden layers
                b.mlp.up.weight.mul_(2e4)
                b.mlp.gate.weight.mul_(2e4)
        export_model(large, tmp_path / "large.safetensors")
        args = ["jlens-fit", tmp_path / "large.safetensors", "--fp16", "--device", "gpu", "--random", 2, "--max-len", 12,
                "--skip-first", 2, "--out", tmp_path / "n.safetensors"]
        out = indra(*args)
        assert "note: " in out and "GPU runs had values beyond fp16's range and were done in float32" in out
        assert "--fp32-multiplies is probably faster" in out
        assert "done in float32" not in indra(*args, "--fp32-multiplies")
        # Every command says so, not only jlens-fit.
        run = ["run", tmp_path / "large.safetensors", "--device", "gpu", "--tokens", "1,2,3,4,5,6"]
        out = indra(*run, "--fp16")
        assert "done in float32" in out and "--fp32 is probably faster" in out
        assert "done in float32" not in indra(*run)
        assert "done in float32" not in indra("run", path, "--device", "gpu", "--fp16", "--tokens", "1,2,3")

    # A .pt file as jlens saves it: fp16 matrices.
    torch.save({"J": {i: J.half() for i, J in enumerate(want)}, "n_prompts": 3, "source_layers": [0, 1], "d_model": 32},
               tmp_path / "lens.pt")
    assert main([str(tmp_path / "lens.pt"), str(tmp_path / "converted.safetensors")]) == 0
    for layer in range(2):
        assert torch.equal(load_file(tmp_path / "converted.safetensors")[f"J.{layer}"], want[layer].half())
    assert "fitted on 3 prompts" in indra("lens", path, "--jlens", tmp_path / "converted.safetensors", "--tokens", "1,2,3")
    torch.save({"jacobian_sum": {}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        convert_lens(tmp_path / "bad.pt", tmp_path / "x.safetensors")
    assert main([str(tmp_path / "bad.pt"), str(tmp_path / "x.safetensors")]) == 1
