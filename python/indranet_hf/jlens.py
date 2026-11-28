"""Convert a Jacobian lens saved by Anthropic's jlens (``JacobianLens.save``, a .pt file) into an IndraNet lens file.

    python -m indranet_hf.jlens lens.pt lens.safetensors
    build/indra lens model.safetensors --jlens lens.safetensors --text "..."

Needs PyTorch, to read the .pt file (tensors only: ``weights_only=True``, so the file can't run code).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Union

import numpy as np

from .tensors import FP16_MAX, write


def convert_lens(source: Union[str, Path], out: Union[str, Path]) -> dict:
    """Write ``source`` as an IndraNet lens file; returns {"layers", "d_model", "n_prompts", "bytes", "float32"}. fp16
    matrices are kept as they are; others are rounded to fp16, or kept in float32 when a value doesn't fit."""
    import torch

    f = torch.load(str(source), map_location="cpu", weights_only=True)
    if not isinstance(f, dict) or not isinstance(f.get("J"), dict) or not f["J"]:
        raise ValueError(f"{source} is not a jlens lens file (a checkpoint of a fit?)")
    d = int(f["d_model"])
    tensors = {}
    for layer in sorted(f["J"]):
        J = f["J"][layer]
        if tuple(J.shape) != (d, d):
            raise ValueError(f"{source}: J[{layer}] has shape {tuple(J.shape)}, expected ({d}, {d})")
        a = J.float().numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"{source}: J[{layer}] has values that are not finite")
        half = np.abs(a).max() <= FP16_MAX
        tensors[f"J.{int(layer)}"] = ("F16" if half else "F32", (d, d),
                                      lambda a=a, half=half: a.astype(np.float16) if half else a)
    n_prompts = int(f.get("n_prompts", 0))
    size = write(Path(out), tensors, {"format": "indranet-jlens", "n_prompts": str(n_prompts), "source": "jlens"})
    return {"layers": sorted(int(k) for k in f["J"]), "d_model": d, "n_prompts": n_prompts, "bytes": size,
            "float32": [int(n[2:]) for n, t in tensors.items() if t[0] == "F32"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m indranet_hf.jlens", description=__doc__.split("\n")[0])
    ap.add_argument("source", help="lens.pt written by jlens")
    ap.add_argument("out", help="output .safetensors file")
    a = ap.parse_args(argv)
    try:
        s = convert_lens(a.source, a.out)
    except (ValueError, KeyError, FileNotFoundError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{a.out}: {len(s['layers'])} layers, d_model {s['d_model']}, {s['n_prompts']} prompts, {s['bytes'] / 1e6:.1f} MB")
    if s["float32"]:
        print(f"note: kept in float32, as a value doesn't fit fp16: layers {', '.join(map(str, s['float32']))}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
