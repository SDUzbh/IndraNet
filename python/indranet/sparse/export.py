"""Sparse v1 uses affine maps in the transformer's original activation coordinates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import torch

from ..export import save_safetensors
from .model import _SparseMap


@torch.no_grad()
def export_sparse(model: _SparseMap, path: Union[str, Path], *, dtype: str = "float32") -> None:
    if dtype not in ("float32", "float16"):
        raise ValueError("dtype must be 'float32' or 'float16'")
    fields = ("kind", "d_in", "d_out", "width", "k", "input_hook", "output_hook")
    meta = {"version": 1, **{key: getattr(model, key) for key in fields}}
    # Fold fixed calibration into the affine maps. Biases stay in float32.
    enc = model.encoder.weight.float() / model.input_scale.float()
    tensors = {
        "encoder.weight": enc,
        "encoder.bias": model.encoder.bias.float() - enc @ model.input_center.float(),
        "decoder.weight": model.decoder.weight.float() * model.output_scale.float(),
        "decoder.bias": model.decoder.bias.float() * model.output_scale.float() + model.output_center.float(),
    }
    for name, t in tensors.items():
        if dtype == "float16" and t.ndim == 2:
            tensors[name] = t.half()
        if not torch.isfinite(tensors[name]).all():
            raise ValueError(f"{name} contains nonfinite values at the requested precision")
    save_safetensors(tensors, path, {"sparse": json.dumps(meta)})
