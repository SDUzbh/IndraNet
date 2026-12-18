"""Classification and regression in the original hook coordinates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import torch
from torch import Tensor, nn

from ..export import save_safetensors


class _Probe(nn.Module):
    kind: str

    def __init__(self, d_in: int, d_out: int, input_hook: str):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (d_in, d_out)):
            raise ValueError("probe dimensions must be positive integers")
        if not isinstance(input_hook, str) or not input_hook.strip():
            raise ValueError("a nonempty input_hook is required")
        self.d_in, self.d_out, self.input_hook = d_in, d_out, input_hook
        self.linear = nn.Linear(d_in, d_out)

    def _check_fitted(self):
        if self.kind == "centroid" and not self._fitted:
            raise ValueError("fit the centroid probe before using it")

    def forward(self, x: Tensor) -> Tensor:
        """Raw class scores or regression values, one row per example."""
        self._check_fitted()
        return self.linear(x)

    def fit(self, model, prompts, labels, *, rows: str = "last", batch_size: int = 1024,
            prompt_batch_size: int = 8, **options):
        from .buffer import activation_batches
        from .training import fit_batches
        batches = activation_batches(model, prompts, labels, self, rows=rows, batch_size=batch_size,
                                     prompt_batch_size=prompt_batch_size)
        return fit_batches(self, batches, **options)

    def evaluate(self, model, prompts, labels, *, rows: str = "last", batch_size: int = 1024,
                 prompt_batch_size: int = 8):
        from .buffer import activation_batches
        from .training import evaluate_batches
        batches = activation_batches(model, prompts, labels, self, rows=rows, batch_size=batch_size,
                                     prompt_batch_size=prompt_batch_size)
        return evaluate_batches(self, batches)

    @torch.no_grad()
    def export(self, path: Union[str, Path], *, dtype: str = "float32") -> None:
        """Write a standalone probe for tfi.ProbeModel.load. Biases stay float32."""
        self._check_fitted()
        if dtype not in ("float32", "float16"):
            raise ValueError("dtype must be 'float32' or 'float16'")
        w = self.linear.weight
        tensors = {"linear.weight": w.half() if dtype == "float16" else w.float(),
                   "linear.bias": self.linear.bias.float()}
        for name, t in tensors.items():
            if not torch.isfinite(t).all():
                raise ValueError(f"{name} contains nonfinite values at the requested precision")
        meta = dict(version=1, kind=self.kind, input_hook=self.input_hook, d_in=self.d_in, d_out=self.d_out)
        save_safetensors(tensors, path, {"probe": json.dumps(meta)})


class LinearProbe(_Probe):
    """A linear classifier. Binary logistic classification uses two logits."""
    kind = "linear"

    def __init__(self, d_in: int, n_classes: int, *, input_hook: str):
        if type(n_classes) is not int or n_classes < 2:
            raise ValueError("n_classes must be an integer of at least 2")
        super().__init__(d_in, n_classes, input_hook)
        self.n_classes = n_classes


class CentroidProbe(LinearProbe):
    """Nearest class mean by squared Euclidean distance. Fit before use."""
    kind = "centroid"

    def __init__(self, d_in: int, n_classes: int, *, input_hook: str):
        super().__init__(d_in, n_classes, input_hook=input_hook)
        self.requires_grad_(False)
        self.register_buffer("_fitted", torch.tensor(False))


class RegressionProbe(_Probe):
    """An affine regressor with one or more outputs."""
    kind = "regression"

    def __init__(self, d_in: int, d_out: int = 1, *, input_hook: str):
        super().__init__(d_in, d_out, input_hook)
