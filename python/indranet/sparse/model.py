"""Top-k dictionaries for a single activation or a transform between two hooks."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _topk(scores: Tensor, k: int) -> Tensor:
    # topk's tied indices vary by device. Rank only the values tied at the cutoff.
    if k == scores.shape[-1]:
        return scores.relu()
    cutoff = scores.topk(k, dim=-1).values[..., -1:]
    above = scores > cutoff
    ties = scores == cutoff
    left = k - above.sum(dim=-1, keepdim=True, dtype=torch.int32)
    keep = above | (ties & (ties.cumsum(dim=-1, dtype=torch.int32) <= left))
    return scores.relu().masked_fill(~keep, 0)


class _SparseMap(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int, k: int, input_hook: str, output_hook: str):
        super().__init__()
        for name, value in (("d_in", d_in), ("d_out", d_out), ("width", width), ("k", k)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if k > width:
            raise ValueError("k must be at most width")
        if not all(isinstance(h, str) and h.strip() for h in (input_hook, output_hook)):
            raise ValueError("a nonempty hook name is required")
        self.d_in, self.d_out, self.width, self.k = d_in, d_out, width, k
        self.input_hook, self.output_hook = input_hook, output_hook
        self.encoder = nn.Linear(d_in, width)
        self.decoder = nn.Linear(width, d_out)
        nn.init.zeros_(self.encoder.bias)
        nn.init.zeros_(self.decoder.bias)
        self.normalize_decoder()
        for name, size in (("input", d_in), ("output", d_out)):
            self.register_buffer(name + "_center", torch.zeros(size))
            self.register_buffer(name + "_scale", torch.ones(()))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Keep the decoder's feature directions at unit length in training coordinates."""
        w = self.decoder.weight
        w.copy_(F.normalize(w, dim=0))

    @torch.no_grad()
    def calibrate(self, x: Tensor, target: Tensor) -> None:
        """Set fixed centers and global RMS scales from representative rows before training."""
        if (x.ndim != 2 or x.shape[1] != self.d_in or len(x) < 2
                or target.shape != (len(x), self.d_out)):
            raise ValueError("calibration requires at least two paired rows of the expected widths")

        def stats(rows, name):
            rows = rows.to(self.encoder.weight)
            center = rows.mean(0)
            scale = (rows - center).square().mean().sqrt()
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"calibration requires finite, nonconstant {name} rows")
            return center, scale

        # Validate both sides before changing any of the model's buffers.
        x_center, x_scale = stats(x, "input")
        y_center, y_scale = stats(target, "output")
        self.input_center.copy_(x_center)
        self.input_scale.copy_(x_scale)
        self.output_center.copy_(y_center)
        self.output_scale.copy_(y_scale)

    def _scores(self, x: Tensor) -> Tensor:
        return self.encoder((x - self.input_center) / self.input_scale)

    def encode(self, x: Tensor) -> Tensor:
        """Return dense coordinates with at most k positive features per row."""
        return _topk(self._scores(x), self.k)

    def decode(self, features: Tensor) -> Tensor:
        """Decode even edited coordinates back into the target hook's units."""
        return self.decoder(features) * self.output_scale + self.output_center

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def feature_delta(self, index: int, amount: Union[float, Tensor]) -> Tensor:
        """Output change for a single scalar feature change, without the decoder bias."""
        if type(index) is not int or not 0 <= index < self.width:
            raise IndexError("feature index out of range")
        amount = torch.as_tensor(amount, device=self.decoder.weight.device, dtype=self.decoder.weight.dtype)
        if amount.ndim != 0 or not torch.isfinite(amount):
            raise ValueError("feature amount must be a finite scalar")
        return self.decoder.weight[:, index] * self.output_scale * amount

    def fit(self, model, prompts, *, batch_size: int = 1024, prompt_batch_size: int = 8,
            rows: str = "all", **options):
        """Train for one pass over token sequences with a frozen DecoderLM or tfi.TransformerModel."""
        from .buffer import activation_batches
        from .training import fit_batches
        batches = activation_batches(model, prompts, self, batch_size=batch_size,
                                     prompt_batch_size=prompt_batch_size, rows=rows)
        return fit_batches(self, batches, **options)

    def evaluate(self, model, prompts, *, batch_size: int = 1024, prompt_batch_size: int = 8,
                 rows: str = "all"):
        """Measure reconstruction and feature usage on a separate set of prompts."""
        from .buffer import activation_batches
        from .training import evaluate_batches
        batches = activation_batches(model, prompts, self, batch_size=batch_size,
                                     prompt_batch_size=prompt_batch_size, rows=rows)
        return evaluate_batches(self, batches)

    def export(self, path: Union[str, Path], *, dtype: str = "float32") -> None:
        """Write a standalone dictionary for tfi.SparseModel.load."""
        from .export import export_sparse
        export_sparse(self, path, dtype=dtype)


class SAE(_SparseMap):
    """Reconstruct a single hook. d_in is its flattened per-token width."""
    kind = "sae"

    def __init__(self, d_in: int, width: int, k: int, *, hook: str):
        super().__init__(d_in, d_in, width, k, hook, hook)
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.T)


class Transcoder(_SparseMap):
    """Predict a block's MLP output from the activation presented to that MLP."""
    kind = "transcoder"

    def __init__(self, d_model: int, width: int, k: int, *, layer: int):
        if type(layer) is not int or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        prefix = f"blocks.{layer}."
        super().__init__(d_model, d_model, width, k, prefix + "hook_mlp_in", prefix + "hook_mlp_out")
