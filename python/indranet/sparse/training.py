"""Optimization and reconstruction metrics shared by SAE and transcoder training."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import _SparseMap, _topk

Batches = Iterable[Tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class SparseMetrics:
    rows: int
    batches: int
    mse: float
    explained_variance: Optional[float]
    mean_active: float
    unused_features: int


def _run(sparse, batches, optimizer=None, calibrate=False, aux_weight=0.0, dead_after=100):
    training = optimizer is not None
    weight = sparse.encoder.weight
    fired = torch.zeros(sparse.width, dtype=torch.bool, device=weight.device)
    last = torch.zeros(sparse.width, dtype=torch.int32, device=weight.device)
    error = variance = activity = 0.
    count = steps = 0
    mean = None
    for x, y in batches:
        x = x.detach().to(weight)
        y = y.detach().to(weight)
        if x.ndim != 2 or x.shape[1] != sparse.d_in or len(x) == 0 or y.shape != (len(x), sparse.d_out):
            raise ValueError(f"expected nonempty paired [N, {sparse.d_in}], [N, {sparse.d_out}] batches")
        if calibrate and not steps:
            sparse.calibrate(x, y)
        if training:
            optimizer.zero_grad(set_to_none=True)
        scores = sparse._scores(x)
        features = _topk(scores, sparse.k)
        residual = y - sparse.decode(features)
        loss = (residual / sparse.output_scale).square().mean()
        active = features.detach() > 0
        if training:
            if aux_weight and steps >= dead_after:
                # Give inactive features a separate chance to explain the current error.
                dead = steps - last >= dead_after
                aux = _topk(scores.masked_fill(~dead, -torch.inf), sparse.k)
                extra = F.linear(aux, sparse.decoder.weight)
                loss = loss + aux_weight * F.mse_loss(extra, residual.detach() / sparse.output_scale)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite sparse training loss")
            loss.backward()
            optimizer.step()
            sparse.normalize_decoder()
        steps += 1
        seen = active.any(0)
        fired |= seen
        last.masked_fill_(seen, steps)
        # Combine within-batch and between-batch sums of squares in original units.
        error = error + residual.detach().float().square().sum()
        activity = activity + active.sum(dtype=torch.float32)
        target = y.float()
        center = target.mean(0)
        variance = variance + (target - center).square().sum()
        if mean is None:
            mean = center
        else:
            delta = center - mean
            variance = variance + delta.square().sum() * (count * len(y) / (count + len(y)))
            mean = mean + delta * (len(y) / (count + len(y)))
        count += len(y)
    if not count:
        raise ValueError("no training or evaluation rows")
    sse, sst = float(error), float(variance)
    if not math.isfinite(sse) or not math.isfinite(sst):
        raise ValueError("nonfinite sparse model metrics")
    return SparseMetrics(count, steps, sse / (count * sparse.d_out), 1 - sse / sst if sst else None,
                         float(activity) / count, int((~fired).sum()))


def fit_batches(sparse: _SparseMap, batches: Batches, *, lr: float = 3e-4,
                optimizer: Optional[torch.optim.Optimizer] = None, calibrate: bool = False,
                aux_weight: float = 0., dead_after: int = 100) -> SparseMetrics:
    """One streaming pass. Training metrics use each batch's pre-update predictions.

    Supply an optimizer to preserve its state over repeated calls. Calibrate only
    on the first call. Inactivity counters are local to this pass.
    """
    if not math.isfinite(aux_weight) or aux_weight < 0 or type(dead_after) is not int or dead_after < 1:
        raise ValueError("aux_weight must be finite and nonnegative and dead_after a positive integer")
    if optimizer is None:
        optimizer = torch.optim.Adam(sparse.parameters(), lr=lr)
    return _run(sparse, batches, optimizer, calibrate, aux_weight, dead_after)


@torch.no_grad()
def evaluate_batches(sparse: _SparseMap, batches: Batches) -> SparseMetrics:
    """Evaluate frozen weights. Explained variance is undefined for a constant target."""
    return _run(sparse, batches)
