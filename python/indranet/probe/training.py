"""One-pass supervised fitting and frozen evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import _Probe

Batches = Iterable[Tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class ProbeMetrics:
    rows: int
    batches: int
    loss: Optional[float]
    accuracy: Optional[float]


def _like(x, ref):
    # MPS cannot represent even transient float64 tensors. Cast on the CPU side of transfers.
    if ref.device.type == "cpu":
        return x.cpu().to(ref.dtype)
    return x.to(ref.dtype).to(ref.device)


def _checked(probe, batches, ref):
    for x, y in batches:
        x, y = torch.as_tensor(x).detach(), torch.as_tensor(y).detach()
        if x.ndim != 2 or x.shape[1] != probe.d_in or not len(x):
            raise ValueError(f"expected nonempty [N, {probe.d_in}] activation batches")
        if x.is_complex() or y.is_complex():
            raise ValueError("expected real activations and labels")
        x = _like(x, ref)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite probe input")
        if probe.kind == "regression":
            if probe.d_out == 1 and y.shape == (len(x),):
                y = y[:, None]
            if y.shape != (len(x), probe.d_out):
                raise ValueError(f"expected [N, {probe.d_out}] regression targets")
            y = _like(y, ref)
            if not torch.isfinite(y).all():
                raise ValueError("nonfinite regression target")
        else:
            if y.shape != (len(x),) or y.is_floating_point():
                raise ValueError("expected integer class IDs of shape [N]")
            y = y.to(device=ref.device, dtype=torch.long)
            if ((y < 0) | (y >= probe.d_out)).any():
                raise ValueError("class ID outside the range of the probe")
        yield x, y


@torch.no_grad()
def _fit_centroids(probe, batches):
    # CPU double accumulation also works for probes on devices without float64.
    sums = torch.zeros((probe.d_out, probe.d_in), dtype=torch.float64, device="cpu")
    counts = torch.zeros(probe.d_out, dtype=torch.long, device="cpu")
    rows = steps = 0
    for x, y in _checked(probe, batches, sums):
        sums.index_add_(0, y, x)
        counts += torch.bincount(y, minlength=probe.d_out)
        rows += len(x)
        steps += 1
    if not counts.all():
        raise ValueError("centroid fitting needs at least one example of each class")
    means = sums / counts[:, None]
    # Negative squared distance plus the same ||x||² for every class.
    w = (2 * means).to(probe.linear.weight.dtype)
    b = -means.square().sum(1).to(probe.linear.bias.dtype)
    if not torch.isfinite(w).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite centroid scores")
    probe.linear.weight.copy_(w)
    probe.linear.bias.copy_(b)
    probe._fitted.fill_(True)
    return ProbeMetrics(rows, steps, None, None)


def _run(probe, batches, optimizer=None):
    regression = probe.kind == "regression"
    total = 0.
    correct = rows = steps = 0
    for x, y in _checked(probe, batches, probe.linear.weight):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        scores = probe(x)
        loss = F.mse_loss(scores, y) if regression else F.cross_entropy(scores, y)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise ValueError("nonfinite probe loss")
        if not regression:
            correct += int((scores.detach().argmax(1) == y).sum())
        total += value * len(x)
        rows += len(x)
        steps += 1
        if optimizer is not None:
            loss.backward()
            optimizer.step()
    if not rows:
        raise ValueError("no training or evaluation rows")
    return ProbeMetrics(rows, steps, total / rows, None if regression else correct / rows)


def fit_batches(probe: _Probe, batches: Batches, *, lr: float = 1e-3,
                optimizer: Optional[torch.optim.Optimizer] = None) -> ProbeMetrics:
    """One pass with pre-update metrics. Centroids use exact means and defer metrics to evaluation."""
    if probe.kind == "centroid":
        if optimizer is not None:
            raise ValueError("centroid fitting does not use an optimizer")
        return _fit_centroids(probe, batches)
    if optimizer is None:
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    return _run(probe, batches, optimizer)


@torch.no_grad()
def evaluate_batches(probe: _Probe, batches: Batches) -> ProbeMetrics:
    """Mean cross entropy and accuracy, or mean squared error across all regression outputs."""
    return _run(probe, batches)
