"""Align the labels of each unpadded prompt before batching its selected rows."""
from __future__ import annotations

from typing import Iterable, Iterator, Sequence, Tuple

import torch
from torch import Tensor

from .._activations import capture_windows, row_batches
from .model import _Probe


def activation_batches(model, prompts: Iterable[Sequence[int]], labels: Iterable, probe: _Probe, *,
                       rows: str = "last", batch_size: int = 1024,
                       prompt_batch_size: int = 8) -> Iterator[Tuple[Tensor, Tensor]]:
    """One label per prompt for last, one per token within each prompt for all.

    Use integer class IDs or real-valued regression targets of width d_out.
    The trailing dimension is optional for scalar regression.
    """
    targets = iter(labels)
    missing = object()

    def windows():
        for window, (x,) in capture_windows(model, prompts, [probe.input_hook], rows, prompt_batch_size):
            if x.shape[1] != probe.d_in:
                raise ValueError(f"expected hook width {probe.d_in}, got {x.shape[1]}")
            ys = []
            for tokens in window:
                value = next(targets, missing)
                if value is missing:
                    raise ValueError("fewer labels than prompts")
                y = torch.as_tensor(value).detach()
                prefix = (len(tokens),) if rows == "all" else ()
                if probe.kind == "regression":
                    if probe.d_out == 1 and y.shape == prefix:
                        y = y.unsqueeze(-1)
                    expected = prefix + (probe.d_out,)
                else:
                    expected = prefix
                if y.shape != expected:
                    raise ValueError(f"expected labels of shape {expected} for each prompt, got {tuple(y.shape)}")
                ys.append(y if rows == "all" else y.unsqueeze(0))
            yield x, torch.cat(ys)
        if next(targets, missing) is not missing:
            raise ValueError("more labels than prompts")

    for x, y in row_batches(windows(), batch_size):
        yield x, y
