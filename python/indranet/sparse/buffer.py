"""Stream aligned activation rows without holding an entire corpus in memory."""
from __future__ import annotations

from typing import Iterable, Iterator, Sequence, Tuple

from torch import Tensor

from .._activations import capture_windows, row_batches
from .model import _SparseMap


def activation_batches(model, prompts: Iterable[Sequence[int]], sparse: _SparseMap, *,
                       batch_size: int = 1024, prompt_batch_size: int = 8,
                       rows: str = "all") -> Iterator[Tuple[Tensor, Tensor]]:
    """Yield (input, target) matrices in prompt order, including a final partial batch.

    Each prompt is an unpadded token sequence. Captures retain at most one window of
    prompts plus a training batch. An SAE reuses the input rows as targets.
    """
    names = list(dict.fromkeys((sparse.input_hook, sparse.output_hook)))

    def windows():
        for _, values in capture_windows(model, prompts, names, rows, prompt_batch_size):
            if values[0].shape[1] != sparse.d_in or values[-1].shape[1] != sparse.d_out:
                raise ValueError(f"expected hook widths {sparse.d_in}, {sparse.d_out}, got "
                                 f"{values[0].shape[1]}, {values[-1].shape[1]}")
            yield values

    for batch in row_batches(windows(), batch_size):
        yield batch[0], batch[-1]
