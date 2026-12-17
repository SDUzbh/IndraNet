"""Stream aligned activation rows without holding an entire corpus in memory."""
from __future__ import annotations

from itertools import islice
from typing import Iterable, Iterator, Sequence, Tuple

import torch
from torch import Tensor

from ..model import DecoderLM
from .model import _SparseMap


@torch.no_grad()
def _capture(source, prompts, names, rows):
    if isinstance(source, DecoderLM):
        # Right padding cannot affect earlier tokens in a causal decoder.
        tokens = [torch.as_tensor(s, device=source.embed.weight.device, dtype=torch.long) for s in prompts]
        batch = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
        modes = {module: module.training for module in source.modules()}
        try:
            source.eval()
            _, cache = source.run_with_cache(batch, names=names)
        finally:
            for module, mode in modes.items():
                module.training = mode
        captures = [{h: a if h == "hook_pos_embed" else a[i] for h, a in cache.items()}
                    for i in range(len(prompts))]
    else:
        # Importing indranet never requires the optional native extension.
        _, captures = source.run_batch(prompts, names=names, rows=rows, logits="none")

    def flatten(name):
        result = []
        for seq, capture in zip(prompts, captures):
            a = torch.as_tensor(capture[name])
            if name.endswith((".hook_q", ".hook_k", ".hook_v")):
                a = a.transpose(0, 1)
            if isinstance(source, DecoderLM):
                a = a[:len(seq)]
                if rows == "last":
                    a = a[-1:]
            if a.shape[0] != (len(seq) if rows == "all" else 1):
                raise ValueError(f"{name} did not return one row per selected token")
            result.append(a.flatten(1))
        return torch.cat(result)
    return [flatten(h) for h in names]


def activation_batches(model, prompts: Iterable[Sequence[int]], sparse: _SparseMap, *,
                       batch_size: int = 1024, prompt_batch_size: int = 8,
                       rows: str = "all") -> Iterator[Tuple[Tensor, Tensor]]:
    """Yield (input, target) matrices in prompt order, including a final partial batch.

    Each prompt is an unpadded token sequence. Captures retain at most one window of
    prompts plus a training batch. An SAE reuses the input rows as targets.
    """
    if rows not in ("all", "last"):
        raise ValueError("rows must be 'all' or 'last'")
    if any(type(n) is not int or n < 1 for n in (batch_size, prompt_batch_size)):
        raise ValueError("batch sizes must be positive integers")
    names = list(dict.fromkeys((sparse.input_hook, sparse.output_hook)))
    for name in names:
        if name.endswith("hook_pattern"):
            raise ValueError("attention patterns have variable width, use attn.hook_z instead")
        if name not in model.hook_names():
            raise ValueError(f"no hook named {name}")
    seqs = iter(prompts)
    pending = [[] for _ in names]
    used = 0
    while True:
        window = list(islice(seqs, prompt_batch_size))
        if not window:
            break
        window = [s.tolist() if hasattr(s, "tolist") else list(s) for s in window]
        if any(not s or not all(type(t) is int for t in s) for s in window):
            raise ValueError("each prompt must be a nonempty sequence of integer token IDs")
        values = _capture(model, window, names, rows)
        if values[0].shape[1] != sparse.d_in or values[-1].shape[1] != sparse.d_out:
            raise ValueError(f"expected hook widths {sparse.d_in}, {sparse.d_out}, got "
                             f"{values[0].shape[1]}, {values[-1].shape[1]}")
        start = 0
        while start < len(values[0]):
            n = min(batch_size - used, len(values[0]) - start)
            for chunks, v in zip(pending, values):
                chunks.append(v[start:start + n])
            used += n
            start += n
            if used == batch_size:
                batch = [torch.cat(chunks) for chunks in pending]
                yield batch[0], batch[-1]
                pending = [[] for _ in names]
                used = 0
    if used:
        batch = [torch.cat(chunks) for chunks in pending]
        yield batch[0], batch[-1]
