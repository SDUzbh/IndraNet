"""Shared streaming capture for frozen DecoderLM and TFI transformer models."""
from itertools import islice

import torch

from .model import DecoderLM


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


def capture_windows(model, prompts, names, rows, prompt_batch_size):
    if rows not in ("all", "last"):
        raise ValueError("rows must be 'all' or 'last'")
    if type(prompt_batch_size) is not int or prompt_batch_size < 1:
        raise ValueError("batch sizes must be positive integers")
    for name in names:
        if name.endswith("hook_pattern"):
            raise ValueError("attention patterns have variable width, use attn.hook_z instead")
        if name not in model.hook_names():
            raise ValueError(f"no hook named {name}")
    seqs = iter(prompts)
    while True:
        window = list(islice(seqs, prompt_batch_size))
        if not window:
            break
        window = [s.tolist() if hasattr(s, "tolist") else list(s) for s in window]
        if any(not s or not all(type(t) is int for t in s) for s in window):
            raise ValueError("each prompt must be a nonempty sequence of integer token IDs")
        values = _capture(model, window, names, rows)
        yield window, values


def row_batches(windows, batch_size):
    """Rebatch aligned tensors without collecting earlier windows."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch sizes must be positive integers")
    used = 0
    for values in windows:
        start = 0
        while start < len(values[0]):
            if not used:
                pending = [[] for _ in values]
            n = min(batch_size - used, len(values[0]) - start)
            for chunks, v in zip(pending, values):
                chunks.append(v[start:start + n])
            used += n
            start += n
            if used == batch_size:
                batch = [torch.cat(chunks) for chunks in pending]
                yield batch
                used = 0
    if used:
        batch = [torch.cat(chunks) for chunks in pending]
        yield batch
