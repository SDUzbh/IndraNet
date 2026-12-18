# Text generation

[Back to the README](../README.md)

```
build/indra generate llama.safetensors --text "The capital of France is" --max-new 30
build/indra generate llama.safetensors --text "Once upon a time" --temperature 0.8 --top-p 0.9 --seed 1
```

The CLI prints the prompt followed by its continuation. `generate` in C++ and
`tfi.generate` in Python return only the new token IDs. The CLI defaults to
64 new tokens, the APIs to 32. Greedy decoding (`temperature=0`) breaks ties
by lowest token ID. With a positive temperature the sampler applies top-k,
then top-p. Identical logits, options and seed give the same draws across
platforms. Rounding differences can change the logits.

The token that triggers `--stop` or a model EOS is included in the returned
IDs. The CLI omits special tokens when displaying decoded text. `--no-eos`
disables the model's EOS rule. In Python use `stop_tokens=[...]` and
`stop_at_eos=False`. A single-sequence `on_token` callback can return
`False` to stop after the token it just received.

## Trace and batches

`--trace` prints probabilities, alternatives, the first stage where the
logit lens predicted the chosen token and the largest contributions to its
logit. The CLI omits direct logit attribution (DLA) for post-norm models.
Use `trace_dla=False` for those models in Python.

Python returns `(new_ids, steps)` with `trace=True`. Each step's `position`
is the row that predicted `token`. `prob` and `logprob` refer to the model's
distribution before sampling filters. `trace_top_k` controls alternatives
independently of the sampler's `top_k`. The optional `lens` and `dla` records
describe the chosen token. For one sequence, `trace_attention=k` also gives
the top k key positions and weights for each head. Trace alternatives with
equal probabilities use lower token IDs first. Equal attention weights use
earlier key positions first.

`generate_batch` stacks the active sequences at every step. Sequence i uses
seed + i and stops independently. Rounding can differ from a separate call.
In Python a single `hooks` or `captures` dictionary runs separately on each
sequence. A list supplies one dictionary or `None` per sequence. At
`attn.hook_pattern`, use declarative masks in sequence coordinates.
The batched API supports traces per sequence. Use `generate` for attention
traces, `on_token`, prompt caching and speculation.

## KV cache

Ordinary decoding runs the prompt once and then feeds back one token
at a time. Each step reads earlier keys and values from the KV cache.
[Placement settings](settings.md) determine when GPU execution is worthwhile.
GPU-resident history is copied to the host on demand, for example on a CPU
step or a call to `keys()`. An FP16 model stores cached K/V in FP16 after
hooks, including for reads within a cached pass. See [precision and
clamping](models.md#file-formats) and [incremental and batched
examples](api.md#batches-and-prefixes).

## Prompt cache

`PromptCache` keeps positions that the model has processed. Pass the complete
prompt on each call. The engine reuses the longest matching prefix up to
the penultimate prompt token. The
last prompt token must run to produce the next logits. The last generated
token may have been returned before it was fed back, so the stored prefix can
be shorter than the conversation. Inspect `cache.tokens` and `cache.reused`.

This example uses the [tiny checkpoint](api.md#example-checkpoint).

```python
import tfi

model = tfi.TransformerModel.load("tiny.safetensors")
cache = tfi.PromptCache()
history = [5, 17, 3, 5, 17]
reply = tfi.generate(model, history, max_new_tokens=3, prompt_cache=cache)
history += reply + [8, 9]
reply = tfi.generate(model, history, max_new_tokens=3, prompt_cache=cache)
print(cache.reused)
```

In C++ set `GenerateOptions::prompt_cache`. Use one call at a time per cache.
Changing models starts it over. Reuse can change rounding. A prompt cache
rejects editing hooks, and capture-only hooks see only newly computed rows.
For multiple independent continuations of a common prefix, use
[`prefill` and `run_batch`](api.md#batches-and-prefixes).

## Speculative decoding

`--speculate K` turns on speculative decoding. Each step proposes up to K tokens, and the model
checks them all in one pass. The benefit depends on the cost of that pass and the acceptance rate.
It keeps the tokens it agrees with, plus one of its own. The proposals come from `--draft FILE`, a
smaller model with the same tokenizer (Llama 3.2 1B for Llama 3.1 8B, Qwen2.5 0.5B for the larger
Qwen2.5 models). Without a draft they come from earlier in the text: the tokens that followed the last
occurrence of the last `--ngram` tokens (3 by default, falling back to shorter matches), continuing the repeat past the end of the text
when that occurrence is close (after `x y x y` it proposes `x y x y ...`). This avoids a separate
draft model and can help when text repeats. Steps propose fewer tokens after a
rejection. If proposals keep failing it stops proposing, and stops running the draft, for a few
tokens, then longer each time, so text it can't predict costs little. A draft with a smaller vocabulary
stops proposing once the text holds a token it has no id for, and the model continues alone.

The checking pass computes several rows at once, so rounding can change
greedy output. For sampling, the acceptance rule preserves the target
distribution. A fixed seed can give different tokens with speculation.

```
build/indra generate llama.safetensors --text "$(cat prompt.txt)" --speculate 8
build/indra generate llama8b.safetensors --text "Once upon a time" --speculate 4 --draft llama1b.safetensors
```

In Python pass `speculate=8` and optionally `draft=small_model`. Pass an
empty dictionary as `stats` to collect `steps`, `drafted`, `accepted` and
`reruns`. In C++ set `options.speculative.draft_tokens` and optionally
`options.speculative.draft` and `options.speculative.stats`.

### Hooks and speculation

Hooks don't need to know about speculation. With or without `speculate`, they see the same calls in
the same order:

```
the prompt's hooks → token 1 → token 1's hooks → token 2 → token 2's hooks → ...
```

The prompt arrives in one call. After that, each call holds one token's row, and a hook never runs on
a proposal that gets rejected. So a hook can use `a[-1]`, keep a count or a log, draw random numbers, or
use a value saved from an earlier token, exactly as it would without `speculate`.

The runtime predicts edits from prior calls. It can recognize a row left
alone, a fixed overwrite, scaling, an offset or a repeating pattern. Once
the model accepts a proposal, the real hook runs on its recorded activation.
If the output matches, the runtime keeps the row. Unpredictable edits early
in the model can limit how many tokens the runtime proposes.

| When a prediction is wrong | What the runtime recomputes |
|---|---|
| A block input is available | Replay from the earliest affected block, then repair later accepted rows in order. An edit to `hook_resid_post` can supply the next block's input. |
| Only `hook_final` differs | Recompute that row's logits. Later rows do not depend on the final readout. |
| Tracing is on, hooks have moved to other points, or a required input is unavailable | Replay the whole token and discard the remaining proposals. Traces need a consistent set of activations from one pass. |

A prediction that leaves a row alone or overwrites values must match the hook's output exactly, so an
edit of any size counts. A predicted scale or offset is compared up to rounding (a relative difference of
about 1e-6), since redoing one, such as adding a vector, can differ in the last bits.

As in ordinary decoding, where each pass runs a copy of the hooks, each token's hooks run on a copy made
just before they run: state a C++ hook keeps in itself (a `mutable` lambda's) lasts one token, and the
`Hooks` object is never changed. Filters are asked then too, so a filter that turns on or off between
tokens takes effect at the same token as without `speculate`.

## Stepwise decoding in C++

`DecodeRuntime::next()` returns one token at a time. A token's hooks run
when the caller requests the next token. The final token never reaches the
hooks. Keep the model, draft, hooks and trace storage alive for the runtime's
lifetime. Handle each token in the loop. `on_token` is for `generate`.
This example uses the [tiny checkpoint](api.md#example-checkpoint).

```cpp
#include <iostream>
#include "tfi/runtime.h"

int main() {
    tfi::TransformerModel model = tfi::TransformerModel::load("tiny.safetensors");
    tfi::GenerateOptions options;
    options.max_new_tokens = 5;
    options.speculative.draft_tokens = 2;
    tfi::DecodeRuntime runtime(model, {5, 17, 3, 5, 17}, options);
    while (auto token = runtime.next()) {
        std::cout << *token << '\n';
    }
}
```
