# Algorithms

## Find operation and content commitment

[commit.py](commit.py) asks when changing the predictor's residual makes a
model prefer a donor's next token. For **operation**, change the operation
while keeping the inputs fixed. For **content**, change the inputs while
keeping the operation fixed. Each contrast gets its own block number.

### Run a panel

From the repository root, [install the Python bindings](../docs/api.md#build).
With an in-place build, also set `PYTHONPATH=python`.

```bash
python -m algo.commit model.safetensors panel.jsonl --task arith --split test --fp16
```

Each JSONL row needs `task`, `split`, `square` (or `family`), `corner`,
`text` and `answer`. The optional `step` counts answer tokens supplied before
prediction. Include demonstrations in `text` if the model needs them.

| Corner | Operation | Inputs |
|---|---|---|
| 0 | A | X |
| 1 | B | X |
| 2 | A | Y |
| 3 | B | Y |

Within a square, align the predictor position and final input token. Each
factor must change a disjoint set of token positions. Choose four distinct
reference tokens after the same answer prefix. The tool checks the alignment
and tests both directions of each swap.

### Read the result

For each directed pair, both clean predictions must rank their reference
token first. After each tested block, the donor's full `hook_resid_post`
replaces the recipient's state at the predictor. The recipient keeps its own
prompt history. A switch requires the donor logit to exceed the recipient logit.

- `first` is the earliest **zero-based** block with at least `--threshold`
  (default 80%) of eligible pairs switched. `switched` gives the count there.
  A null result with `eligible=0` means there was no usable evidence.
- `--full` measures every block and reports `counts` and `sustained`, the
  first block from which every later block also passes.
- `patched_rows` counts actual predictor transfers. Both modes reuse prefilled
  histories and batch one-token suffixes. `--batch-rows` limits transfers per pass.

For 80 eligible pairs, the default threshold requires 64 wins. **17 failures
rule a block out** even if all remaining pairs win. The fast search checks
blocks in order and finishes every possible crossing until it finds the first.
It makes no assumption about later reversals or which factor crosses first.
Different batch sizes can change rounding near tied logits.

### Other inputs

For directed examples, `paired` selects the first differing answer token
separately for each comparison. Supply the answer exactly as it would follow
the prompt, including leading whitespace.

```python
import tfi
from algo.commit import paired

model = tfi.Model.load("model.safetensors", fp16=True)
base = ("7654 + 1111 =", " 8765")
probe, pairs = paired(model, {
    "op": [(base, ("7654 - 1111 =", " 6543"))],
    "content": [(base, ("7372 + 1910 =", " 9282"))],
})
print(probe.find(pairs))
```

For pretokenized data, use `CommitProbe(model, prompts, targets).find(contrasts)`
with one predictor sequence and next-token ID per example and a list of
`(recipient, donor)` indices per contrast. For saved per-block switch counts,
`from_counts(counts, eligible)` returns both crossings without running a model.

If a study already has a prefix cache and clean predictions, reuse them with
`CommitProbe.from_cache(model, prefix, last, targets, winners, states)`.
Supply one final token per row in `last` and one matrix of predictor states
per post-block hook in `states`. Call `probe.find(contrasts)` for the first
crossings. Use `transfer_curve` to retain a custom logit readout at each block
for every pair, including controls. For subspace studies, `projected_transfer`
keeps the same projection arithmetic for the identity basis and narrower bases.

Use multiple independent examples for task-level estimates. The result
measures transfer of a next-token preference. It cannot locate the first
internal computation or establish that a complete answer will transfer.

Local experiment panels and results under `algo/exp/` stay outside the
published repository. See the [API guide](../docs/api.md) for hook and cache details.
