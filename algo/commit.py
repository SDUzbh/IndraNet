"""Find operation and content commitment by transferring the predictor's residual."""

import argparse
import json
import math
from fractions import Fraction
from operator import index
from pathlib import Path

import numpy as np


def _required(n, threshold):
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    return math.ceil(n * Fraction(str(threshold)))


def from_counts(counts, eligible, threshold=0.8):
    """Summarize a saved curve of strict donor wins, indexed by zero-based block."""
    counts = list(map(index, counts))
    eligible = index(eligible)
    if eligible < 0 or any(not 0 <= c <= eligible for c in counts):
        raise ValueError("switch counts must be between zero and the eligible total")
    required = _required(eligible, threshold)
    first = sustained = None
    for b, count in enumerate(counts):
        if not eligible or count < required:
            sustained = None
        else:
            if first is None:
                first = b
            if sustained is None:
                sustained = b
    return dict(eligible=eligible, required=required, first=first, sustained=sustained,
                switched=None if first is None else int(counts[first]))


def transfer(model, prefix, suffixes, edits, *, prefix_of=None):
    """Return last-row logits for (post-block hook, donor residual) edits in suffix order."""
    from tfi import Intervention

    hooks = [{name: Intervention("set", state.ravel(), rows=[-1])} for name, state in edits]
    if len(hooks) != len(suffixes):
        raise ValueError("expected one donor state per suffix")
    logits, _ = model.run_batch(suffixes, prefix=prefix, prefix_of=prefix_of, hooks=hooks, logits="last")
    return logits


def projected_transfer(model, prefix, last, name, states, rows, basis, *, complement=False):
    """Swap donor components for selected predictors and return their logits in rows order.

    An identity basis keeps the projection arithmetic of a full-space control.
    Direct assignment can round differently on FP16 checkpoints.
    """
    from tfi import Intervention

    rows = list(map(index, rows))
    if not rows or any(len(x) != 1 for x in last) or any(not 0 <= i < len(last) for i in rows):
        raise ValueError("expected selected rows in a batch of single predictor tokens")
    targets = np.ascontiguousarray(states[rows], dtype=np.float32)
    edit = Intervention.project(basis, targets=targets, complement=complement, rows=rows)
    logits, _ = model.run_batch(last, prefix=prefix, hooks={name: edit}, logits="last", max_rows=len(last) + 1)
    return np.stack([logits[i][0] for i in rows])


def transfer_curve(model, prefix, suffixes, states, donors, readout, *, blocks=None, prefix_of=None):
    """Keep a study's readout for every pair, including controls and ineligible rows.

    states maps each post-block hook to a matrix of donor rows. donors maps suffixes
    to rows in those matrices. Pass blocks for a partial replay of an edited donor.
    """
    if blocks is None:
        blocks = range(model.n_layers)
    donors = tuple(donors)
    curve = []
    for b in blocks:
        name = f"blocks.{b}.hook_resid_post"
        edits = ((name, states[name][i]) for i in donors)
        curve.append(readout(transfer(model, prefix, suffixes, edits, prefix_of=prefix_of)))
    return np.stack(curve)


def _search(depth, pairs, measure, threshold, batch_rows, full):
    """measure takes (block, recipient, donor) triples and returns strict wins in order."""
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    result = {}
    active = {}
    for axis, group in pairs.items():
        n = len(group)
        need = _required(n, threshold)
        result[axis] = dict(eligible=n, required=need, first=None, switched=None, patched_rows=0)
        if full:
            result[axis].update(counts=[], sustained=None)
        if n:
            # The first n - need + 1 failures rule out a crossing even if every
            # other pair wins. Spread these probes across the panel.
            size = n if full else n - need + 1
            sample = [i * n // size for i in range(size)]
            rest = sorted(set(range(n)).difference(sample))
            active[axis] = ([group[i] for i in sample], [group[i] for i in rest])

    def evaluate(jobs):
        requests = []
        for axis, block, group in jobs:
            result[axis]["patched_rows"] += len(group)
            requests.extend((block, dst, src) for dst, src in group)
        wins = []
        for start in range(0, len(requests), batch_rows):
            wins.extend(measure(requests[start:start + batch_rows]))
        if len(wins) != len(requests):
            raise ValueError("missing transfer scores")
        offset, totals = 0, []
        for _, _, group in jobs:
            totals.append(int(sum(wins[offset:offset + len(group)])))
            offset += len(group)
        return totals

    start = 0
    while active and start < depth:
        # Pack adjacent blocks and both factors into the same suffix pass.
        width = max(1, batch_rows // sum(len(sample) for sample, _ in active.values()))
        stop = min(depth, start + width)
        jobs = [(axis, b, sample) for b in range(start, stop)
                for axis, (sample, _) in active.items()]
        for (axis, b, _), wins in zip(jobs, evaluate(jobs)):
            if axis not in active:
                continue
            row = result[axis]
            _, rest = active[axis]
            if full:
                row["counts"].append(wins)
                continue
            if wins + len(rest) < row["required"]:
                continue
            if rest:
                wins += evaluate([(axis, b, rest)])[0]
            if wins >= row["required"]:
                row.update(first=b, switched=wins)
                del active[axis]
        start = stop
    if full:
        for row in result.values():
            row.update(from_counts(row["counts"], row["eligible"], threshold))
    return result


class CommitProbe:
    """Cache each predictor once. Prompts include any supplied answer prefix, never its target."""

    def __init__(self, model, prompts, targets):
        if len(prompts) == 0 or len(prompts) != len(targets) or any(len(p) < 2 for p in prompts):
            raise ValueError("each prompt needs a prefix, a predictor and one reference token")
        if any(not 0 <= t < model.vocab_size for t in targets):
            raise ValueError("target outside vocabulary")
        self.model = model
        self.targets = list(map(index, targets))
        self.names = [f"blocks.{b}.hook_resid_post" for b in range(model.n_layers)]
        self.prefix = model.prefill([list(p[:-1]) for p in prompts])
        self.last = [[p[-1]] for p in prompts]
        logits, self.states = model.run_batch(self.last, prefix=self.prefix, names=self.names, rows="last",
                                               logits="last")
        if any(not np.isfinite(z).all() for z in logits):
            raise ValueError("nonfinite baseline logits")
        self.correct = [int(z.argmax()) == t for z, t in zip(logits, self.targets)]

    @classmethod
    def from_cache(cls, model, prefix, last, targets, winners, states):
        """Borrow an existing prefill and per-block predictor matrices without another model pass."""
        n = len(last)
        if not n or len(prefix.lengths) != n or len(targets) != n or len(winners) != n:
            raise ValueError("expected one prefix, predictor, target and clean winner per example")
        if any(len(row) != 1 for row in last) or any(not 0 <= t < model.vocab_size for t in targets):
            raise ValueError("expected one predictor token and a valid target per example")
        obj = cls.__new__(cls)
        obj.model, obj.prefix, obj.last = model, prefix, last
        obj.targets = list(map(index, targets))
        obj.correct = [a == b for a, b in zip(winners, targets)]
        obj.names = [f"blocks.{b}.hook_resid_post" for b in range(model.n_layers)]
        if any(states[name].shape != (n, model.d_model) for name in obj.names):
            raise ValueError("expected a predictor matrix per block")
        obj.states = [{name: states[name][i] for name in obj.names} for i in range(n)]
        return obj

    def _measure(self, requests):
        indices, edits = [], []
        for b, dst, src in requests:
            name = self.names[b]
            indices.append(dst)
            edits.append((name, self.states[src][name]))
        logits = transfer(self.model, self.prefix, [self.last[i] for i in indices], edits, prefix_of=indices)
        wins = []
        for z, (_, dst, src) in zip(logits, requests):
            donor, own = z[0, self.targets[src]], z[0, self.targets[dst]]
            if not (math.isfinite(donor) and math.isfinite(own)):
                raise ValueError("nonfinite transfer logits")
            wins.append(bool(donor > own))
        return wins

    def find(self, contrasts, *, threshold=0.8, batch_rows=128, full=False):
        """Each contrast lists directed (recipient, donor) indices. Require both clean winners."""
        pairs = {}
        for axis, directions in contrasts.items():
            valid = []
            for dst, src in directions:
                if not (0 <= dst < len(self.last) and 0 <= src < len(self.last)):
                    raise ValueError("pair index outside panel")
                if self.targets[dst] == self.targets[src]:
                    raise ValueError("use the first differing reference tokens for each pair")
                if self.correct[dst] and self.correct[src]:
                    valid.append((dst, src))
            pairs[axis] = valid
        return _search(len(self.names), pairs, self._measure, threshold, batch_rows, full)


def _encode(model, text, answer):
    prompt = model.tokenize(text)
    tokens = model.tokenize(answer, False)
    if model.tokenize(text + answer) != prompt + tokens:
        raise ValueError("tokenization changes at the answer boundary")
    return prompt, tokens


def align_pair(model, dst, src):
    """Align two (text, answer) examples at their first differing token, if any."""
    x, a = _encode(model, *dst)
    y, b = _encode(model, *src)
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return (x + a[:i], u), (y + b[:i], v)
    return None


def paired(model, comparisons):
    """Build EXP1-style directed contrasts from pairs of (text, answer) examples."""
    return aligned_pairs(model, {axis: [align_pair(model, dst, src) for dst, src in pairs]
                                 for axis, pairs in comparisons.items()})


def aligned_pairs(model, comparisons):
    """Deduplicate predictors from directed pairs of (token IDs, target ID) examples."""
    sites, contrasts = {}, {}
    for axis, pairs in comparisons.items():
        contrasts[axis] = []
        for aligned in pairs:
            if aligned is None:
                raise ValueError("answers need a differing token before either ends")
            # The same recipient can have a different predictor for each contrast.
            (x, u), (y, v) = aligned
            left = sites.setdefault((tuple(x), u), len(sites))
            right = sites.setdefault((tuple(y), v), len(sites))
            contrasts[axis].append((left, right))
    if not sites:
        raise ValueError("no comparisons")
    prompts, targets = zip(*sites)
    return CommitProbe(model, prompts, targets), contrasts


def squares(model, rows):
    """Compile one EXP5-style panel. Corner bit 0 changes operation, bit 1 changes input."""
    groups = {}
    panel = None
    for row in rows:
        current = row.get("task"), row.get("split")
        if panel is not None and panel != current:
            raise ValueError("select one task and split before grouping squares")
        panel = current
        key = row.get("square", row.get("family"))
        corner = row["corner"]
        group = groups.setdefault(key, {})
        if key is None or corner not in range(4) or corner in group:
            raise ValueError("expected unique corners 0..3 per square")
        group[corner] = row
    prompts, targets = [], []
    for key, group in groups.items():
        if len(group) != 4:
            raise ValueError(f"{key}: incomplete square")
        common = None
        for i in range(4):
            row = group[i]
            prompt, answer = _encode(model, row["text"], row["answer"])
            step = row.get("step", 0)
            if not 0 <= step < len(answer) or not prompt:
                raise ValueError(f"{key}: invalid answer step")
            if common is not None and answer[:step] != common:
                raise ValueError(f"{key}: different answer prefixes")
            common = answer[:step]
            prompts.append(prompt + common)
            targets.append(answer[step])
        x = prompts[-4:]
        if len({len(p) for p in x}) != 1 or len({p[-1] for p in x}) != 1 or len(set(targets[-4:])) != 4:
            raise ValueError(f"{key}: need aligned predictors and four distinct targets")
        a, b, c, d = np.asarray(x)
        op, content = a != b, a != c
        if not op.any() or not content.any() or (op & content).any() or not np.array_equal(d, np.where(op, b, c)):
            raise ValueError(f"{key}: operation and content must change disjoint prompt positions")
    contrasts = {axis: [(i, i ^ bit) for i in range(len(prompts))] for axis, bit in (("op", 1), ("content", 2))}
    return CommitProbe(model, prompts, targets), contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path, help="JSONL with four corners per square")
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--batch-rows", type=int, default=128)
    parser.add_argument("--full", action="store_true", help="also report full curves and sustained crossings")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or args.batch_rows < 1:
        parser.error("threshold must be in (0, 1] and batch-rows must be positive")
    rows = [json.loads(line) for line in args.panel.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["task"] == args.task and r["split"] == args.split]
    if not rows:
        parser.error("no rows for this task and split")
    import tfi

    tfi.set_device(args.device)
    probe, contrasts = squares(tfi.TransformerModel.load(str(args.model), fp16=args.fp16), rows)
    result = probe.find(contrasts, threshold=args.threshold, batch_rows=args.batch_rows, full=args.full)
    print(json.dumps(dict(model=args.model.name, task=args.task, split=args.split, prompts=len(rows),
                          threshold=args.threshold, **result), indent=2))


if __name__ == "__main__":
    main()
