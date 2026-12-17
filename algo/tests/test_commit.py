"""Checks for both stored switch curves and live predictor transfers."""

from itertools import product

import numpy as np
import pytest

from algo.commit import CommitProbe, _search, from_counts, paired, projected_transfer, squares, transfer_curve
from algo.contrasts import factor_pairs, from_wins


def test_matching_uses_named_levels_and_original_indices():
    rows = [dict(split=s, family=f, language=l, rule=r, code=c)
            for s, f, l, r, c in product(("pilot", "test"), range(2), ("en", "fr", "zh"), range(2), range(2))]
    np.random.default_rng(7).shuffle(rows)
    keep = [i % 5 != 0 for i in range(len(rows))]
    factors = ("language", "rule", "code")
    pairs = factor_pairs(rows, factors, group_by=("split", "family"), eligible=keep)
    for axis in factors:
        expected = [(i, j) for i, x in enumerate(rows) for j, y in enumerate(rows)
                    if keep[i] and keep[j] and [k for k in x if x[k] != y[k]] == [axis]]
        assert pairs[axis] == expected


def test_factor_panel_validation():
    rows = [dict(family=0, a=i, b=j) for i, j in product(range(2), repeat=2)]
    for bad in [rows[:-1], rows[:2]]:
        with pytest.raises(ValueError, match="incomplete"):
            factor_pairs(bad, ("a", "b"))
    with pytest.raises(ValueError, match="duplicate"):
        factor_pairs(rows + rows[:1], ("a", "b"))
    with pytest.raises(ValueError, match="distinct"):
        factor_pairs(rows, ("family", "b"))
    with pytest.raises(ValueError, match="eligibility"):
        factor_pairs(rows, ("a", "b"), eligible=[True])
    assert factor_pairs(rows, ("a", "b"), eligible=[False] * 4) == {"a": [], "b": []}
    assert factor_pairs(rows[:2], "b") == {"b": [(0, 1), (1, 0)]}


def test_custom_outcomes_keep_the_same_trials_across_blocks():
    # The recipient's code can assign the donor's result a different token.
    top = np.array([[8, 5, 9], [7, 6, 9], [8, 6, 9], [7, 6, 9]])
    keep = [True, True, False]
    recoded = from_wins(top == [7, 6, 1], eligible=keep)
    assert recoded == dict(counts=[0, 2, 1, 2], eligible=2, required=2, first=1, switched=2, sustained=3)
    assert from_wins(top == [8, 5, 1], eligible=keep)["first"] == 0
    assert from_wins(top == 6, eligible=keep, threshold=0.5)["sustained"] == 1
    empty = from_wins(top == 6, eligible=[False] * 3)
    assert empty["eligible"] == 0 and empty["first"] is None and empty["sustained"] is None
    for bad in (top, np.array([True]), np.empty((0, 3), bool)):
        with pytest.raises(ValueError, match="boolean"):
            from_wins(bad)
    with pytest.raises(ValueError, match="eligibility"):
        from_wins(top == 6, eligible=top == 8)


def test_first_need_not_be_sustained():
    curve = [0, 0, 3, 4, 3, 5, 4]
    assert from_counts(curve, 5) == dict(eligible=5, required=4, first=3, sustained=5, switched=4)
    assert from_counts([4, 3], 5)["sustained"] is None
    assert from_counts([0], 0)["first"] is None
    assert from_counts([14], 100, threshold=0.14)["first"] == 0
    with pytest.raises(ValueError):
        from_counts([5], 4)
    with pytest.raises(ValueError):
        from_counts([0], 5, threshold=0)


@pytest.mark.parametrize("batch_rows", [1, 7, 128])
def test_pruning_matches_exhaustive_without_assuming_order(batch_rows):
    rng = np.random.default_rng(11)
    for threshold in (0.25, 0.8, 1):
        for n in (1, 5, 47, 80):
            depth = 17
            scores = rng.random((depth, n, 2))
            scores[3, :, 1] = 1
            scores[4, :, 1] = 0
            scores[:10, :, 0] = 0
            scores[10, :, 0] = 1
            wins = scores >= threshold
            pairs = {name: [(i, j) for i in range(n)] for j, name in enumerate(("op", "content"))}
            pairs["empty"] = []
            seen = set()

            def measure(jobs):
                assert 0 < len(jobs) <= batch_rows
                assert not seen.intersection(jobs)
                seen.update(jobs)
                return [bool(wins[job]) for job in jobs]

            for full in (True, False):
                seen.clear()
                rows = _search(depth, pairs, measure, threshold, batch_rows, full)
                assert rows["empty"]["first"] is None
                assert rows["empty"]["patched_rows"] == 0
                for j, name in enumerate(("op", "content")):
                    counts = wins[:, :, j].sum(axis=1)
                    hits = np.flatnonzero(counts / n >= threshold)
                    assert rows[name]["first"] == hits[0]
                    assert rows[name]["switched"] == counts[hits[0]]
                    if full:
                        assert rows[name]["counts"] == counts.tolist()
                    elif n == 80 and threshold == 0.8:
                        assert rows[name]["patched_rows"] < depth * n


class Tokens:
    """Use character IDs to make the supplied answer prefix explicit."""
    vocab_size = 128
    n_layers = 2

    def tokenize(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + list(map(ord, text))

    def prefill(self, prompts):
        return prompts

    def run_batch(self, last, **kwargs):
        return [np.zeros((1, self.vocab_size)) for _ in last], []


def test_pairs_keep_separate_prediction_positions():
    base = ("question", " 49")
    probe, pairs = paired(Tokens(), {"op": [(base, ("other", " 48"))],
                                     "content": [(base, ("third", " 24"))]})
    a, b = pairs["op"][0][0], pairs["content"][0][0]
    assert probe.last[a] == [ord("4")] and probe.targets[a] == ord("9")
    assert probe.last[b] == [ord(" ")] and probe.targets[b] == ord("4")
    assert probe.find(pairs)["op"]["eligible"] == 0
    with pytest.raises(ValueError, match="differing token"):
        paired(Tokens(), {"op": [(base, ("other", " 4"))]})


def test_square_alignment_and_eligibility():
    rows = [dict(square="s", corner=i, text=text, answer=" " + str(i), step=1)
            for i, text in enumerate(("a+=", "a-=", "b+=", "b-="))]
    probe, pairs = squares(Tokens(), rows[::-1])
    named = [dict(square="s", op=i % 2, content=i // 2) for i in range(4)]
    assert factor_pairs(named, ("op", "content"), group_by="square") == pairs
    assert pairs["op"] == [(0, 1), (1, 0), (2, 3), (3, 2)]
    assert pairs["content"] == [(0, 2), (1, 3), (2, 0), (3, 1)]
    probe.correct = [True, False, True, False]
    probe._measure = lambda jobs: [False] * len(jobs)
    result = probe.find(pairs)
    assert result["op"]["eligible"] == 0
    assert result["content"]["eligible"] == 2 and result["content"]["first"] is None
    with pytest.raises(ValueError, match="incomplete"):
        squares(Tokens(), rows[:-1])
    with pytest.raises(ValueError, match="task and split"):
        squares(Tokens(), rows[:-1] + [dict(rows[-1], split="discovery")])
    with pytest.raises(ValueError, match="answer prefixes"):
        squares(Tokens(), rows[:-1] + [dict(rows[-1], answer="X3")])
    with pytest.raises(ValueError, match="disjoint"):
        squares(Tokens(), rows[:-1] + [dict(rows[-1], text="c-=")])


def test_prefix_batch_matches_uncached_patch(tmp_path):
    tfi = pytest.importorskip("tfi")
    import torch
    from indranet import DecoderLM, ModelConfig
    from indranet.export import export_model

    path = tmp_path / "tiny.safetensors"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        cfg = ModelConfig(vocab_size=61, d_model=32, n_layers=4, n_heads=4, max_seq_len=32)
        export_model(DecoderLM(cfg).eval(), path)
    model = tfi.TransformerModel.load(str(path))
    # Select four distinct clean winners independent of initial weights.
    sequences = {}
    for i in range(1, cfg.vocab_size):
        prompt = [7, 4] + [1] * (i % 3) + [i]
        logits, states = model.run_with_cache(prompt)
        sequences[int(logits[-1].argmax())] = (prompt, states)
        if len(sequences) == 4:
            break
    assert len(sequences) == 4
    prompts, states = zip(*sequences.values())
    targets = list(sequences)
    probe = CommitProbe(model, prompts, targets)
    matrices = {name: np.stack([row[name].ravel() for row in probe.states]) for name in probe.names}
    cached = CommitProbe.from_cache(model, probe.prefix, probe.last, targets, targets, matrices)
    conditions = [dict(family=0, language=i % 2, rule=i // 2) for i in range(4)]
    pairs = factor_pairs(conditions, ("language", "rule"))
    full = probe.find(pairs, full=True, batch_rows=9)
    fast = probe.find(pairs, batch_rows=7)
    assert cached.find(pairs, batch_rows=7) == fast
    for axis, directions in pairs.items():
        counts = []
        for name in probe.names:
            wins = 0
            for dst, src in directions:
                edit = tfi.Intervention("set", states[src][name][-1], rows=[-1])
                logits = model.forward(prompts[dst], hooks={name: edit})[-1]
                wins += int(logits[targets[src]] > logits[targets[dst]])
            counts.append(wins)
        assert full[axis]["counts"] == counts
        assert fast[axis]["first"] == from_counts(counts, 4)["first"]

    # A study may expect a third token after applying the recipient's code.
    donor_ids = [src for _, src in pairs["language"]]
    expected = np.asarray(targets)[[3, 2, 1, 0]]
    top = transfer_curve(model, probe.prefix, probe.last, matrices, donor_ids,
                         lambda batch: [int(z.argmax()) for z in batch])
    result = from_wins(top == expected)
    assert result["counts"][-1] == 0
    assert from_wins(top == np.asarray(targets)[donor_ids])["counts"][-1] == 4

    # Research archives also need the actual logits, including repeated recipients,
    # and can replay just a suffix of blocks using altered donor residuals.
    recipients = [3, 0, 3]
    donors = [2, 3, 1]
    blocks = range(2, model.n_layers)
    edited = {probe.names[b]: matrices[probe.names[b]] * 0.75 for b in blocks}
    curve = transfer_curve(model, probe.prefix, [probe.last[i] for i in recipients], edited, donors,
                           np.vstack, blocks=blocks, prefix_of=recipients)
    for j, b in enumerate(blocks):
        name = probe.names[b]
        for i, (dst, src) in enumerate(zip(recipients, donors)):
            edit = tfi.Intervention("set", edited[name][src], rows=[-1])
            z = model.forward(prompts[dst], hooks={name: edit})[-1]
            np.testing.assert_allclose(curve[j, i], z, rtol=1e-4, atol=1e-5)

    # Fold-specific projections update only selected rows and preserve their order.
    rows = [3, 1]
    name = probe.names[1]
    sources = matrices[name][[1, 0, 3, 2]]
    eye = np.eye(model.d_model, dtype=np.float32)
    for basis, complement in ((eye, False), (eye[:, :5].copy(), True)):
        projected = projected_transfer(model, probe.prefix, probe.last, name, sources, rows, basis,
                                       complement=complement)
        for j, dst in enumerate(rows):
            edit = tfi.Intervention.project(basis, targets=sources[dst], rows=[-1], complement=complement)
            z = model.forward(prompts[dst], hooks={name: edit})[-1]
            np.testing.assert_allclose(projected[j], z, rtol=1e-4, atol=1e-5)
