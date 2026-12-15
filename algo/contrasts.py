"""Build matched commitment contrasts and summarize custom per-trial outcomes."""

from collections import defaultdict
from math import prod

import numpy as np

from .commit import from_counts


def _fields(names):
    return (names,) if isinstance(names, str) else tuple(names)


def _mask(eligible, n):
    if eligible is None:
        return np.ones(n, dtype=bool)
    mask = np.asarray(eligible)
    if mask.dtype != np.bool_ or mask.shape != (n,):
        raise ValueError("expected one boolean eligibility flag per row")
    return mask


def factor_pairs(rows, factors, *, group_by="family", eligible=None):
    """Build directed (recipient, donor) pairs changing one named factor at a time.

    Each group must contain one row per combination of its observed levels.
    Match on all other factors and group fields. Apply an optional row mask
    to both endpoints after checking the design, preserving original indices.
    """
    factors, keys = _fields(factors), _fields(group_by)
    if not factors or len(set(keys + factors)) != len(keys) + len(factors):
        raise ValueError("expected distinct group and factor fields and at least one factor")
    groups = defaultdict(dict)
    for i, row in enumerate(rows):
        key = tuple(row[k] for k in keys)
        cell = tuple(row[k] for k in factors)
        if cell in groups[key]:
            raise ValueError(f"{key}: duplicate factor combination {cell}")
        groups[key][cell] = i
    if not groups:
        raise ValueError("no rows")

    keep = _mask(eligible, sum(map(len, groups.values())))
    pairs = {name: [] for name in factors}
    for key, cells in groups.items():
        levels = [{cell[j] for cell in cells} for j in range(len(factors))]
        if any(len(values) < 2 for values in levels) or prod(map(len, levels)) != len(cells):
            raise ValueError(f"{key}: incomplete design or constant factor")
        for j, name in enumerate(factors):
            matched = defaultdict(list)
            for cell, i in cells.items():
                if keep[i]:
                    matched[cell[:j] + cell[j + 1:]].append(i)
            for indices in matched.values():
                pairs[name].extend((i, k) for i in indices for k in indices if k != i)
    for directions in pairs.values():
        directions.sort()
    return pairs


def from_wins(wins, *, eligible=None, threshold=0.8):
    """Summarize a full boolean [block, trial] curve with one fixed trial mask.

    The caller defines success, e.g. donor preference, a unique top token,
    or a correct answer under the recipient's code. Supply every block from 0.
    """
    wins = np.asarray(wins)
    if wins.dtype != np.bool_ or wins.ndim != 2 or not wins.shape[0]:
        raise ValueError("expected a nonempty block axis and boolean outcomes per trial")
    if eligible is not None:
        wins = wins[:, _mask(eligible, wins.shape[1])]
    counts = np.count_nonzero(wins, axis=1).tolist()
    return dict(counts=counts, **from_counts(counts, wins.shape[1], threshold))
