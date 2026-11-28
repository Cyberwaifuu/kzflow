# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_both_days_open_requires_both_sides():
    import checks_2026_11_29 as ck
    kz, ru = pd.Series([True, True, False]), pd.Series([True, False, True])
    assert list(ck.evidenced(kz, ru)) == [True, False, False]
    assert list(ck.evidenced(kz, ru, require_both=False)) == [True, True, True]


def test_mutual_nearest_neighbours_across_channels_within_window():
    import g10_paraphrase as g10
    rng = np.random.default_rng(0)
    E = rng.normal(size=(6, 8))
    E[1] = E[0] + 0.01 * rng.normal(size=8)        # 0-1: near copies, different channels, 1 h apart -> link
    E[2] = E[0] + 0.02 * rng.normal(size=8)        # 2: same channel as 0 -> never 0's neighbour
    E[4] = E[3] + 0.01 * rng.normal(size=8)        # 3-4: similar but 100 h apart -> no link
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    ts = np.array([0.0, 1.0, 2.0, 10.0, 110.0, 200.0])
    ch = np.array([0, 1, 0, 2, 3, 4])
    got = {(i, j) for i, j, _ in g10.mnn_edges(E, ts, ch, thr=0.9)}
    assert (0, 1) in got and not any(3 in p and 4 in p for p in got) and not any({0, 2} == set(p) for p in got)
    one_way = g10.mnn_edges(E, ts, ch, thr=0.9, mutual=False)              # broken: one-way neighbours
    assert len(one_way) > len(got)


def test_union_components():
    import g10_paraphrase as g10
    c = g10.components(5, [(0, 1), (3, 4)])
    assert c[0] == c[1] and c[3] == c[4] and len({c[0], c[2], c[3]}) == 3


def test_g9_placebo_keeps_cells_and_permutes_within_them():
    import g9_economic as g9
    d = pd.DataFrame({"chday": ["a"] * 4 + ["b"] * 3 + ["c"], "id": range(8),
                      "on_topic": [1, 1, 0, 0, 1, 0, 0, 1]})
    p = g9.placebo_on_topic(d, np.random.default_rng(1))
    assert "c" not in set(p["chday"])                                      # singleton cell drops
    for cell, g in p.groupby("chday"):
        assert set(g["on_topic"]) <= set(d.loc[d["chday"] == cell, "on_topic"])
