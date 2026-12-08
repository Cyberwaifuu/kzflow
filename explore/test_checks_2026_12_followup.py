# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_second_sheet_order_replays_the_sheets_draws_and_broken_version_does_not():
    import checks_2026_12 as ck
    import checks_2026_12_followup as fu
    rng = ck.streams()["link_order"]
    rng.permutation(200)
    rng.random(200)
    want = rng.permutation(50)
    assert (fu.second_sheet_order(200, 50, ck.streams()["link_order"]) == want).all()
    assert not (fu.second_sheet_order(200, 50, ck.streams()["link_order"], replay=False) == want).all()


def test_unchanged_catches_an_edit_in_case_or_space_and_broken_version_misses_it():
    import checks_2026_12_followup as fu
    g = pd.DataFrame({"id": ["a", "b", "c"], "text": ["Rate up", "x", "y"], "gap": [1.0, 2.5, 3.0]})
    r = pd.DataFrame({"id": ["c", "b", "a"], "text": ["y", "x", "rate up "], "gap": [3.0, 2.5, 1.0]})
    assert fu.unchanged(g, r, "id", ["text", "gap"]) == {"text": 2, "gap": 3}
    assert fu.unchanged(g, r, "id", ["text", "gap"], exact=False)["text"] == 3


def test_boot_cell_weighted_leaves_out_empty_cells_and_broken_version_counts_them_as_zero():
    import checks_2026_12_followup as fu
    cells = {"S1": (300, np.ones(10)), "S2": (100, np.array([1.0, 0.0])), "S3": (100, np.array([]))}
    r = fu.boot_cell_weighted(cells, np.random.default_rng(1), 199)
    assert abs(r["estimate"] - (300 + 50) / 400) < 1e-12 and r["population"] == 500 and r["population_without_labels"] == {"S3": 100}
    assert r["ci95_boot"][0] <= r["estimate"] <= r["ci95_boot"][1]
    bad = fu.boot_cell_weighted(cells, np.random.default_rng(1), 199, skip_empty=False)
    assert abs(bad["estimate"] - 350 / 500) < 1e-12


def test_normalise_note_reads_the_misspelt_tag_and_broken_version_does_not():
    import checks_2026_12 as ck
    import checks_2026_12_followup as fu
    for n in ("some occassion", "Some occassion; conflict"):
        assert ck.note_tag(fu.normalise_note(n), "same occasion")
        assert not ck.note_tag(fu.normalise_note(n, {}), "same occasion")
    lab = pd.DataFrame({"id": ["L2", "L1", "L3"], "note": ["some occassion", "Some occassion", "same occasion"]})
    r = fu.normalised_rows(lab)["some occassion"]
    assert r["rows"] == ["L1", "L2"] and r["code_points"].startswith("U+0073 U+006F U+006D U+0065 U+0020")


def test_cross_table_keeps_pairs_both_labelled_and_broken_version_reads_unsure_as_0():
    import checks_2026_12_followup as fu
    a = pd.Series(["1", "1", "0", "?", "1", "0"])
    b = pd.Series(["1", "0", "0", "0", "?", "1"])
    want = {"first 1 / second 1": 1, "first 1 / second 0": 1, "first 0 / second 1": 1, "first 0 / second 0": 1}
    assert fu.cross_table(a, b) == want
    assert sum(fu.cross_table(a, b, both_answered=False).values()) == 6


def test_tie_counts_count_equal_best_candidates_within_the_window_and_broken_version_looks_beyond_it():
    import checks_2026_12 as ck
    import checks_2026_12_followup as fu
    E = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]], np.float32)
    ts = np.array([0.0, 1.0, 2.0, 3.0, 300.0])
    chan = np.array([0, 1, 2, 3, 4])
    cp = ck.candidate_pass(E, ts, chan, block=2)
    nt = fu.tie_counts(E, ts, chan, cp["best"], block=2)
    assert nt.tolist() == [2, 2, 2, 3, 0]
    assert fu.tie_counts(E, ts, chan, cp["best"], block=2, window=False).tolist()[:3] == [3, 3, 3]


def test_links_per_post_counts_both_ends():
    import checks_2026_12_followup as fu
    s = fu.links_per_post(["a", "b"], ["c", "a"])
    assert s["a"] == 2 and s["b"] == 1 and s.size == 3


def test_language_group_keeps_kz_ru_and_pools_the_rest():
    import checks_2026_12_followup as fu
    assert [fu.language_group(x) for x in ("ru-ru", "kz-kz", "kz-ru", "parallel-ru", "kz-mixed")] == \
        ["ru-ru", "kz-kz", "kz-ru", "parallel or mixed", "parallel or mixed"]
