# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _posts(n=600, dim=16, days=8, channels=6, seed=11):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, dim)).astype(np.float32)
    src = rng.integers(0, n, n // 3)
    E[src[: n // 6]] = E[src[n // 6: n // 3]] + 0.3 * rng.normal(size=(n // 6, dim)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    ts = np.sort(rng.uniform(0, days * 24, n))
    ts[-3:] = ts[-4] + np.array([200.0, 400.0, 401.0])          # tail posts with fewer than 4 candidates or none
    chan = rng.integers(0, channels, n)
    return E, ts, chan


def _brute(E, ts, chan, i):
    j = np.flatnonzero((np.abs(ts - ts[i]) <= 48) & (chan != chan[i]))
    return j, E[j] @ E[i]


def test_candidate_pass_equals_g10_mnn_edges_and_broken_version_differs():
    import checks_2026_12 as ck
    import g10_paraphrase as g10
    E, ts, chan = _posts()
    thr = 0.3
    want = {(i, j) for i, j, _ in g10.mnn_edges(E, ts, chan, thr, block=64)}
    cp = ck.candidate_pass(E, ts, chan, block=64)
    assert len(want) > 20 and ck.mutual_pairs(cp["nn"], cp["best"], thr) == want
    bad = ck.candidate_pass(E, ts, chan, block=64, cross_channel=False)
    assert ck.mutual_pairs(bad["nn"], bad["best"], thr) != want


def test_mean_of_k_nearest_candidates_equals_brute_force_with_fewer_than_k():
    import checks_2026_12 as ck
    E, ts, chan = _posts()
    cp = ck.candidate_pass(E, ts, chan, block=64)
    for i in list(range(0, 600, 37)) + [597, 598, 599]:
        j, c = _brute(E, ts, chan, i)
        if len(j) == 0:
            assert cp["kc"][i] == 0 and np.isnan(cp["mk"][i]) and cp["nn"][i] == -1
            continue
        top = np.sort(c)[-4:]
        assert cp["kc"][i] == len(top) and abs(cp["mk"][i] - top.mean()) < 1e-6
        assert cp["nn"][i] == j[np.argmax(c)]
    assert (cp["kc"] < 4).any() and (cp["kc"] == 0).any()


def test_margin_pass_equals_brute_force():
    import checks_2026_12 as ck
    E, ts, chan = _posts()
    cp = ck.candidate_pass(E, ts, chan, block=64)
    mp = ck.margin_pass(E, ts, chan, cp["mk"], block=64)
    for i in range(0, 597, 23):
        j, c = _brute(E, ts, chan, i)
        m = c / ((cp["mk"][i] + cp["mk"][j]) / 2)
        assert mp["nn"][i] == j[np.argmax(m)] and abs(mp["best"][i] - m.max()) < 1e-6
    assert abs(ck.margin(0.9, 0.8, 0.6) - 0.9 / 0.7) < 1e-12


def test_one_way_pairs_leave_out_mutual_pairs_and_broken_version_keeps_them():
    import checks_2026_12 as ck
    E, ts, chan = _posts()
    cp = ck.candidate_pass(E, ts, chan, block=64)
    nn, best, thr = cp["nn"], cp["best"], 0.3
    want = {tuple(sorted((i, int(nn[i])))) for i in range(len(nn)) if nn[i] >= 0 and best[i] >= thr and nn[nn[i]] != i}
    got = ck.one_way_pairs(nn, best, thr)
    assert len(got) > 5 and got == want
    assert not got & ck.mutual_pairs(nn, best, thr)
    assert ck.one_way_pairs(nn, best, thr, mutual_ok=True) != want


def test_wilson_equals_statsmodels():
    import checks_2026_12 as ck
    from statsmodels.stats.proportion import proportion_confint
    for k, n in ((0, 20), (7, 20), (20, 20), (31, 40)):
        assert np.allclose(ck.wilson(k, n), proportion_confint(k, n, method="wilson"), atol=1e-12)
    assert ck.wilson(0, 0) == [None, None]


def test_weighted_share_weights_cells_by_population_and_broken_pooled_version_differs():
    import checks_2026_12 as ck
    cells = {"S1|X": np.array([0] * 10 + [1] * 10), "S1|Y": np.ones(20), "S2|X": np.array([], int)}
    N = {"S1|X": 100, "S1|Y": 900, "S2|X": 50}
    assert abs(ck.weighted_share(cells, N) - (100 * 0.5 + 900 * 1.0) / 1000) < 1e-12
    assert abs(ck.weighted_share(cells, N, weighted=False) - 0.75) < 1e-12
    lo, hi = ck.boot_weighted_share(cells, N, np.random.default_rng(1), b=999)
    assert lo < ck.weighted_share(cells, N) < hi <= 1.0


def test_cohen_kappa_equals_sklearn_and_broken_raw_agreement_differs():
    import checks_2026_12 as ck
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(4)
    a = rng.integers(0, 2, 50)
    b = np.where(rng.random(50) < 0.8, a, 1 - a)
    assert abs(ck.cohen_kappa(a, b) - cohen_kappa_score(a, b)) < 1e-12
    assert abs(ck.cohen_kappa(a, b, chance=False) - cohen_kappa_score(a, b)) > 0.05
    lo, hi = ck.boot_kappa(a, b, np.random.default_rng(2), b_=999)
    assert lo < ck.cohen_kappa(a, b) < hi


def test_weighted_auc_equals_sklearn_and_broken_unweighted_version_differs():
    import checks_2026_12 as ck
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 200)
    s = y * 0.3 + rng.normal(size=200)
    s[:40] = np.round(s[:40], 1)
    w = np.where(s > 0.5, 40.0, 1.0) * (1 + y)
    assert abs(ck.weighted_auc(s, y, w) - roc_auc_score(y, s, sample_weight=w)) < 1e-12
    assert abs(ck.weighted_auc(s, y, w, use_weights=False) - roc_auc_score(y, s, sample_weight=w)) > 0.01


def test_pairwise_recall_counts_same_day_pairs_and_broken_version_counts_across_days():
    import checks_2026_12 as ck
    story = [1, 1, 1, 2, 3, 3]
    day = ["a", "a", "a", "a", "b", "b"]
    assert abs(ck.pairwise_recall(story, day) - (3 + 1) / (6 + 1)) < 1e-12
    assert abs(ck.pairwise_recall(story, day, same_day=False) - 4 / 15) < 1e-12
    assert ck.pairwise_recall([1], ["a"]) is None


def test_read_labels_after_an_editor_resave_and_broken_raw_version_fails(tmp_path):
    import checks_2026_12 as ck
    import openpyxl
    p = tmp_path / "s.xlsx"
    F = pd.DataFrame({"pair_id": [f"L{k:03d}" for k in range(1, 7)], "text A": list("abcdef"), "text B": list("ghijkl")})
    ck.write_sheet(p, F, ck.CODEBOOK_LINKS, {"pair_id": 9})
    wb = openpyxl.load_workbook(p)
    ws = wb["labels"]
    assert ws.data_validations.dataValidation[0].formula1 == '"1,0,?"'
    assert [c.value for c in ws[1]] == ["pair_id", "text A", "text B", "label", "note"] and "codebook" in wb.sheetnames
    for r, v in zip(range(2, 8), [1, 0.0, "?", " 1 ", None, "0"]):
        ws.cell(r, 4).value = v
    ws.cell(3, 5).value = "short"
    wb.save(p)
    d = ck.read_labels(p, "pair_id")
    assert d["label"].tolist() == ["1", "0", "?", "1", "", "0"] and d.loc[1, "note"] == "short"
    with pytest.raises(SystemExit):
        ck.read_labels(p, "pair_id", normalise=False)
    ws.cell(2, 4).value = "yes"
    wb.save(p)
    with pytest.raises(SystemExit):
        ck.read_labels(p, "pair_id")


def test_draw_links_fills_a_short_cell_from_the_other_and_is_reproducible():
    import checks_2026_12 as ck
    rows = []
    for s in ck.STRATA:
        nx = 5 if s == "S1" else 60
        rows += [{"s": s, "cell": "X", "doc_a": f"{s}x{k:03d}", "doc_b": "z"} for k in range(nx)]
        rows += [{"s": s, "cell": "Y", "doc_a": f"{s}y{k:03d}", "doc_b": "z"} for k in range(100)]
    P = pd.DataFrame(rows)
    L = ck.draw_links(P, ck.streams()["sample"])
    n = L.groupby(["s", "cell"]).size()
    assert n[("S1", "X")] == 5 and n[("S1", "Y")] == 35 and n[("S2", "X")] == 20 and n[("S2", "Y")] == 20
    assert not L.duplicated().any() and len(L) == 200
    assert L.equals(ck.draw_links(P, ck.streams()["sample"]))


def test_streams_are_children_of_the_d27_seed_and_not_seed_plus_one():
    import checks_2026_12 as ck
    rs = ck.streams()
    kids = np.random.SeedSequence(20261208).spawn(len(ck.STREAMS))
    assert rs["second"].integers(0, 2**31) == np.random.default_rng(kids[1]).integers(0, 2**31)
    assert ck.streams()["sample"].integers(0, 2**31) != np.random.default_rng(20261209).integers(0, 2**31)
    assert len(set(ck.STREAMS)) == 7


def test_copy_group_breakdown_keeps_links_outside_one_copy_group_and_broken_version_does_not():
    import checks_2026_12 as ck
    d = pd.DataFrame({"stratum": ["S1"] * 6 + ["S2"] * 2 + ["S3"] * 2 + ["S4"],
                      "label": ["1", "1", "1", "0", "?", "1", "0", "1", "", "1", "0"],
                      "same_copy_group": [True, True, False, False, False, False, False, True, False, True, False]})
    pt, ps = {"S1": 100, "S2": 40, "S3": 10}, {"S1": 25, "S2": 10, "S3": 0}
    r = ck.copy_group_breakdown(d, pt, ps)
    assert r["S1"]["all"]["n"] == 5 and r["S1"]["all"]["share_same_event"] == 0.8
    assert r["S1"]["not_same_copy_group"]["n"] == 3 and abs(r["S1"]["not_same_copy_group"]["share_same_event"] - 2 / 3) < 1e-12
    assert r["S1"]["not_same_copy_group"]["wilson95"] == ck.wilson(2, 3)
    assert r["S1"]["population_share_not_same_copy_group"] == 0.75 and r["S3"]["population_share_not_same_copy_group"] == 1.0
    assert r["S3"]["not_same_copy_group"]["n"] == 0 and set(r) == {"S1", "S2", "S3"}
    bad = ck.copy_group_breakdown(d, pt, ps, exclude_same=False)
    assert bad["S1"]["not_same_copy_group"]["n"] != r["S1"]["not_same_copy_group"]["n"]


def test_assign_mates_takes_the_nearest_candidate_day_and_broken_version_takes_the_first():
    import checks_2026_12 as ck
    t = pd.Timestamp
    base = pd.DataFrame({"hstory": [1, 1, 2, 2], "decision_day": ["2026-01-23", "2026-03-06", "2026-04-24", "2026-06-05"],
                         "ts": [t("2026-01-23 08:00Z"), t("2026-03-06 08:00Z"), t("2026-04-24 08:00Z"), t("2026-06-05 08:00Z")]})
    mates = pd.DataFrame({"doc_id": ["a", "b", "c"], "hstory": [1, 1, 2],
                          "ts": [t("2026-03-05 08:00Z"), t("2026-01-24 08:00Z"), t("2026-05-15 08:00Z")]})
    got = ck.assign_mates(base, mates)
    assert got.to_dict() == {"a": "2026-03-06", "b": "2026-01-23", "c": "2026-04-24"}
    assert ck.assign_mates(base, mates, nearest=False)["a"] == "2026-01-23"


def test_note_tag_matches_whole_tags_and_broken_substring_version_matches_inside_words():
    import checks_2026_12 as ck
    assert ck.note_tag("guidance; venue not stated", "guidance") and ck.note_tag("guidance; venue not stated", "venue not stated")
    assert ck.note_tag("Digest, conflict", "digest") and not ck.note_tag(None, "digest") and not ck.note_tag("same", "same occasion")
    assert not ck.note_tag("terror attack", "error") and ck.note_tag("terror attack", "error", bounded=False)


def test_link_note_sensitivity_leaves_out_tagged_pairs_and_any_is_their_union():
    import checks_2026_12 as ck
    d = pd.DataFrame({"stratum": ["S1"] * 4 + ["S2"] * 2, "cell": ["Y", "Y", "Y", "X", "Y", "Y"],
                      "label": ["1", "1", "0", "1", "?", "1"],
                      "note": ["digest", "conflict; figures differ", "", "free text", "", "Digest"]})
    pop = {f"{s}|{c}": 10 for s in ck.STRATA for c in ("X", "Y")}
    r = ck.link_note_sensitivity(d, pop)
    assert r["digest"]["pairs_left_out"] == 2 and r["conflict"]["pairs_left_out"] == 1 and r["any"]["pairs_left_out"] == 3
    assert r["any"]["share_same_event_without"]["S1"] == {"n": 2, "share": 0.5}
    assert r["digest"]["left_out_by_stratum_and_label"] == {"S1|1": 1, "S2|1": 1}
    assert r["any"]["bound_unsure_as_1"] > r["any"]["bound_unsure_as_0"]


def test_decision_note_sensitivity_counts_tagged_rows_as_1_and_as_0():
    import checks_2026_12 as ck
    KD = pd.DataFrame({"post_id": ["D1", "D2", "D3", "D4"], "decision_day": ["2026-01-23"] * 4, "hstory": [1, 1, 2, 3],
                       "in_keywords": [True] * 4, "within_48h_of_story_start": [True] * 4, "decision_days_in_story": [1] * 4})
    lab = pd.DataFrame({"id": ["D1", "D2", "D3", "D4"], "label": ["1", "1", "0", "1"], "note": ["", "", "guidance", "briefing"]})
    r = ck.decision_note_sensitivity(KD, lab)
    assert r["guidance"]["counted_as_1"]["total"]["decision_posts"] == 4 and r["guidance"]["counted_as_0"]["total"]["decision_posts"] == 3
    assert r["any"]["counted_as_0"]["total"]["decision_posts"] == 2 and r["any"]["counted_as_0"]["total"]["pairwise_recall"] == 1.0
    assert r["briefing"]["rows_by_label"] == {"1": 1}
