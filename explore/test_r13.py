# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _counts(seed=3):
    rng = np.random.default_rng(seed)
    n, G = 3000, 300
    g = rng.integers(0, G, n)
    X = rng.normal(size=(n, 4))
    X[:, 1] += 0.6 * X[:, 0]
    mu = np.exp(0.2 * X[:, 0] - 0.1 * X[:, 1] + 0.3 * X[:, 2] + 0.05 * X[:, 3] + rng.normal(0, 0.3, G)[g])
    return rng.poisson(mu).astype(float), X, g


def test_sum_basis_gives_the_lag_sum_and_broken_version_does_not():
    import r_models as rm
    import robustness_2026_11_29 as rob
    y, X, g = _counts()
    b = rm.ppml_fe(y, X, g)["beta"]
    idx = [0, 1, 2]
    s = rm.ppml_fe(y, rob.sum_basis(X, idx), g)["beta"][0]
    assert abs(s - b[idx].sum()) < 1e-8
    broken = rm.ppml_fe(y, rob.sum_basis(X, idx, first=False), g)["beta"][0]
    assert abs(broken - b[idx].sum()) > 1e-3


def test_ols_cluster_scores_sum_equals_b_times_residual_variance_and_broken_version_differs():
    import pc_pairs as pp
    import robustness_2026_11_29 as rob
    rng = np.random.default_rng(5)
    n = 2000
    g = rng.integers(0, 200, n)
    cl = rng.integers(0, 25, n)
    Z = rng.normal(size=(n, 2))
    x = 0.8 * Z[:, 0] + rng.normal(size=n)
    y = 0.4 * x + 0.5 * Z[:, 0] - 0.3 * Z[:, 1] + rng.normal(size=n)
    import pandas as pd
    b = pp.fe_ols(y, np.column_stack([x, Z]), g)["beta"][0]
    Zt = pp.demean(Z, g)
    xd, yd = pp.demean(x, g), pp.demean(y, g)
    xr = xd - Zt @ np.linalg.lstsq(Zt, xd, rcond=None)[0]        # independent construction (lstsq, not QR)
    yr = yd - Zt @ np.linalg.lstsq(Zt, yd, rcond=None)[0]
    want = pd.Series(xr * yr).groupby(cl).sum()
    e = rob.ols_cluster_scores(y, x, Z, g, cl)
    assert len(e) == 25 and np.allclose(e.to_numpy(), want.to_numpy(), atol=1e-9)
    assert abs(e.sum() / (xr @ xr) - b) < 1e-9
    eb = rob.ols_cluster_scores(y, x, Z, g, cl, residualise_x=False)     # same total, wrong per-cluster values
    assert np.max(np.abs(eb.to_numpy() - want.to_numpy())) > 1e-2


def test_shares_stem_matches_five_letter_prefixes_and_broken_whole_word_version_misses():
    import zakonkz_check_2026_11_29 as zk
    post, comment = "Нацбанк повысил базовую ставку", "ставки опять растут, нацбанку виднее"
    assert zk.shares_stem(post, comment)
    assert not zk.shares_stem(post, comment, prefix=False)
    assert not zk.shares_stem("Курс тенге вырос", "Цены растут")      # words under 5 letters and different stems
    assert zk.stems("Ставка 2026 ставки") == {"ставк"}


def test_allocate_is_proportional_with_largest_remainder_and_broken_equal_split_differs():
    import zakonkz_human_sheet as zh
    assert zh.allocate([91, 91, 90], 100) == [34, 33, 33]
    assert sum(zh.allocate([50, 30, 20], 10)) == 10 and zh.allocate([50, 30, 20], 10) == [5, 3, 2]
    assert zh.allocate([50, 30, 20], 10, proportional=False) != [5, 3, 2]


def test_direction_and_first_layer_and_their_broken_versions():
    import pandas as pd
    import g3_g10_followup_2026_11_29 as fx
    d = pd.Series([0.02, -0.015])
    assert list(fx.direction(d)) == ["depreciation", "appreciation"]
    assert list(fx.direction(d, sign=-1)) == ["appreciation", "depreciation"]
    t0, t1 = pd.Timestamp("2026-01-01 10:00", tz="UTC"), pd.Timestamp("2026-01-01 12:00", tz="UTC")
    assert fx.first_layer_of(t0, t1, "government", "blogger") == "government"
    assert fx.first_layer_of(t1, t0, "government", "blogger") == "blogger"
    assert fx.first_layer_of(t0, t0, "government", "blogger") == "same time"
    assert fx.first_layer_of(t0, t1, "government", "blogger", swap=True) == "blogger"


def test_kappa_and_gwet_ac1_against_references_and_broken_ac1():
    from sklearn.metrics import cohen_kappa_score
    import zakonkz_human_check as hc
    a = np.array([0] * 40 + [1] * 5 + [-1] * 5 + [0] * 5)
    b = np.array([0] * 38 + [1] * 2 + [1] * 4 + [0] * 1 + [-1] * 3 + [0] * 2 + [0] * 3 + [-1] * 2)
    assert abs(hc.kappa(a, b) - cohen_kappa_score(a, b)) < 1e-12
    po = np.mean(a == b)
    pi = [(np.mean(a == k) + np.mean(b == k)) / 2 for k in (-1, 0, 1)]
    pe = sum(p * (1 - p) for p in pi) / 2
    assert abs(hc.gwet_ac1(a, b) - (po - pe) / (1 - pe)) < 1e-12
    assert abs(hc.gwet_ac1(a, b, cohen_pe=True) - hc.gwet_ac1(a, b)) > 1e-3
    assert abs(hc.gwet_ac1(a, b, cohen_pe=True) - cohen_kappa_score(a, b)) < 1e-12


def test_read_xlsx_reads_shared_inline_and_numeric_cells(tmp_path):
    import zipfile
    import zakonkz_human_check as hc
    p = tmp_path / "t.xlsx"
    m = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    r = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {m} {r}><sheets><sheet name="Other" sheetId="1" r:id="rId1"/><sheet name="Разметка" sheetId="2" r:id="rId2"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml", f'<sst {m}><si><t>Item</t></si><si><t>Doubt</t></si><si><t>Z001</t></si></sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {m}><sheetData><row r="1"><c r="A1"><v>9</v></c></row></sheetData></worksheet>')
        z.writestr("xl/worksheets/sheet2.xml", f'<worksheet {m}><sheetData>'
                   '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>tone</t></is></c><c r="D1" t="s"><v>1</v></c></row>'
                   '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>-1</v></c><c r="D2" t="inlineStr"><is><t>?</t></is></c></row>'
                   '</sheetData></worksheet>')
    rows = hc.read_xlsx(p, "Разметка")
    assert rows == [["Item", "tone", "", "Doubt"], ["Z001", "-1", "", "?"]]
    assert hc.sheet_names(p) == ["Other", "Разметка"]
    name, rows2 = hc.label_sheet(p)                     # the sheet with item, tone and doubt headers, not «Other»
    assert name == "Разметка" and rows2 == rows
    assert hc.to_tone("−1") == -1 and hc.to_tone("1") == 1 and hc.to_tone("0.0") == 0
