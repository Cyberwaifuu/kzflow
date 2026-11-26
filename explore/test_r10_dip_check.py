# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r10_dip_check as rd  # noqa: E402

PERIODS = pd.period_range("2026-05-20", "2026-06-05", freq="D")


def test_day_dummies_mark_the_named_days():
    D = rd.day_dummies(PERIODS, rd.DIP_DAYS)
    idx = [str(p) for p in PERIODS]
    assert D.shape == (len(PERIODS), 2) and D.sum() == 2
    assert D[idx.index("2026-05-26"), 0] == 1 and D[idx.index("2026-05-27"), 1] == 1


def test_shifted_dummy_is_not_the_named_day():
    D = rd.day_dummies(PERIODS, rd.DIP_DAYS)
    shifted = np.roll(D, 1, axis=0)             # planted broken version: one day late
    assert not np.array_equal(D, shifted)


def test_missing_day_raises():
    with pytest.raises(ValueError):
        rd.day_dummies(PERIODS, ("2026-09-01",))


def test_guard_stops_on_any_difference():
    stored = {k: 0.1 for k in rd.KEYS}
    assert all(v == 0 for v in rd.guard(dict(stored), stored).values())
    with pytest.raises(SystemExit):
        rd.guard({**stored, "D_p": 0.1000001}, stored)


def _series(T=120, seed=0):
    rng = np.random.default_rng(seed)
    return {c: rng.normal(size=T) for c in ("S_mass", "S_gov", "S_blog")}


def test_copy_equals_recorded_chain_tests_without_point_dummies():
    import sentiment_chain as sc
    s = _series()
    Z = np.random.default_rng(1).standard_normal((500, sc.LAG_RANGE))
    E = sc.calendar_exog(pd.period_range("2026-01-01", periods=120, freq="D"))
    a, b = sc.chain_tests(s, Z, exog=E), rd.chain_tests_point(s, Z, exog=E)
    assert all(a[k] == b[k] for k in ("P1_p", "P2_p", "D_p", "p_chain", "P1nc_p", "C7_P1", "C7_P2"))


def test_point_dummy_breaks_recorded_hc3_and_copy_equals_row_removal():
    import sentiment_chain as sc
    s = _series()
    Z = np.random.default_rng(1).standard_normal((500, sc.LAG_RANGE))
    D = np.zeros((120, 1))
    D[60, 0] = 1.0
    with pytest.raises(np.linalg.LinAlgError):          # the recorded function: 0/0 at leverage 1
        sc.chain_tests(s, Z, exog=D)
    r = rd.chain_tests_point(s, Z, exog=D)
    assert r["rows_with_leverage_1"] == 1
    # same coefficients as OLS without that row (its values stay as lags)
    X, names = sc.lagged(s, sc.LAG_RANGE)
    y = s["S_mass"][sc.LAG_RANGE:]
    keep = np.arange(len(y)) != 60 - sc.LAG_RANGE
    b = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    ib = [names.index(f"S_blog_L{j}") for j in range(1, sc.LAG_RANGE + 1)]
    assert abs(b[ib].sum() - r["C7_P2"]) < 1e-10


def test_r10b_rows_are_the_dip_days_and_every_row_lagging_them():
    rows = rd.rows_touching(rd.DIP_DAYS, 7)
    assert rows[0] == "2026-05-26" and rows[-1] == "2026-06-03" and len(rows) == 9
    assert "2026-06-04" not in rows          # its lags 1-7 are 05-28 ... 06-03: no dip day
