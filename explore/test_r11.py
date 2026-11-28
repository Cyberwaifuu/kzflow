# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_stem_rule_catches_inflections_and_broken_whole_words_miss_them():
    import f3_lexical_check as fl
    assert not fl.shares_no_stem("тарифов слишком много", "Тарифы вырастут")         # «тариф» shared
    assert fl.shares_no_stem("тарифов слишком много", "Тарифы вырастут", stem_len=None)  # broken: whole words
    assert fl.shares_no_stem("как так", "цены выросли")


def test_lag_sum_variance_uses_covariances():
    import g7_hourly as g7
    V = np.array([[1.0, 0.5], [0.5, 1.0]])
    assert g7.lag_sum_var(V, [0, 1]) == 3.0 and g7.lag_sum_var(V, [0, 1], cov=False) == 2.0
    a = np.arange(5.0)
    assert np.isnan(g7.shift(a, 2)[:2]).all() and g7.shift(a, 2)[2] == 0 and g7.shift(a, -1)[0] == 1


def test_usd_rate_parse_and_newey_west_wider_than_iid():
    import g3_fx as g3
    xml = "<rates><item><title>AMD</title><description>13.54</description><quant>10</quant></item>" \
          "<item><title>USD</title><description>506.12</description><quant>1</quant></item></rates>"
    assert g3.usd_rate(xml) == 506.12
    rng = np.random.default_rng(2)
    n = 400
    x = np.convolve(rng.normal(size=n + 9), np.ones(10) / 10, mode="valid")[:n]
    X = np.column_stack([np.ones(n), x])
    mu = np.exp(1.0 + 0.0 * x)
    y = rng.poisson(mu * np.exp(np.convolve(rng.normal(size=n + 9), np.ones(10) / 10, mode="valid")[:n]))
    b, m, ok = g3.ppml_plain(y.astype(float), X)
    assert ok
    assert g3.nw_cov(X, y.astype(float), m)[1, 1] > 1.2 * g3.nw_cov(X, y.astype(float), m, bw=0)[1, 1]


def test_hour_bin_floors_and_broken_rounding():
    import g8_base_rate_hours as g8
    t0 = pd.Timestamp("2026-06-05 11:22")
    ts = pd.Series(pd.to_datetime(["2026-06-05 11:50", "2026-06-05 11:10"]))
    assert list(g8.hour_bin(ts, t0)) == [0, -1]
    assert list(g8.hour_bin(ts, t0, floor=False)) != [0, -1]                    # broken: 11:10 rounds into hour 0


def test_half_life_one_day_for_fast_decay_and_broken_without_baseline():
    import g6_persistence as g6
    v = np.full(300, 3.0)
    for t0 in (50, 150, 250):                                   # three spikes decaying with φ = 0.45
        for j in range(12):
            v[t0 + j] += 4.0 * 0.45 ** j
    assert g6.half_life(v)["median_half_life_days"] == 1.0
    assert g6.half_life(v, baseline=False)["median_half_life_days"] != 1.0     # broken: no median baseline
    rng = np.random.default_rng(4)
    x = np.zeros(20000)
    e = rng.normal(size=20000)
    for t in range(1, 20000):
        x[t] = 0.5 * x[t - 1] + e[t]
    assert g6.half_life(3.0 + x)["median_half_life_days"] <= 2.0            # noisy AR(1), φ = 0.5


def test_ten_minute_bins():
    import g8_base_rate_hours as g8
    t0 = pd.Timestamp("2026-06-05 11:22")
    ts = pd.Series(pd.to_datetime(["2026-06-05 11:31", "2026-06-05 11:20", "2026-06-05 12:22"]))
    assert list(g8.hour_bin(ts, t0, minutes=10)) == [0, -1, 6]
