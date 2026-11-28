# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_same_day as r4  # noqa: E402


def test_planted_lag_is_found_at_plus_two_and_broken_sign_puts_it_at_minus_two():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = np.r_[np.zeros(2), x[:-2]] + 0.5 * rng.normal(size=400)          # y_t = x_{t-2} + noise
    r = {k: r4.xcorr(x, y, k)["r"] for k in r4.LAGS}
    assert max(r, key=r.get) == 2 and r[2] > 0.8
    bad = {k: r4.xcorr(x, y, k, sign=-1)["r"] for k in r4.LAGS}
    assert max(bad, key=bad.get) == -2


def test_prewhitening_removes_spurious_correlation_of_independent_persistent_series():
    raw_r, pw_r = [], []
    dow = np.arange(274) % 7
    for s in range(200):
        rng = np.random.default_rng(100 + s)
        a, b = np.zeros(274), np.zeros(274)
        for t in range(1, 274):
            a[t] = 0.95 * a[t - 1] + rng.normal()
            b[t] = 0.95 * b[t - 1] + rng.normal()
        raw_r.append(r4.xcorr(r4.prewhiten(a, dow, raw=True), r4.prewhiten(b, dow, raw=True), 0)["r"])
        pw_r.append(r4.xcorr(r4.prewhiten(a, dow), r4.prewhiten(b, dow), 0)["r"])
    assert np.std(pw_r) < 0.09                                             # ~ 1/√273
    assert np.std(raw_r) > 2 * np.std(pw_r)                                # broken: no prewhitening


def test_newey_west_wider_than_iid_with_autocorrelated_products():
    rng = np.random.default_rng(3)
    x = np.convolve(rng.normal(size=420), np.ones(8) / 8, mode="valid")[:400]     # two independent smooth series:
    y = np.convolve(rng.normal(size=420), np.ones(8) / 8, mode="valid")[:400]     # their product is autocorrelated
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    r = np.sum(xs * ys) / np.sum(xs * xs)
    e = ys - r * xs
    assert r4.nw_se(xs, e) > 1.5 * r4.nw_se(xs, e, bw=0)                        # broken: bandwidth 0 = iid SE
