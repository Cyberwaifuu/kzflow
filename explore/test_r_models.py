# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r_models as rm  # noqa: E402


def _panel(beta=0.3, n_groups=300, per=4, n_clusters=12, seed=0, corr=True, cluster_sd=0.0):
    """Counts with group effects correlated with x (corr) and an optional cluster-level random effect."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    cl = g % n_clusters
    a = rng.normal(0, 1, n_groups)
    x = rng.normal(0, 1, len(g)) + (0.8 * a[g] if corr else 0)
    z = rng.normal(0, 1, len(g))
    u = rng.normal(0, cluster_sd, n_clusters)[cl] * x if cluster_sd else 0
    lam = np.exp(0.5 + a[g] + beta * x + 0.2 * z + u)
    y = rng.poisson(lam)
    return y, np.column_stack([x, z]), g, cl


def test_ppml_fe_recovers_beta_with_correlated_group_effects():
    y, X, g, _ = _panel(beta=0.3, n_groups=2000)
    b = rm.ppml_fe(y, X, g)["beta"]
    assert abs(b[0] - 0.3) < 0.03 and abs(b[1] - 0.2) < 0.03


def test_ppml_pooled_broken_version_is_biased():
    y, X, g, _ = _panel(beta=0.3, n_groups=2000)
    b = rm.ppml_fe(y, X, g, pooled=True)["beta"]
    assert abs(b[0] - 0.3) > 0.1


def test_ppml_drops_singletons_and_zero_groups():
    y = np.array([0, 0, 3, 1, 5, 2, 0])
    X = np.arange(7, dtype=float)[:, None]
    g = np.array([0, 0, 1, 1, 2, 3, 3])
    f = rm.ppml_fe(y, X, g)
    assert f["dropped_all_zero_groups"] == 1 and f["dropped_singleton_groups"] == 1 and f["n_used"] == 4


def test_pair_fe_equals_binomial_logit():
    # two posts per pair: pair-FE Poisson = binomial logit of y_kz on Y with log-odds β*(x_kz - x_ru)
    rng = np.random.default_rng(1)
    n = 400
    d = rng.normal(size=n)
    Y = rng.integers(1, 20, n)
    yk = rng.binomial(Y, 1 / (1 + np.exp(-(0.4 + 0.7 * d))))
    y = np.column_stack([yk, Y - yk]).ravel()
    X = np.column_stack([np.tile([1.0, 0.0], n), np.column_stack([d, np.zeros(n)]).ravel()])
    pair = np.repeat(np.arange(n), 2)
    b = rm.ppml_fe(y, X, pair)["beta"]
    # direct Newton for the binomial logit
    Z = np.column_stack([np.ones(n), d])
    g = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ g))
        g += np.linalg.solve((Z * (Y * p * (1 - p))[:, None]).T @ Z, Z.T @ (yk - Y * p))
    assert np.allclose(b, g, atol=1e-8)


def _size(by_cluster: bool, reps=200):
    rej = 0
    for s in range(reps):
        y, X, g, cl = _panel(beta=0.0, n_groups=240, per=4, n_clusters=12, seed=100 + s, corr=False, cluster_sd=0.5)
        rej += rm.score_boot_p(y, X, g, cl, 0, B=199, seed=s, by_cluster=by_cluster)["p"] <= 0.05
    return rej / reps


def test_score_bootstrap_size_with_12_clusters():
    assert 0.02 <= _size(True) <= 0.09


def test_score_bootstrap_broken_per_observation_is_oversized():
    assert _size(False) > 0.15


def test_score_bootstrap_power():
    hits = 0
    for s in range(60):
        y, X, g, cl = _panel(beta=0.25, n_groups=240, per=4, n_clusters=12, seed=500 + s, corr=False)
        hits += rm.score_boot_p(y, X, g, cl, 0, B=199, seed=s)["p"] <= 0.05
    assert hits / 60 > 0.5


def _weekly_pairs(seed=3, n_weeks=30, per_week=30):
    """Pairs whose language effect varies by week (week-level clustering of the contrast)."""
    rng = np.random.default_rng(seed)
    wk = np.repeat(np.arange(n_weeks), per_week)
    eff = 0.2 + rng.normal(0, 0.5, n_weeks)[wk]
    n = len(wk)
    lam_ru = np.exp(rng.normal(1.5, 0.5, n))
    y = np.column_stack([rng.poisson(lam_ru * np.exp(eff)), rng.poisson(lam_ru)]).ravel()
    X = np.tile([1.0, 0.0], n)[:, None]
    return y, X, np.repeat(np.arange(n), 2), np.repeat(wk, 2)


def test_week_bootstrap_wider_than_pair_bootstrap_under_week_clustering():
    y, X, pair, week = _weekly_pairs()
    good = rm.pair_week_boot(y, X, pair, week, 0, B=300, seed=1)
    broken = rm.pair_week_boot(y, X, pair, week, 0, B=300, seed=1, by_week=False)
    assert good["se_boot"] > 2 * broken["se_boot"]


def test_holm_and_bh_known_values():
    p = [0.01, 0.04, 0.03, 0.20, 0.002]
    assert np.allclose(rm.holm(p), [0.04, 0.09, 0.09, 0.20, 0.01])
    assert np.allclose(rm.bh(p), [0.025, 0.05, 0.05, 0.20, 0.01])


def test_bh_step_up_case_and_broken_version_fails():
    p = [0.010, 0.011, 0.040, 0.042]           # raw p*m/rank: 0.040, 0.022, 0.0533, 0.042
    assert np.allclose(rm.bh(p), [0.022, 0.022, 0.042, 0.042])
    assert not np.allclose(rm.bh(p, monotone=False), [0.022, 0.022, 0.042, 0.042])


def test_decay_stats_known_times():
    d = rm.decay_stats([0.5, 2.0, 10.0, 30.0, 400.0])     # 400 h > 14 days: censored
    assert d["n"] == 4 and d["t_median_h"] == 2.0 and d["t_p90_h"] == 30.0
    assert [d[f"share_{lo}_{hi}h"] for lo, hi in rm.BANDS_H] == [0.25, 0.25, 0.25, 0.25]


def test_kappa_matches_definition_and_broken_raw_agreement_differs():
    a = [-1, 0, 1, 1, 0, 0, -1, 1, 0, 0]
    b = [-1, 0, 1, 0, 0, 1, -1, 1, 0, -1]
    po = 0.7
    pe = 0.2 * 0.3 + 0.5 * 0.4 + 0.3 * 0.3
    assert abs(rm.cohen_kappa(a, b) - (po - pe) / (1 - pe)) < 1e-12
    assert abs(rm.cohen_kappa(a, b, chance=False) - (po - pe) / (1 - pe)) > 0.1


def test_estimable_uses_only_rows_the_fit_keeps():
    # column 1 varies only inside group 2, whose outcomes are all zero (dropped by the fit)
    y = np.array([3, 1, 2, 5, 0, 0])
    X = np.column_stack([[0.1, 0.9, 0.3, 0.7, 0.2, 0.4], [0, 0, 0, 0, 1, 0]]).astype(float)
    g = np.array([0, 0, 1, 1, 2, 2])
    assert list(rm.estimable(X, y, g)) == [True, False]
    assert list(rm.estimable(X, y, g, on_used_rows=False)) == [True, True]     # broken version passes it
    with np.testing.assert_raises(np.linalg.LinAlgError):
        rm.ppml_fe(y, X, g)                                                     # and the fit is singular
    assert np.isfinite(rm.ppml_fe(y, X[:, rm.estimable(X, y, g)], g)["beta"]).all()


def _separation_data():
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(40), 6)
    x = rng.normal(size=len(g))
    y = rng.poisson(np.exp(0.5 + 0.4 * x)).astype(float)
    s = np.zeros(len(g))
    s[::6] = 1.0
    y[s == 1] = 0.0                                  # s is non-zero only where y = 0: separated
    return y, np.column_stack([x, s]), g


def test_separated_rows_drops_the_rows_and_the_fit_exists():
    y, X, g = _separation_data()
    sep = rm.separated_rows(X, y, g)
    assert sep.sum() == (X[:, 1] == 1).sum() and np.all(X[sep, 1] == 1)
    ok = rm.estimable(X[~sep], y[~sep], g[~sep])
    assert list(ok) == [True, False]
    b = rm.ppml_fe(y[~sep], X[~sep][:, ok], g[~sep])["beta"]
    assert abs(b[0] - 0.4) < 0.25
    # broken version (no drop): the separated β runs off; the fit either fails or ends far out
    try:
        b_bad = rm.ppml_fe(y, X, g)["beta"]
        assert b_bad[1] < -10
    except np.linalg.LinAlgError:
        pass


def test_separated_rows_repeats_until_nothing_changes():
    # non-zero only on c (y 0, group 1): a second separation that one pass misses
    y = np.array([0, 2, 0, 3, 1, 4, 2, 1], dtype=float)
    s1 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    s2 = np.array([0, 1, 1, 0, 0, 0, 0, 0], dtype=float)
    x = np.array([0.3, 0.1, 0.5, 0.9, 0.2, 0.8, 0.4, 0.6])
    g = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    X = np.column_stack([x, s1, s2])
    assert list(np.flatnonzero(rm.separated_rows(X, y, g))) == [0, 2]
    one = rm.separated_rows(X, y, g, iterate=False)
    assert list(np.flatnonzero(one)) == [0]                     # broken version stops after one pass
    assert rm.separated_rows(X[~one], y[~one], g[~one]).any()   # and leaves a separated column behind
