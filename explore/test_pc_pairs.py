# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pc_pairs as pp  # noqa: E402


def _pairs(b=0.3, n_channels=6, n_days=12, seed=0, post_sd=0.4):
    """Cells = channel x day with a shared mood in posts and comments; comments of a post share a post effect."""
    rng = np.random.default_rng(seed)
    rows = []
    pid = 0
    for ch in range(n_channels):
        ch_eff = rng.normal(0, 0.5)
        for day in range(n_days):
            mood = rng.normal(0, 0.5)
            for _ in range(rng.integers(2, 5)):
                sp = ch_eff + mood + rng.normal(0, 0.5)
                pe = rng.normal(0, post_sd)
                for _ in range(rng.integers(1, 7)):
                    z = rng.normal()
                    sc = b * sp + 0.8 * ch_eff + 0.8 * mood + pe + 0.2 * z + rng.normal(0, 0.5)
                    rows.append((ch, day, pid, sp, sc, z))
                pid += 1
    a = np.array(rows)
    ch, day, post = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int)
    return {"sc": a[:, 4], "sp": a[:, 3], "z": a[:, 5], "cell": ch * 1000 + day, "channel": ch, "post": post, "day": day}


def test_fe_equals_ols_with_dummies_and_channel_only_fe_is_biased():
    d = _pairs(seed=1)
    X = np.column_stack([d["sp"], d["z"]])
    b = pp.fe_ols(d["sc"], X, d["cell"])["beta"]
    D = (d["cell"][:, None] == np.unique(d["cell"])[None, :]).astype(float)
    b_dum = np.linalg.lstsq(np.column_stack([X, D]), d["sc"], rcond=None)[0][:2]
    assert np.allclose(b, b_dum, atol=1e-10)
    big = _pairs(seed=2, n_channels=10, n_days=40)
    Xb = np.column_stack([big["sp"], big["z"]])
    assert abs(pp.fe_ols(big["sc"], Xb, big["cell"])["beta"][0] - 0.3) < 0.06
    assert abs(pp.fe_ols(big["sc"], Xb, big["channel"])["beta"][0] - 0.3) > 0.15     # broken: FE by channel only


def test_weighted_fe_equals_weighted_ols_with_dummies():
    d = _pairs(seed=3)
    w = np.random.default_rng(3).uniform(0.1, 1.0, len(d["sc"]))
    X = np.column_stack([d["sp"], d["z"]])
    b = pp.fe_ols(d["sc"], X, d["cell"], w=w)["beta"]
    D = (d["cell"][:, None] == np.unique(d["cell"])[None, :]).astype(float)
    sw = np.sqrt(w)
    b_dum = np.linalg.lstsq(np.column_stack([X, D]) * sw[:, None], d["sc"] * sw, rcond=None)[0][:2]
    assert np.allclose(b, b_dum, atol=1e-10)


def test_cluster_and_twoway_vcov_shapes_and_order():
    d = _pairs(seed=4)
    fit = pp.fe_ols(d["sc"], np.column_stack([d["sp"], d["z"]]), d["cell"])
    V, G = pp.cluster_vcov(fit, d["post"])
    V2, info = pp.twoway_vcov(fit, d["post"], d["day"])
    assert G == len(np.unique(d["post"])) and V.shape == (2, 2) and np.all(np.diag(V) > 0)
    assert info["clusters_2"] == len(np.unique(d["day"])) and np.all(np.isfinite(V2))


def test_permutation_p_detects_planted_b():
    d = _pairs(b=0.3, seed=5, n_channels=8, n_days=20)
    r = pp.block_perm_p(d["sc"], d["sp"], d["z"], d["cell"], d["post"], B=999, seed=1)
    assert r["p"] < 0.01


def _null_ps(by_post: bool, n: int = 200):
    out = []
    for s in range(n):
        d = _pairs(b=0.0, seed=100 + s, n_channels=4, n_days=8, post_sd=0.8)
        out.append(pp.block_perm_p(d["sc"], d["sp"], d["z"], d["cell"], d["post"], B=199, seed=s, by_post=by_post)["p"])
    return np.array(out)


def test_permutation_p_uniform_under_null_and_broken_version_oversized():
    p = _null_ps(True)
    assert stats.kstest(p, "uniform").pvalue > 0.01
    assert 0.02 <= np.mean(p <= 0.05) <= 0.09
    bad = _null_ps(False, n=100)                     # comments permuted one by one: the post effect is broken up
    assert np.mean(bad <= 0.05) > 0.15
