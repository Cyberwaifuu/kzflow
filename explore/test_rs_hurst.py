# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rs_hurst as rh  # noqa: E402

N = 274


def _white_noise_ok(estimate) -> bool:
    rng = np.random.default_rng(1)
    h = np.mean([estimate(rng.normal(size=N)) for _ in range(200)])
    return abs(h - 0.5) <= 0.05


def _fgn_ok(estimate) -> bool:
    rng = np.random.default_rng(2)
    h = np.mean([estimate(rh.fgn_davies_harte(N, 0.8, rng)) for _ in range(100)])
    return h > 0.7


def test_rs_white_noise_and_fgn():
    assert _white_noise_ok(lambda x: rh.rs_hurst(x)["H_AL"])
    assert _fgn_ok(lambda x: rh.rs_hurst(x)["H_AL"])


def test_rs_broken_without_cumsum_fails():
    broken = lambda x: rh.rs_hurst(x, cumulative=False)["H_AL"]  # noqa: E731
    assert not (_white_noise_ok(broken) and _fgn_ok(broken))


def test_dfa_white_noise_and_fgn():
    assert _white_noise_ok(lambda x: rh.dfa1(x)["alpha"])
    assert _fgn_ok(lambda x: rh.dfa1(x)["alpha"])


def test_dfa_broken_without_profile_fails():
    broken = lambda x: rh.dfa1(x, integrate=False)["alpha"]  # noqa: E731
    assert not (_white_noise_ok(broken) and _fgn_ok(broken))


def test_expected_rs_matches_simulated_mean():
    rng = np.random.default_rng(3)
    for n in (10, 50):
        sim = np.mean([rh.rs_of_window(rng.normal(size=n), n) for _ in range(4000)])
        assert abs(sim / rh.expected_rs(n) - 1) < 0.03, n


def test_expected_rs_with_peters_factor_misses_at_n10():
    """Negative control and the reason for D1: the Peters factor does not fit this R/S convention at small n."""
    rng = np.random.default_rng(3)
    sim = np.mean([rh.rs_of_window(rng.normal(size=10), 10) for _ in range(4000)])
    assert abs(sim / rh.expected_rs(10, peters=True) - 1) > 0.03


def test_lo_size_under_ar1_and_power_under_fgn():
    rng = np.random.default_rng(4)
    rej = np.mean([not rh.lo_modified_rs(rh.ar1_series(N, 0.5, 1.0, rng))["inside_95"] for _ in range(300)])
    assert rej <= 0.10
    pw = np.mean([not rh.lo_modified_rs(rh.fgn_davies_harte(2000, 0.9, rng))["inside_95"] for _ in range(100)])
    assert pw > 0.5


def test_lo_broken_without_long_run_variance_is_oversized():
    """Negative control: q = 0 under AR(1) ρ = 0.5 must reject far too often."""
    rng = np.random.default_rng(5)
    rej = np.mean([not rh.lo_modified_rs(rh.ar1_series(N, 0.5, 1.0, rng), q=0)["inside_95"] for _ in range(300)])
    assert rej > 0.10


def test_bridge_cdf_matches_acceptance_region():
    assert abs(rh.brownian_bridge_range_cdf(0.809) - 0.025) < 0.003
    assert abs(rh.brownian_bridge_range_cdf(1.862) - 0.975) < 0.003


def test_surrogates_band_contains_ar1_truth():
    rng = np.random.default_rng(6)
    x = rh.ar1_series(N, 0.4, 1.0, rng)
    out = rh.surrogate_percentiles(x, lambda s: rh.rs_hurst(s)["H_AL"], reps=100, seed=7)
    assert 0.2 < out["ar1_phi"] < 0.6
    assert set(out) >= {"real", "shuffle", "ar1", "inside_ar1_band"}
