# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import power_real_mc as pr  # noqa: E402

T_ = 120
W = pr.t.lag_shape("L1")
ZERO = np.zeros_like(W)


def _old_chain(seed, rho):
    if rho == 0:
        return pr.t.dgp_chain(seed, T_, 0.35 * W, ZERO, 0.25 * W, 0.20 * W)
    return pr.am.dgp_ar(seed, T_, 0.35 * W, ZERO, 0.25 * W, 0.20 * W, rho)


def _new(seed, rho, par=None):
    return pr.dgp(seed, T_, 0.35 * W, ZERO, 0.25 * W, 0.20 * W, rho, par)


def test_dgp_equals_grid_bitwise_at_old_constants():
    for rho in (0.0, 0.5):
        for seed in (9000, 9001, 9017):
            a, b = _old_chain(seed, rho), _new(seed, rho)
            for c in ("S_gov", "S_blog", "S_mass"):
                assert np.array_equal(np.asarray(a[c]), np.asarray(b[c])), (rho, seed, c)


def test_dgp_differs_when_a_constant_is_moved():
    """Negative control: the bitwise check above must notice a changed constant."""
    for key, val in (("phi_gov", 0.61), ("sd_nu", 0.19), ("sd_eps", 0.16)):
        a, b = _old_chain(9000, 0.0), _new(9000, 0.0, {key: val})
        assert not all(np.array_equal(np.asarray(a[c]), np.asarray(b[c])) for c in ("S_gov", "S_blog", "S_mass")), key


def test_cell_rho_and_mode():
    assert pr.cell_rho({"scenario": "ar05"}) == 0.5
    assert pr.cell_rho({"scenario": "model_cv", "rho": 0.3}) == 0.3
    assert pr.cell_mode({"scenario": "model_check"}) == "model_check"
    assert pr.cell_mode({"scenario": "ar05"}) is None
    assert pr.cell_mode({"scenario": "ar05", "mode": "model_cv"}) == "model_cv"


def _ref(rates):
    return {k: {"rates": {pr.GUARD_BLOCK: dict(rates)}} for k in pr.GUARD_CELLS}


def test_guard_compare_passes_exact_and_fails_planted_shift():
    rates = {"P1": 0.05, "P2": 0.04, "D": 0.06, "chain": 0.002, "holm_chain": 0.404}
    ok = pr.guard_compare(_ref(rates), _ref(rates), 1000, 1000)
    assert all(r["ok"] and r["exact"] for r in ok)
    shifted = dict(rates, holm_chain=0.404 + 0.06)     # far beyond 2.58 MCSE (~ 0.040)
    bad = pr.guard_compare(_ref(shifted), _ref(rates), 1000, 1000)
    assert not all(r["ok"] for r in bad)


def test_mc_tolerance():
    assert abs(pr.mc_tolerance(0.5, 1000) - 2.58 * np.sqrt(0.25 / 1000)) < 1e-12
    assert pr.mc_tolerance(0.0, 1000) == 1 / 1000
