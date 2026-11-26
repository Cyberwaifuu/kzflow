# -*- coding: utf-8 -*-
from __future__ import annotations

import math

import numpy as np

N_SIZES = 10
MIN_WINDOW = 10
LO_ACCEPT = (0.809, 1.862)          # 95 % acceptance region of V under short memory (Lo 1991, Table II)


def window_sizes(N: int, n_sizes: int = N_SIZES, n_min: int = MIN_WINDOW) -> np.ndarray:
    """Distinct integer window sizes, geometric from n_min to N // 2."""
    return np.unique(np.round(np.geomspace(n_min, N // 2, n_sizes)).astype(int))


def _blocks(x: np.ndarray, n: int) -> np.ndarray:
    k = len(x) // n
    return x[: k * n].reshape(k, n)


def rs_of_window(x: np.ndarray, n: int, *, cumulative: bool = True) -> float:
    """Mean R/S over the non-overlapping blocks of size n. cumulative=False is the planted broken version."""
    b = _blocks(np.asarray(x, dtype=float), n)
    dev = b - b.mean(axis=1, keepdims=True)
    z = np.cumsum(dev, axis=1) if cumulative else dev
    r = z.max(axis=1) - z.min(axis=1)
    s = b.std(axis=1)
    ok = s > 0
    return float(np.mean(r[ok] / s[ok]))


def expected_rs(n: int, *, peters: bool = False) -> float:
    """Anis-Lloyd expected R/S of iid Gaussian noise. The Peters (n - 0.5)/n factor is off by default: with R from"""
    tail = sum(math.sqrt((n - i) / i) for i in range(1, n))
    if n <= 340:
        g = math.exp(math.lgamma((n - 1) / 2) - math.lgamma(n / 2)) / math.sqrt(math.pi)
    else:
        g = 1.0 / math.sqrt(n * math.pi / 2)
    return ((n - 0.5) / n if peters else 1.0) * g * tail


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(x, y, 1)[0])


def rs_hurst(x, *, cumulative: bool = True) -> dict:
    """H (raw log-log slope) and H_AL = 0.5 + slope of log(R/S) - log E[R/S]."""
    x = np.asarray(x, dtype=float)
    ns = window_sizes(len(x))
    rs = np.array([rs_of_window(x, n, cumulative=cumulative) for n in ns])
    ers = np.array([expected_rs(int(n)) for n in ns])
    ln = np.log(ns)
    return {"H": _slope(ln, np.log(rs)), "H_AL": 0.5 + _slope(ln, np.log(rs) - np.log(ers)),
            "windows": ns.tolist(), "rs": rs.tolist()}


def dfa1(x, *, integrate: bool = True) -> dict:
    """DFA-1: profile, linear detrending in non-overlapping segments, α = slope of log F(n) on log n."""
    x = np.asarray(x, dtype=float)
    y = np.cumsum(x - x.mean()) if integrate else x - x.mean()
    ns = window_sizes(len(x))
    F = []
    for n in ns:
        seg = _blocks(y, int(n))
        tt = np.arange(n)
        A = np.vstack([tt, np.ones(n)]).T
        coef, *_ = np.linalg.lstsq(A, seg.T, rcond=None)
        res = seg.T - A @ coef
        F.append(math.sqrt(float(np.mean(res ** 2))))
    return {"alpha": _slope(np.log(ns), np.log(F)), "windows": ns.tolist(), "F": F}


def andrews_q(x) -> int:
    """Andrews (1991) AR(1) plug-in bandwidth, as Lo (1991) uses it."""
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    rho = float(np.sum(d[1:] * d[:-1]) / np.sum(d * d))
    rho = min(max(rho, -0.99), 0.99)
    return int(math.floor((1.5 * len(x)) ** (1 / 3) * (2 * rho / (1 - rho ** 2)) ** (2 / 3))) if rho > 0 else 0


def brownian_bridge_range_cdf(v: float, terms: int = 100) -> float:
    """P(V <= v) for the range of a Brownian bridge: 1 + 2 Σ (1 - 4k²v²) exp(-2k²v²)."""
    if v <= 0:
        return 0.0
    k = np.arange(1, terms + 1)
    return float(1 + 2 * np.sum((1 - 4 * k ** 2 * v ** 2) * np.exp(-2 * k ** 2 * v ** 2)))


def lo_modified_rs(x, q: int | None = None) -> dict:
    """Lo's V = Q_N(q)/√N with Bartlett-weighted long-run SD; two-sided p, and inside the 95 % region or not."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    q = andrews_q(x) if q is None else int(q)
    d = x - x.mean()
    z = np.cumsum(d)
    R = max(z.max(), 0.0) - min(z.min(), 0.0)
    s2 = float(np.mean(d * d))
    for j in range(1, q + 1):
        s2 += 2 * (1 - j / (q + 1)) * float(np.sum(d[j:] * d[:-j])) / N
    V = R / math.sqrt(s2) / math.sqrt(N)
    F = brownian_bridge_range_cdf(V)
    return {"V": V, "q": q, "p_two_sided": float(min(1.0, 2 * min(F, 1 - F))),
            "inside_95": LO_ACCEPT[0] <= V <= LO_ACCEPT[1]}


def ar1_fit(x) -> tuple[float, float]:
    """OLS AR(1) with a constant: (lag-1 coefficient, residual SD)."""
    x = np.asarray(x, dtype=float)
    X = np.vstack([np.ones(len(x) - 1), x[:-1]]).T
    b, *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    res = x[1:] - X @ b
    return float(b[1]), float(res.std(ddof=2))


def ar1_series(n: int, phi: float, sd: float, rng, burn: int = 200) -> np.ndarray:
    e = rng.normal(0, sd, n + burn)
    y = np.empty(n + burn)
    y[0] = e[0]
    for i in range(1, n + burn):
        y[i] = phi * y[i - 1] + e[i]
    return y[burn:]


def fgn_davies_harte(n: int, H: float, rng) -> np.ndarray:
    """Fractional Gaussian noise by circulant embedding (Davies-Harte); used only in the tests."""
    k = np.arange(n + 1)
    g = 0.5 * ((k + 1.0) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1.0) ** (2 * H))
    c = np.concatenate([g, g[-2:0:-1]])
    lam = np.fft.fft(c).real
    lam[lam < 0] = 0
    m = len(c)
    w = rng.normal(size=m) + 1j * rng.normal(size=m)
    return np.fft.fft(np.sqrt(lam / (2 * m)) * w).real[:n] * math.sqrt(2)


def surrogate_percentiles(x, stat, reps: int, seed: int) -> dict:
    """Percentile of stat(x) among stat of reps shuffles and reps AR(1) surrogates (same length)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    real = stat(x)
    sh = np.array([stat(rng.permutation(x)) for _ in range(reps)])
    phi, sd = ar1_fit(x)
    ar = np.array([stat(ar1_series(len(x), phi, sd, rng)) for _ in range(reps)])

    def band(a):
        return {"p05": float(np.percentile(a, 5)), "p50": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                "percentile_of_real": float(np.mean(a <= real) * 100)}
    return {"real": float(real), "shuffle": band(sh), "ar1": band(ar), "ar1_phi": phi, "ar1_sd": sd,
            "inside_ar1_band": bool(np.percentile(ar, 5) <= real <= np.percentile(ar, 95))}
