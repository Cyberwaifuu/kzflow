# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


# --- PPML with one-way FE
def _prep(y, X, g):
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    codes, uniq = pd.factorize(np.asarray(g))
    Yg = np.bincount(codes, weights=y)
    ng = np.bincount(codes)
    keep_g = (Yg > 0) & (ng > 1)
    keep = keep_g[codes]
    info = {"n_in": int(len(y)), "groups_in": int(len(uniq)), "dropped_all_zero_groups": int(((Yg == 0) & (ng > 1)).sum()),
            "dropped_singleton_groups": int((ng == 1).sum()), "n_used": int(keep.sum()), "groups_used": int(keep_g.sum())}
    c2, _ = pd.factorize(codes[keep])
    return y[keep], X[keep], c2, keep, info


def _pi_mu(X, beta, c, y):
    eta = X @ beta
    m = np.full(c.max() + 1, -np.inf)
    np.maximum.at(m, c, eta)
    e = np.exp(eta - m[c])
    den = np.bincount(c, weights=e)
    pi = e / den[c]
    Yg = np.bincount(c, weights=y)
    return pi, Yg[c] * pi, Yg


def _hessian(X, mu, c, Yg):
    G = c.max() + 1
    Sx = np.zeros((G, X.shape[1]))
    np.add.at(Sx, c, mu[:, None] * X)
    return (X * mu[:, None]).T @ X - (Sx / Yg[:, None]).T @ Sx


def ppml_fe(y, X, g, *, maxiter: int = 100, tol: float = 1e-10, pooled: bool = False) -> dict:
    """β of E[y | x, group] = exp(α_group + xβ). pooled=True (all in one group) is the planted broken version."""
    if pooled:
        g = np.zeros(len(np.asarray(y)), dtype=int)
    y, X, c, keep, info = _prep(y, X, g)
    beta = np.zeros(X.shape[1])
    ll_old = -np.inf
    for it in range(maxiter):
        pi, mu, Yg = _pi_mu(X, beta, c, y)
        ll = float(np.sum(y * np.log(pi + 1e-300)))
        grad = X.T @ (y - mu)
        H = _hessian(X, mu, c, Yg)
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            b_new = beta + t * step
            pi_n, _, _ = _pi_mu(X, b_new, c, y)
            ll_new = float(np.sum(y * np.log(pi_n + 1e-300)))
            if ll_new >= ll - 1e-12 or t < 1e-8:
                break
            t /= 2
        beta = b_new
        if abs(ll_new - ll_old) < tol and np.max(np.abs(t * step)) < 1e-8:
            break
        ll_old = ll_new
    pi, mu, Yg = _pi_mu(X, beta, c, y)
    H = _hessian(X, mu, c, Yg)
    return {"beta": beta, "mu": mu, "y": y, "X": X, "c": c, "keep": keep, "H": H, "iterations": it + 1, **info}


def cluster_vcov(fit: dict, cluster) -> np.ndarray:
    """CR1: H⁻¹ (Σ_c S_c S_cᵀ) H⁻¹ * G/(G - 1); S_c = Σ_{i∈c} x_i (y_i - μ_i). cluster: per original row."""
    cl = np.asarray(cluster)[fit["keep"]]
    codes, uniq = pd.factorize(cl)
    S = np.zeros((len(uniq), fit["X"].shape[1]))
    np.add.at(S, codes, fit["X"] * (fit["y"] - fit["mu"])[:, None])
    Hi = np.linalg.inv(fit["H"])
    G = len(uniq)
    return Hi @ (S.T @ S) @ Hi * G / (G - 1)


def score_boot_p(y, X, g, cluster, k: int, *, B: int = 9999, seed: int = 20261128, by_cluster: bool = True) -> dict:
    """Kline-Santos score bootstrap of H0: β_k = 0. Restricted fit without column k; efficient score of β_k per"""
    X = np.asarray(X, dtype=float)
    others = [j for j in range(X.shape[1]) if j != k]
    r = ppml_fe(y, X[:, others], g)
    Xf = X[r["keep"]]
    s = Xf * (r["y"] - r["mu"])[:, None]
    Yg = np.bincount(r["c"], weights=r["y"])
    H = _hessian(Xf, r["mu"], r["c"], Yg)
    a = H[k, others] @ np.linalg.inv(H[np.ix_(others, others)])
    e = s[:, k] - s[:, others] @ a
    cl = np.asarray(cluster)[r["keep"]] if by_cluster else np.arange(len(e))
    codes, uniq = pd.factorize(cl)
    ec = np.bincount(codes, weights=e)
    T = ec.sum() ** 2 / np.sum(ec ** 2)
    rng = np.random.default_rng(seed)
    W = WEBB[rng.integers(0, 6, size=(B, len(ec)))]
    num = (W @ ec) ** 2
    den = (W ** 2) @ (ec ** 2)
    Tb = num / den
    return {"T": float(T), "p": float((1 + np.sum(Tb >= T)) / (B + 1)), "clusters": int(len(ec)), "B": B}


def varying(X, g) -> np.ndarray:
    """Columns with variation inside the fixed-effect groups (the others cannot be estimated with these FE)."""
    X = np.asarray(X, dtype=float)
    codes = pd.factorize(np.asarray(g))[0]
    n = np.bincount(codes)
    out = []
    for j in range(X.shape[1]):
        m = np.bincount(codes, weights=X[:, j]) / n
        out.append(np.sum((X[:, j] - m[codes]) ** 2) > 1e-12)
    return np.array(out)


def used_rows(y, g) -> np.ndarray:
    """Rows ppml_fe keeps: groups with Σy > 0 and more than one observation."""
    y = np.asarray(y, dtype=float)
    codes = pd.factorize(np.asarray(g))[0]
    return ((np.bincount(codes, weights=y) > 0) & (np.bincount(codes) > 1))[codes]


def estimable(X, y, g, *, on_used_rows: bool = True) -> np.ndarray:
    """Columns with variation inside the groups ppml_fe keeps. on_used_rows=False (variation over all rows,"""
    keep = used_rows(y, g) if on_used_rows else np.ones(len(np.asarray(y)), dtype=bool)
    return varying(np.asarray(X, dtype=float)[keep], np.asarray(g)[keep])


def separated_rows(X, y, g, *, iterate: bool = True) -> np.ndarray:
    """
    Rows to drop for separation (Santos Silva & Tenreyro 2010; Correia, Guimarães & Zylkin 2019, the rule for
    one-signed columns). On the rows ppml_fe keeps, a column that is >= 0 (or <= 0) everywhere and 0 wherever y > 0
    """
    X, y, g = np.asarray(X, dtype=float), np.asarray(y, dtype=float), np.asarray(g)
    drop = np.zeros(len(y), dtype=bool)
    while True:
        u = np.zeros(len(y), dtype=bool)
        u[~drop] = used_rows(y[~drop], g[~drop])
        rows, Xu, yu = np.flatnonzero(u), X[u], y[u]
        new = np.zeros(len(y), dtype=bool)
        for j in range(X.shape[1]):
            x = Xu[:, j]
            if (np.all(x >= 0) or np.all(x <= 0)) and np.any(x != 0) and np.all(x[yu > 0] == 0):
                new[rows[x != 0]] = True
        if not new.any():
            return drop
        drop |= new
        if not iterate:
            return drop


def pair_week_boot(y, X, pair, week, k: int, *, B: int = 9999, seed: int = 20261202, by_week: bool = True) -> dict:
    """
    β_k of the pair fixed-effect PPML; bootstrap over weeks (all pairs of a drawn week enter together, a pair drawn
    twice gets two fixed effects). Two-sided p = share of |β*_k - β_k| >= |β_k| (null-centred); CI = 2.5/97.5
    """
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    pair, week = np.asarray(pair), np.asarray(week)
    fit = ppml_fe(y, X, pair)
    bhat = float(fit["beta"][k])
    unit = week if by_week else pair
    units, inv = np.unique(unit, return_inverse=True)
    rows_of = [np.flatnonzero(inv == u) for u in range(len(units))]
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    n_sep = 0
    for b in range(B):
        pick = rng.integers(0, len(units), len(units))
        idx = np.concatenate([rows_of[u] for u in pick])
        rep = np.concatenate([np.full(len(rows_of[u]), j) for j, u in enumerate(pick)])
        gid = pd.factorize(pd.Series(pair[idx]).astype(str) + "#" + pd.Series(rep).astype(str))[0]
        sep = separated_rows(X[idx], y[idx], gid)
        n_sep += bool(sep.any())
        yb, Xb, gb = y[idx][~sep], X[idx][~sep], gid[~sep]
        ok = estimable(Xb, yb, gb)
        if not ok[k]:                                    # the tested column itself cannot be estimated in this draw
            draws[b] = np.nan
            continue
        kk = int(np.sum(ok[:k]))
        try:
            draws[b] = ppml_fe(yb, Xb[:, ok], gb)["beta"][kk]
        except np.linalg.LinAlgError:
            draws[b] = np.nan
    d = draws[np.isfinite(draws)]
    return {"beta": bhat, "p": float(np.mean(np.abs(d - bhat) >= abs(bhat))),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "se_boot": float(np.std(d, ddof=1)),
            "B_ok": int(len(d)), "draws_with_separated_rows": int(n_sep), "clusters": int(len(units)), "n_used": fit["n_used"], "pairs_used": fit["groups_used"]}


# --- multiplicity
def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def bh(p, *, monotone: bool = True) -> np.ndarray:
    """Benjamini-Hochberg q. monotone=False (no step-up minimum) is the planted broken version."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    o = np.argsort(p)
    raw = p[o] * m / np.arange(1, m + 1)
    if monotone:
        raw = np.minimum.accumulate(raw[::-1])[::-1]
    q = np.empty(m)
    q[o] = np.minimum(raw, 1.0)
    return q


# --- R5
BANDS_H = ((0, 1), (1, 6), (6, 24), (24, 14 * 24))


def decay_stats(hours: np.ndarray) -> dict:
    """Arrival times (hours after the post, sorted or not) of one post's comments, censored at 14 days:"""
    h = np.sort(np.asarray(hours, dtype=float))
    h = h[h <= 14 * 24]
    n = len(h)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "t_median_h": float(h[int(np.ceil(n / 2)) - 1]), "t_p90_h": float(h[int(np.ceil(0.9 * n)) - 1])}
    for lo, hi in BANDS_H:
        out[f"share_{lo}_{hi}h"] = float(np.mean((h > lo) & (h <= hi)) if lo > 0 else np.mean(h <= hi))
    return out


# --- R.8
def cohen_kappa(a, b, labels=(-1, 0, 1), *, chance: bool = True) -> float:
    """Cohen's κ; chance=False (raw agreement) is the planted broken version."""
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    if not chance:
        return po
    pe = float(sum(np.mean(a == lab) * np.mean(b == lab) for lab in labels))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan
