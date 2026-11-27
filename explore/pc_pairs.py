# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd


def demean(A, g, w=None) -> np.ndarray:
    """Within-group (weighted) demeaning of the columns of A."""
    A = np.asarray(A, dtype=float)
    one = A.ndim == 1
    A = A.reshape(len(A), -1)
    codes = pd.factorize(np.asarray(g))[0]
    w = np.ones(len(A)) if w is None else np.asarray(w, dtype=float)
    sw = np.bincount(codes, weights=w)
    M = np.column_stack([np.bincount(codes, weights=w * A[:, j]) / sw for j in range(A.shape[1])])
    out = A - M[codes]
    return out[:, 0] if one else out


def fe_ols(y, X, g, *, w=None) -> dict:
    """β of y on X with fixed effects for g (within transformation; weights w if given)."""
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float).reshape(len(y), -1)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    yt, Xt = demean(y, g, w), demean(X, g, w)
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(Xt * sw[:, None], yt * sw, rcond=None)[0]
    e = yt - Xt @ beta
    n_groups = len(pd.unique(np.asarray(g)))
    return {"beta": beta, "Xt": Xt, "e": e, "w": w, "n": int(len(y)), "groups": int(n_groups)}


def _meat(fit, cl):
    codes, uniq = pd.factorize(np.asarray(cl))
    S = np.zeros((len(uniq), fit["Xt"].shape[1]))
    np.add.at(S, codes, fit["Xt"] * (fit["w"] * fit["e"])[:, None])
    return S.T @ S, len(uniq)


def cluster_vcov(fit, cl) -> tuple[np.ndarray, int]:
    """CR1: G/(G - 1) * (N - 1)/(N - K) * bread * meat * bread (FE nested in clusters are not counted in K)."""
    Xt, w = fit["Xt"], fit["w"]
    bread = np.linalg.inv((Xt * w[:, None]).T @ Xt)
    meat, G = _meat(fit, cl)
    n, k = Xt.shape
    return bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - k), G


def twoway_vcov(fit, c1, c2) -> tuple[np.ndarray, dict]:
    """V(c1) + V(c2) - V(c1 ∩ c2), each CR1 with its own G."""
    c1, c2 = np.asarray(c1).astype(str), np.asarray(c2).astype(str)
    V1, G1 = cluster_vcov(fit, c1)
    V2, G2 = cluster_vcov(fit, c2)
    V12, G12 = cluster_vcov(fit, np.char.add(np.char.add(c1, "#"), c2))
    return V1 + V2 - V12, {"clusters_1": G1, "clusters_2": G2, "clusters_12": G12}


def block_perm_p(y, x, Z, g, post, *, B: int = 1000, seed: int = 20261126, by_post: bool = True, w=None) -> dict:
    """Permutation p of b (coefficient of x) in y = b x + Zγ + α(g) + e. Within each cell g with >= 2 posts, the post-level"""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    Zt = demean(np.asarray(Z, dtype=float).reshape(len(y), -1), g, w)
    sw = np.sqrt(w)
    Q, _ = np.linalg.qr(Zt * sw[:, None])

    def resid(v):
        vs = demean(v, g, w) * sw
        return vs - Q @ (Q.T @ vs)
    yr = resid(y)

    def b_of(v):
        vr = resid(v)
        return float(vr @ yr / (vr @ vr))
    b = b_of(x)
    rng = np.random.default_rng(seed)
    gc = pd.factorize(np.asarray(g))[0]
    if by_post:
        pc = pd.factorize(np.asarray(post))[0]
        first = np.unique(pc, return_index=True)[1]
        p_cell, p_x = gc[first], x[first]
        if np.any(np.abs(x - p_x[pc]) > 1e-12):
            raise ValueError("x varies within a post")
        groups = [np.flatnonzero(p_cell == c) for c in np.unique(p_cell)]
        groups = [ix for ix in groups if len(ix) >= 2]
    else:
        groups = [np.flatnonzero(gc == c) for c in np.unique(gc)]
        groups = [ix for ix in groups if len(ix) >= 2]
    draws = np.empty(B)
    for i in range(B):
        if by_post:
            v = p_x.copy()
            for ix in groups:
                v[ix] = v[rng.permutation(ix)]
            xp = v[pc]
        else:
            xp = x.copy()
            for ix in groups:
                xp[ix] = xp[rng.permutation(ix)]
        draws[i] = b_of(xp)
    return {"b": b, "p": float((1 + np.sum(np.abs(draws) >= abs(b))) / (B + 1)), "B": B,
            "cells_permuted": len(groups), "draws_sd": float(np.std(draws, ddof=1))}
