# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_mc as cm  # noqa: E402
import parquet_io as pio  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "amend"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "chain_amend.json"
POOLS = OUT_DIR / "pools.npz"
SEED0, REPS = cm.SEED0, cm.REPS
K = t.LAG_RANGE
SIZE_MAX = 0.075
SHAPES = cm.SHAPES
ALPHA = 0.05

AR_RHOS = {"ar02": 0.2, "ar05": 0.5, "ar08": 0.8}
GOV_M = {"gov_m4": 4.0, "gov_m16": 16.0}
WEEKDAY_AMP = 0.12          # наибольший |CITL| xlmr_ft на размеченных (gold|blogger 0.1196)
CHANNEL_SD = 0.09           # RMS шести ячеек G2 xlmr_ft
MODEL_SCENARIOS = ("model_cv", "model_check")
SCENARIOS = ("base", *AR_RHOS, "weekday", *MODEL_SCENARIOS, *GOV_M, "channel")
CONFIG_NAMES = ("N0", "N1", "N2", "N1f", "N2f", "N1f6", "N2f6", "P", "Pf", "M")
NULL_RATES = {"N0": ("P1", "P2", "chain"), "N1": ("P1", "chain"), "N2": ("P2", "chain"), "N1f": ("P1", "chain"),
              "N2f": ("P2", "chain"), "N1f6": ("P1",), "N2f6": ("P2",), "M": ("D",)}
SWEEP = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
T_FEASIBLE = (335, 396, 456, 547)
T_NEW = 122
T_POOLED = 396
BASE_T = cm.T
SESOI = {"P1": 0.20, "P2": 0.20}                # C7 в сырых единицах S; решение 2026-11-01
GAP_FLOOR = 0.15                                # вариант: a - b ниже порога - как пустой день, перенос
MIN_COUNT = 20
BANK_DRAWS = 5000
BANK_SEED = 20261101
INFERENCES = ("HC3", "EWC", "NW")


# 1. Процесс / Процесс
def ar_errors(n: int, sd_: float, rho: float, rng) -> np.ndarray:
    """AR(1) со стационарной SD sd_: инновации масштабированы на √(1 - ρ²)."""
    eps = rng.normal(0, sd_ * np.sqrt(1 - rho ** 2), n)
    if rho == 0:
        return eps
    out = np.empty(n)
    out[0] = rng.normal(0, sd_)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + eps[i]
    return out


def dgp_ar(seed: int, T: int, w_p1: np.ndarray, w_fb: np.ndarray, w_gov: np.ndarray, w_blog: np.ndarray,
           rho: float) -> pd.DataFrame:
    """t.dgp_chain с AR(1) в ν и u; при ρ = 0 - те же инновации и порядок чисел, побитно."""
    if rho == 0:
        return t.dgp_chain(seed, T, w_p1, w_fb, w_gov, w_blog)
    rng = np.random.default_rng(seed)
    n = T + t.BURN
    eta = rng.normal(0, 0.2, n)
    nu, u = ar_errors(n, 0.18, rho, rng), ar_errors(n, 0.15, rho, rng)
    gov, blog, mass = np.zeros(n), np.zeros(n), np.zeros(n)
    Kw = len(w_gov)

    def lag(a, i, k):
        return a[i - k] if i >= k else 0.0

    for i in range(n):
        gov[i] = np.clip(0.6 * lag(gov, i, 1) + eta[i], -1, 1)
        into = sum(w_p1[k - 1] * lag(gov, i, k) + w_fb[k - 1] * lag(mass, i, k) for k in range(1, Kw + 1))
        blog[i] = np.clip(0.3 * lag(blog, i, 1) + into + nu[i], -1, 1)
        eff = sum(w_gov[k - 1] * lag(gov, i, k) + w_blog[k - 1] * lag(blog, i, k) for k in range(1, Kw + 1))
        mass[i] = np.clip(0.05 + eff + u[i], -1, 1)
    return pd.DataFrame({"S_gov": gov[t.BURN:], "S_blog": blog[t.BURN:], "S_mass": mass[t.BURN:]})


def weekday_shift(inp: dict) -> np.ndarray:
    """3 x 7: WEEKDAY_AMP x профиль счётчиков документов слоя по дням недели (count/mean - 1, максимум модуля 1)."""
    out = np.zeros((3, 7))
    wd = inp["day"] % 7
    for lay in range(3):
        c = np.bincount(wd[inp["layer"] == lay], minlength=7).astype(float)
        r = c / c.mean() - 1
        m = np.abs(r).max()
        out[lay] = WEEKDAY_AMP * r / m if m > 0 else 0.0
    return out


def channel_offsets(inp: dict, rng, sd_: float = CHANNEL_SD) -> np.ndarray:
    """Смещение канала на документ: N(0, sd²) на канал, состав по дням - настоящий."""
    ch, ix = np.unique(inp["channel"], return_inverse=True)
    return rng.normal(0, sd_, len(ch))[ix]


# 2. Ошибка модели
class Pools:
    """Эмпирические распределения S | метка: ячейка слой x язык, затем слой, затем все (порог min_count на метку)."""

    def __init__(self, cell: dict, layer: dict, overall: dict, min_count: int):
        self.cell, self.layer, self.overall, self.min_count = cell, layer, overall, min_count

    def resolve(self, lay: int, lang: str, y: int) -> tuple[str, np.ndarray]:
        v = self.cell.get((int(lay), str(lang), int(y)))
        if v is not None and len(v) >= self.min_count:
            return "cell", v
        v = self.layer.get((int(lay), int(y)))
        if v is not None and len(v) >= self.min_count:
            return "layer", v
        return "all", self.overall[int(y)]

    def report(self) -> list[dict]:
        out = []
        langs = sorted({k[1] for k in self.cell})
        for lay in sorted({k[0] for k in self.cell}):
            for lang in langs:
                for y in t_labels():
                    lvl, _ = self.resolve(lay, lang, y)
                    out.append({"layer": int(lay), "language": lang, "label": y, "level": lvl,
                                "n_cell": int(len(self.cell.get((lay, lang, y), ())))})
        return out


def t_labels() -> tuple[int, int, int]:
    return (-1, 0, 1)


def build_pools(layer, language, y, s, min_count: int = MIN_COUNT) -> Pools:
    layer, language, y, s = np.asarray(layer), np.asarray(language).astype(str), np.asarray(y), np.asarray(s, dtype=float)
    if not set(np.unique(y)) <= set(t_labels()):
        raise ValueError("метка вне −1, 0, +1")
    cell = {(int(a), b, int(c)): s[(layer == a) & (language == b) & (y == c)]
            for a in np.unique(layer) for b in np.unique(language) for c in t_labels()
            if ((layer == a) & (language == b) & (y == c)).any()}
    lay = {(int(a), int(c)): s[(layer == a) & (y == c)] for a in np.unique(layer) for c in t_labels()
           if ((layer == a) & (y == c)).any()}
    overall = {int(c): s[y == c] for c in t_labels()}
    return Pools(cell, lay, overall, min_count)


def save_pools(path: Path, by: dict, neutral: np.ndarray) -> None:
    """Массивы пулов без pickle: язык - строки фиксированной длины."""
    arrays = {"neutral": np.asarray(neutral, dtype=float)}
    for sc, (lay, lang, y, s) in by.items():
        arrays.update({f"{sc}_layer": np.asarray(lay, dtype=int), f"{sc}_lang": np.asarray(lang, dtype="U16"),
                       f"{sc}_y": np.asarray(y, dtype=int), f"{sc}_s": np.asarray(s, dtype=float)})
    np.savez(path, **arrays)


def load_pools(path: Path) -> tuple[dict, np.ndarray]:
    z = np.load(path)
    return ({sc: build_pools(z[f"{sc}_layer"], z[f"{sc}_lang"], z[f"{sc}_y"], z[f"{sc}_s"]) for sc in MODEL_SCENARIOS},
            z["neutral"])


def draw_labels(e: np.ndarray, neutral: np.ndarray, rng) -> np.ndarray:
    """Метка с E[y] = clip(e): P(0) = min(доля нейтральных, 1 - |e|), остальное делится так, чтобы среднее совпало."""
    e = np.clip(e, -1, 1)
    p0 = np.minimum(neutral, 1 - np.abs(e))
    pos = (1 - p0 + e) / 2
    u = rng.random(len(e))
    return np.where(u < pos, 1, np.where(u < pos + p0, 0, -1))


def draw_scores(inp: dict, idx: np.ndarray, y: np.ndarray, rng) -> np.ndarray:
    """S on-topic документов idx из распределений пула; группы слой x язык x метка."""
    pools, out = inp["pools"], np.empty(len(idx))
    key_l, key_lang = inp["layer"][idx], inp["language"][idx]
    for lay in np.unique(key_l):
        for lang in np.unique(key_lang[key_l == lay]):
            for lab in t_labels():
                m = (key_l == lay) & (key_lang == lang) & (y == lab)
                if m.any():
                    v = pools.resolve(lay, lang, lab)[1]
                    out[m] = v[rng.integers(0, len(v), int(m.sum()))]
    return out


# 3. Ряды
def deconv(key: np.ndarray, p: np.ndarray, S: np.ndarray, size: int, w: np.ndarray | None = None) -> np.ndarray:
    """Формула t.doc_series_mood; w - веса документов (равные веса каналов)."""
    if w is None:
        sp, sp2 = np.bincount(key, p, size), np.bincount(key, p * p, size)
        s1 = np.bincount(key, 1 - p, size)
        R_p = np.bincount(key, p * S, size) / sp
        R_1 = np.bincount(key, (1 - p) * S, size) / s1
    else:
        sp, sp2 = np.bincount(key, w * p, size), np.bincount(key, w * p * p, size)
        s1 = np.bincount(key, w * (1 - p), size)
        R_p = np.bincount(key, w * p * S, size) / sp
        R_1 = np.bincount(key, w * (1 - p) * S, size) / s1
    a_hat = sp2 / sp
    b_hat = (sp - sp2) / s1
    return ((1 - b_hat) * R_p - (1 - a_hat) * R_1) / (a_hat - b_hat)


def channel_weights(inp: dict, key: np.ndarray, size: int) -> np.ndarray:
    """Равный вес канала внутри слой-дня: 1 / число документов канала в этот слой-день."""
    ch, ix = np.unique(inp["channel"], return_inverse=True)
    pair = key.astype(np.int64) * len(ch) + ix
    _, inv, cnt = np.unique(pair, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def within_channel(inp: dict, S: np.ndarray) -> np.ndarray:
    """S минус среднее его канала в слое за всё окно (форма FE для суточного ряда) плюс среднее слоя."""
    code = inp["layer"].astype(np.int64) * (int(inp["channel"].max()) + 1) + inp["channel"]
    _, ix = np.unique(code, return_inverse=True)
    chan_mean = np.bincount(ix, S) / np.bincount(ix)
    lay_mean = (np.bincount(inp["layer"], S, 3) / np.bincount(inp["layer"], minlength=3))[inp["layer"]]
    return S - chan_mean[ix] + lay_mean


def doc_series(inp: dict, signal: np.ndarray, mood: np.ndarray, rng, *, sigma_mult: np.ndarray | None = None,
               weekday: np.ndarray | None = None, offset: np.ndarray | None = None, model_rng=None,
               channel_variants: bool = False) -> dict:
    """Документный ряд деконволюции: те же числа и порядок, что t.doc_series_mood (q = p, m = 1), без других рядов."""
    day, layer, p = inp["day"], inp["layer"], inp["p"]
    T = signal.shape[1]
    n = len(p)
    on = rng.random(n) < p
    on_mean = inp["mu"][layer] + signal[layer, day]
    if weekday is not None:
        on_mean = on_mean + weekday[layer, day % 7]
    sigma = inp["sigma"] if sigma_mult is None else inp["sigma"] * np.sqrt(sigma_mult)
    S = np.where(on, on_mean, mood[day]) + sigma[layer] * rng.standard_normal(n)
    if model_rng is not None:
        idx = np.flatnonzero(on)
        y = draw_labels(on_mean[idx], inp["neutral"][layer[idx]], model_rng)
        S[idx] = draw_scores(inp, idx, y, model_rng)
    if offset is not None:
        S = S + offset
    key = layer * T + day
    size = 3 * T
    out = {"main": deconv(key, p, S, size).reshape(3, T)}
    if channel_variants:
        out["equal"] = deconv(key, p, S, size, channel_weights(inp, key, size)).reshape(3, T)
        out["fe"] = deconv(key, p, within_channel(inp, S), size).reshape(3, T)
    return out


def gap_matrix(inp: dict) -> np.ndarray:
    """a - b по слой-дням (только p). / Тек p бойынша a - b."""
    p, T = inp["p"], int(inp["day"].max()) + 1
    key, size = inp["layer"] * T + inp["day"], 3 * T
    sp, sp2, s1 = np.bincount(key, p, size), np.bincount(key, p * p, size), np.bincount(key, 1 - p, size)
    return (sp2 / sp - (sp - sp2) / s1).reshape(3, T)


def apply_floor(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Слой-дни mask - как пустые: последнее значение слоя, все строки остаются (начальные дни не заполняются)."""
    out = arr.copy()
    for lay, day in zip(*np.nonzero(mask)):
        if day > 0:
            out[lay, day] = out[lay, day - 1]
    return out


# 4. Вывод
def ewc_nu(n: int) -> int:
    return int(round(0.4 * n ** (2 / 3)))


def nw_bandwidth(n: int) -> int:
    return int(1.3 * np.sqrt(n))


def nw_omega(v: np.ndarray, L: int) -> np.ndarray:
    """Долгосрочная ковариация Бартлетта: Γ0 + Σ (1 - j/(L+1)) (Γj + Γj′)."""
    n = len(v)
    om = v.T @ v / n
    for j in range(1, L + 1):
        g = v[j:].T @ v[:-j] / n
        om = om + (1 - j / (L + 1)) * (g + g.T)
    return om


def _phi(n: int, nu: int) -> np.ndarray:
    return np.sqrt(2 / n) * np.cos(np.pi * np.outer(np.arange(1, nu + 1), np.arange(n) + 0.5) / n)


def ewc_omega(v: np.ndarray, nu: int, phi: np.ndarray | None = None) -> np.ndarray:
    """Косинусная оценка: (1/ν) Σ Λj Λj′, Λj = √(2/n) Σ cos(π j (t - ½)/n) v_t."""
    lam = (_phi(len(v), nu) if phi is None else phi) @ v
    return lam.T @ lam / nu


_BANKS: dict = {}


def bank(n: int, draws: int = BANK_DRAWS) -> dict:
    """Предельные (fixed-smoothing) распределения для max|t| по K лагам: z и матрица M на единичной корреляции."""
    if (n, draws) in _BANKS:
        return _BANKS[(n, draws)]
    rng = np.random.default_rng([BANK_SEED, n])
    nu, L = ewc_nu(n), nw_bandwidth(n)
    z_e = rng.standard_normal((draws, K))
    xi = rng.standard_normal((draws, nu, K))
    M_e = np.einsum("dji,djk->dik", xi, xi) / nu
    z_n, M_n = np.empty((draws, K)), np.empty((draws, K, K))
    for d in range(draws):
        e = rng.standard_normal((n, K))
        z_n[d] = np.sqrt(n) * e.mean(axis=0)
        M_n[d] = nw_omega(e - e.mean(axis=0), L)
    out = {"EWC": (z_e, M_e), "NW": (z_n, M_n), "nu": nu, "L": L, "phi": _phi(n, nu),
           "c1": {"EWC": _scalar_cv(z_e, M_e), "NW": _scalar_cv(z_n, M_n)}}
    _BANKS[(n, draws)] = out
    return out


def _scalar_cv(z: np.ndarray, M: np.ndarray) -> dict:
    tt = np.abs(z[:, 0]) / np.sqrt(M[:, 0, 0])
    return {"95": float(np.quantile(tt, 0.95)), "90": float(np.quantile(tt, 0.90))}


def _bank_stats(pair: tuple, R: np.ndarray) -> np.ndarray:
    z, M = pair
    C = np.linalg.cholesky(R)
    zz = z @ C.T
    diag = np.einsum("ij,djk,ik->di", C, M, C)
    return np.abs(zz / np.sqrt(diag)).max(axis=1)


def bank_cv(pair: tuple, R: np.ndarray, alpha: float = ALPHA) -> float:
    return float(np.quantile(_bank_stats(pair, R), 1 - alpha))


def alt_cov(X: np.ndarray, u: np.ndarray, XtXi: np.ndarray, kind: str, bk: dict) -> np.ndarray:
    """EWC или Newey-West: XtXi (n Ω) XtXi с поправкой n/(n - k), аналогом поправки на рычаг у HC3."""
    n, k = X.shape
    v = X * u[:, None]
    om = ewc_omega(v, bk["nu"], bk["phi"]) if kind == "EWC" else nw_omega(v, bk["L"])
    return XtXi @ (n * om) @ XtXi * (n / (n - k))


def _gmax_bank(b: np.ndarray, V: np.ndarray, idx: list[int], pair: tuple) -> tuple[bool, float]:
    Vb = V[np.ix_(idx, idx)]
    d = np.sqrt(np.diag(Vb))
    tm = float(np.abs(b[idx] / d).max())
    st = _bank_stats(pair, Vb / np.outer(d, d))
    return bool(tm > float(np.quantile(st, 1 - ALPHA))), float((st >= tm).mean())


def _gmax_z(b: np.ndarray, V: np.ndarray, idx: list[int], Z: np.ndarray) -> tuple[bool, float]:
    """Как sentiment_chain._gmax: решение max|t| > maxt_cv, p - доля max|z| >= max|t| на тех же Z."""
    Vb = V[np.ix_(idx, idx)]
    d = np.sqrt(np.diag(Vb))
    tm = float(np.abs(b[idx] / d).max())
    mz = np.abs(Z @ np.linalg.cholesky(Vb / np.outer(d, d)).T).max(axis=1)
    return bool(tm > float(np.quantile(mz, 1 - ALPHA))), float((mz >= tm).mean())


def holm2(p_a: float, p_b: float) -> tuple[bool, bool]:
    lo, hi = (p_a, p_b) if p_a <= p_b else (p_b, p_a)
    first, second = lo <= ALPHA / 2, lo <= ALPHA / 2 and hi <= ALPHA
    return (first, second) if p_a <= p_b else (second, first)


def holm3(p1: float, p2: float, p3: float) -> tuple[bool, bool, bool]:
    ps = [p1, p2, p3]
    order = np.argsort(ps, kind="stable")
    out, go = [False] * 3, True
    for i, ix in enumerate(order):
        go = go and ps[ix] <= ALPHA / (3 - i)
        out[ix] = bool(go)
    return tuple(out)


def tost_pass(c: float, se: float, sesoi: float, crit90: float) -> bool:
    """90 % CI целиком внутри ±SESOI."""
    return bool(abs(c) + crit90 * se < sesoi)


def inference(series: dict, Z: np.ndarray, bk: dict, exog: np.ndarray | None = None) -> dict:
    """Одна строка S_blog и S_mass: HC3 (как chain_tests), EWC и fixed-b; C7 с SE каждого; exog - столбцы по всем T."""
    T = len(series["S_mass"])
    mats, names = [np.ones(T - K)], ["const"]
    for c in t.SERIES_ORDER:
        for j in range(1, K + 1):
            mats.append(np.asarray(series[c])[K - j:T - j])
            names.append(f"{c}_L{j}")
    if exog is not None:
        mats.append(np.asarray(exog)[K:])
    X = np.column_stack(mats)
    n, k = X.shape
    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ (X.T @ Y)
    U = Y - X @ B
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = U / (1 - h)[:, None]
    ig = [names.index(f"S_gov_L{j}") for j in range(1, K + 1)]
    ib = [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]
    blocks = {"P1": (0, ig), "P2": (1, ib), "D": (1, ig)}
    v1, v2 = np.zeros(k), np.zeros(k)
    v1[ig], v2[ib] = 1.0, 1.0
    out: dict = {"n_rows": int(n), "n_regressors": int(k), "C7_P1": float(v1 @ B[:, 0]), "C7_P2": float(v2 @ B[:, 1])}
    for inf in INFERENCES:
        if inf == "HC3":
            Vs = [XtXi @ ((X * (Ut[:, e] ** 2)[:, None]).T @ X) @ XtXi for e in (0, 1)]
            crit = {"95": float(t.stats.norm.ppf(0.975)), "90": float(t.stats.norm.ppf(0.95))}
        else:
            Vs = [alt_cov(X, U[:, e], XtXi, inf, bk) for e in (0, 1)]
            crit = bk["c1"][inf]
        row: dict = {}
        for name, (e, idx) in blocks.items():
            if inf == "HC3":
                row[name], row[f"{name}_p"] = _gmax_z(B[:, e], Vs[e], idx, Z)
            else:
                row[name], row[f"{name}_p"] = _gmax_bank(B[:, e], Vs[e], idx, bk[inf])
        row["chain"] = row["P1"] and row["P2"]
        row["p_chain"] = max(row["P1_p"], row["P2_p"])
        row["holm_chain"], row["holm_direct"] = holm2(row["p_chain"], row["D_p"])
        se1, se2 = float(np.sqrt(v1 @ Vs[0] @ v1)), float(np.sqrt(v2 @ Vs[1] @ v2))
        c1, c2 = out["C7_P1"], out["C7_P2"]
        row["se_C7_P1"], row["se_C7_P2"] = se1, se2
        row["c7_P1"], row["c7_P2"] = bool(abs(c1 / se1) > crit["95"]), bool(abs(c2 / se2) > crit["95"])
        row["c7_chain"] = row["c7_P1"] and row["c7_P2"]
        if inf == "HC3":
            p1, p2 = [float(2 * t.stats.norm.sf(abs(x))) for x in (c1 / se1, c2 / se2)]
            row["c7_holm_P1"], row["c7_holm_P2"], row["c7_holm_chain"] = holm3(p1, p2, max(p1, p2))
        row["tost_P1"] = tost_pass(c1, se1, SESOI["P1"], crit["90"])
        row["tost_P2"] = tost_pass(c2, se2, SESOI["P2"], crit["90"])
        row["hw90_P1"], row["hw90_P2"] = crit["90"] * se1, crit["90"] * se2
        out[inf] = row
    return out


def weekday_dummies(T: int) -> np.ndarray:
    """Шесть дамми дня недели; день 0 (2025-12-01) - понедельник, воскресенье - база."""
    d = np.arange(T) % 7
    return np.column_stack([(d == i).astype(float) for i in range(6)])


def step_dummy(T: int) -> np.ndarray | None:
    """Ступень с 2026-09-01 (день 274) в объединённом окне; в одном окне её нет."""
    return (np.arange(T) >= BASE_T).astype(float)[:, None] if T > BASE_T else None


# 5. Ячейки и повторение
def cells() -> list[dict]:
    out = []
    for sc in SCENARIOS:
        for cfg in CONFIG_NAMES:
            a1, b2, g, f = cm.CONFIGS[cfg]
            for s in SHAPES:
                out.append({"key": f"{cfg}_{s}_{sc}", "group": "scenario", "scenario": sc, "config": cfg, "shape": s,
                            "T": BASE_T, "A1": a1, "B2": b2, "G": g, "F": f})
    for e in SWEEP:
        for path, (a1, b2) in {"A1": (e, 0.20), "B2": (0.35, e)}.items():
            for s in SHAPES:
                out.append({"key": f"sweep_{path}_{e}_{s}", "group": "sweep", "path": path, "effect": e, "scenario": "base",
                            "config": "sweep", "shape": s, "T": BASE_T, "A1": a1, "B2": b2, "G": 0.25, "F": 0})
    for T_ in T_FEASIBLE:
        for s in SHAPES:
            a1, b2, g, f = cm.CONFIGS["N0"]
            out.append({"key": f"T{T_}_N0_{s}", "group": "T", "scenario": "base", "config": "N0", "shape": s, "T": T_,
                        "A1": a1, "B2": b2, "G": g, "F": f})
    for T_, cfgs in ((T_POOLED, ("P", "N1", "N2")), (T_NEW, ("N0", "P", "N1", "N2"))):
        for cfg in cfgs:
            a1, b2, g, f = cm.CONFIGS[cfg]
            for s in SHAPES:
                out.append({"key": f"T{T_}_{cfg}_{s}", "group": "T", "scenario": "base", "config": cfg, "shape": s, "T": T_,
                            "A1": a1, "B2": b2, "G": g, "F": f})
    return out


def part_of(all_cells: list[dict], k: int, n: int) -> list[dict]:
    if not 0 <= k < n:
        raise ValueError(f"часть {k} вне 0…{n - 1}")
    return all_cells[k::n]


def subset_days(inp: dict, T: int) -> dict:
    """Окно из первых T дней (новое окно T = 122 с составом начала записанного окна)."""
    m = inp["day"] < T
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in inp.items()}


def extend(inp: dict, T: int) -> dict:
    """Как _chain_length_mc.extend_inputs: дни 1...T-274 повторены со сдвигом 273; плюс канал и язык."""
    src = (inp["day"] >= 1) & (inp["day"] <= T - BASE_T)
    out = dict(inp)
    for k in ("day", "layer", "p", "keyword_pass", "channel", "language"):
        out[k] = np.concatenate([inp[k], inp[k][src] + 273 if k == "day" else inp[k][src]])
    return out


def inputs_for_T(inp: dict, T: int) -> dict:
    if T == BASE_T:
        return inp
    return subset_days(inp, T) if T < BASE_T else extend(inp, T)


def replicate(inp: dict, cell: dict, s: int, wk: np.ndarray | None = None, bk: dict | None = None) -> dict:
    """Одно повторение ячейки: те же потоки, что _chain_mc.replicate: DGP s, документы [s, 2], настроение [s, 5], Z s."""
    sc, T = cell["scenario"], cell["T"]
    w = t.lag_shape(cell["shape"])
    tr = dgp_ar(s, T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w, AR_RHOS.get(sc, 0.0))
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, cm.RHO, np.random.default_rng([s, 5]))
    kw: dict = {}
    if sc in GOV_M:
        kw["sigma_mult"] = np.array([GOV_M[sc], 1.0, 1.0])
    elif sc == "weekday":
        kw["weekday"] = wk
    elif sc == "channel":
        kw["offset"] = channel_offsets(inp, np.random.default_rng([s, 7]))
        kw["channel_variants"] = True
    elif sc in MODEL_SCENARIOS:
        inp = {**inp, "pools": inp["pools_by"][sc]}
        kw["model_rng"] = np.random.default_rng([s, 8])
    ds = doc_series(inp, signal, mood, np.random.default_rng([s, 2]), **kw)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, K))
    step = step_dummy(T)
    out = {}
    for name, arr in ds.items():
        out[name] = inference(t.as_series(arr), Z, bk, exog=step)
    if sc == "base" and T == BASE_T and "floor_mask" in inp:
        out["floor"] = inference(t.as_series(apply_floor(ds["main"], inp["floor_mask"])), Z, bk, exog=step)
    if sc == "weekday":
        out["dow"] = inference(t.as_series(ds["main"]), Z, bk, exog=weekday_dummies(T))
    return out


def type_sm(reps: list[dict], inf: str, test: str, c_key: str, truth: float) -> dict:
    """Среди отвержений: Type S - доля неверного знака C7; Type M - медиана |C7|/|истина|."""
    x = [r[c_key] for r in reps if r[inf][test]]
    if truth == 0:
        return {"rejections": len(x), "type_s": None, "type_m": None}
    if not x:
        return {"rejections": 0, "type_s": None, "type_m": None}
    x = np.asarray(x, dtype=float)
    return {"rejections": int(len(x)), "type_s": float(np.mean(np.sign(x) != np.sign(truth))),
            "type_m": float(np.median(np.abs(x) / abs(truth)))}


def summarize(rs: list[dict], cell: dict) -> dict:
    rates: dict = {}
    extras: dict = {}
    for name in rs[0]:
        reps = [r[name] for r in rs]
        first = reps[0]
        for inf in INFERENCES:
            row = {k: float(np.mean([r[inf][k] for r in reps])) for k in first[inf]
                   if isinstance(first[inf][k], (bool, np.bool_))}
            for k in ("hw90_P1", "hw90_P2"):
                row[f"{k}_median"] = float(np.median([r[inf][k] for r in reps]))
            rates[f"{name}/{inf}"] = row
        extras[name] = {"C7_P1": {"median": float(np.median([r["C7_P1"] for r in reps])),
                                  "sd": float(np.std([r["C7_P1"] for r in reps], ddof=1)) if len(reps) > 1 else None},
                        "C7_P2": {"median": float(np.median([r["C7_P2"] for r in reps])),
                                  "sd": float(np.std([r["C7_P2"] for r in reps], ddof=1)) if len(reps) > 1 else None},
                        "n_rows": first["n_rows"],
                        "type": {inf: {"P1": type_sm(reps, inf, "P1", "C7_P1", cell["A1"]),
                                       "P2": type_sm(reps, inf, "P2", "C7_P2", cell["B2"]),
                                       "c7_P1": type_sm(reps, inf, "c7_P1", "C7_P1", cell["A1"]),
                                       "c7_P2": type_sm(reps, inf, "c7_P2", "C7_P2", cell["B2"])} for inf in INFERENCES}}
    return {**{k: v for k, v in cell.items() if k != "key"}, "rates": rates, "extras": extras, "replications": len(rs)}


# 6. Решения
def _null_max(cs: dict, series_inf: str, scenarios: tuple[str, ...]) -> tuple[float, str]:
    best, where = -1.0, ""
    for key, c in cs.items():
        if c["scenario"] in scenarios and c["config"] in NULL_RATES and c.get("T", BASE_T) == BASE_T and series_inf in c["rates"]:
            for r in NULL_RATES[c["config"]]:
                v = c["rates"][series_inf][r]
                if v > best:
                    best, where = v, f"{key}/{r}"
    return best, where


def _power(cs: dict, series_inf: str, scenarios: tuple[str, ...]) -> float:
    """Средняя мощность цепочки в ячейке P форм L1 по указанным сценариям."""
    v = [c["rates"][series_inf]["chain"] for c in cs.values()
         if c["config"] == "P" and c["shape"] == "L1" and c["scenario"] in scenarios and series_inf in c["rates"]]
    return float(np.mean(v)) if v else 0.0


def _choose(cs: dict, options: dict[str, str], scenarios: tuple[str, ...]) -> dict:
    """Первое - размер (держат <= SIZE_MAX), затем мощность; никто не держит - наименьший максимум и ограничение."""
    maxes = {o: _null_max(cs, si, scenarios) for o, si in options.items()}
    ok = [o for o, (m, _) in maxes.items() if m <= SIZE_MAX + 1e-12]
    table = {o: {"max_size": m, "cell": w, "power_P_L1": _power(cs, options[o], scenarios)} for o, (m, w) in maxes.items()}
    if ok:
        best = max(ok, key=lambda o: table[o]["power_P_L1"])
        return {"chosen": best, "rule": "by size, then power", "limitation": None, "table": table}
    best = min(maxes, key=lambda o: maxes[o][0])
    return {"chosen": best, "rule": "fallback", "limitation": maxes[best][0], "cell": maxes[best][1], "table": table}


def decide(cs: dict) -> dict:
    """Правила записи 2026-11-01, пп. 1-4; только симуляция. Для пунктов с ошибкой модели - только максимумы."""
    if not cs:
        raise ValueError("нет ячеек")
    ar = ("base", *AR_RHOS)
    hc3_max, hc3_cell = _null_max(cs, "main/HC3", ar)
    if hc3_max <= SIZE_MAX + 1e-12:
        inf = {"chosen": "HC3", "rule": "HC3 holds", "limitation": None, "max_size": hc3_max, "cell": hc3_cell}
    else:
        inf = {**_choose(cs, {"EWC": "main/EWC", "NW": "main/NW"}, ar), "HC3_max": hc3_max, "HC3_cell": hc3_cell}
    chosen = inf["chosen"]
    wmax, wcell = _null_max(cs, f"main/{chosen}", ("weekday",))
    wd = {"max_size_without": wmax, "cell": wcell, "dummies_enter_primary": wmax > SIZE_MAX + 1e-12,
          "max_size_with": _null_max(cs, f"dow/{chosen}", ("weekday",))[0]}
    cmax, ccell = _null_max(cs, f"main/{chosen}", ("channel",))
    if cmax <= SIZE_MAX + 1e-12:
        ch = {"chosen": "main", "rule": "main holds", "limitation": None, "max_size": cmax, "cell": ccell}
    else:
        ch = {**_choose(cs, {"equal": f"equal/{chosen}", "fe": f"fe/{chosen}"}, ("channel",)), "main_max": cmax, "main_cell": ccell}
    meas = {}
    for sc in (*MODEL_SCENARIOS, *GOV_M):
        m, w = _null_max(cs, f"main/{chosen}", (sc,))
        meas[sc] = {"max_size": m, "cell": w, "holds": m <= SIZE_MAX + 1e-12}
    fl, fc = _null_max(cs, f"floor/{chosen}", ("base",))
    return {"inference": inf, "weekday": wd, "channel": ch, "measurement": meas, "size_max": SIZE_MAX,
            "floor_variant": {"max_size": fl, "cell": fc, "floor": GAP_FLOOR}}


def first_T(rates: dict, level: float) -> int | None:
    for T_ in sorted(rates):
        if rates[T_] >= level:
            return int(T_)
    return None


def mde(power: dict, level: float = 0.8) -> float | None:
    """Наименьший эффект с мощностью >= level: линейная интерполяция по развёртке."""
    es = sorted(power)
    for lo, hi in zip(es, es[1:]):
        if power[lo] < level <= power[hi]:
            return float(lo + (level - power[lo]) / (power[hi] - power[lo]) * (hi - lo))
    return float(es[0]) if es and power[es[0]] >= level else None


def guard_mismatches(got: dict, ref: dict) -> list[dict]:
    """Базовые ячейки против chain_v1.json: доли P1, P2, D, chain ряда деконволюции при HC3."""
    out = []
    for key, c in got.items():
        cfg, shape, _ = key.split("_")
        rk = f"{cfg}_{shape}_calibrated"
        if rk not in ref:
            continue
        rd = ref[rk]["series"]["deconv"]
        out += [{"cell": key, "what": w, "got": c["rates"]["main/HC3"][w], "ref": rd[w]} for w in ("P1", "P2", "D", "chain")
                if c["rates"]["main/HC3"][w] != rd[w]]
    return out


# 7. Запуск
def part_path(d: Path, cell: dict) -> Path:
    return Path(d) / "cells" / f"{cell['key']}.json"


def write_part(d: Path, cell: dict, result: dict, identity: dict, reps: int) -> None:
    p = part_path(d, cell)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"commit": identity.get("git_commit"), "code_clean": identity.get("code_clean"), "reps": reps,
                               "result": result}), encoding="utf-8")
    os.replace(tmp, p)


def read_part(d: Path, cell: dict, identity: dict, reps: int) -> dict | None:
    p = part_path(d, cell)
    if not p.is_file():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    return r["result"] if r["commit"] == identity.get("git_commit") and r["reps"] == reps and r["code_clean"] else None


def real_inputs() -> dict:
    """Входы chain_v1 (p v1, метки на 95f6f91) плюс канал и язык документа из v5 и пулы ошибки модели."""
    import _chain_length_mc as clm
    import _chain_v1_mc as cv1
    import _correction_mc as corr
    inp = cv1.v1_inputs(clm.base_inputs(clm.load_chain()))
    ids = pio.read_parquet(corr.SCORED, columns=["doc_id"])["doc_id"]
    v5 = pio.read_parquet(PROJECT_ROOT / "data" / "filtered" / "all_documents_v5.parquet",
                          columns=["doc_id", "channel_or_portal", "language"]).set_index("doc_id").loc[ids]
    inp["channel"] = pd.factorize(v5["channel_or_portal"])[0]
    inp["language"] = np.asarray(v5["language"].astype(str).to_numpy(), dtype="U16")
    if POOLS.is_file():
        inp["pools_by"], inp["neutral"] = load_pools(POOLS)
    return inp


def run_cells(inp: dict, todo: list[dict], reps: int, identity: dict, d: Path | None) -> dict:
    wk = weekday_shift(inp)
    inp = {**inp, "floor_mask": gap_matrix(inp) < GAP_FLOOR}
    done = {}
    for cell in todo:
        if d is not None and (got := read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        inp_t = inputs_for_T(inp, cell["T"])
        n = cell["T"] - K
        bk = bank(n)
        rs = [replicate(inp_t, cell, s, wk, bk) for s in range(SEED0, SEED0 + reps)]
        res = {**summarize(rs, cell), "seconds": round(time.time() - c0, 1)}
        if d is not None:
            write_part(d, cell, res, identity, reps)
        done[cell["key"]] = res
        print(f"{cell['key']}: {res['seconds']} с", flush=True)
    return done


def cmd_pools(checkout: Path) -> int:
    """S | метка только из размеченных документов: OOF xlmr_ft против автора; независимая проверка против второго."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "dev"))
    import agreement_model_check as amc
    import sentiment_run as sr
    import sentiment_select as ss
    checkout = Path(checkout).expanduser().resolve()
    oof = json.loads((checkout / "logs" / "sentiment_v1" / "oof_xlmr_ft.json").read_text(encoding="utf-8"))
    _, docs, _, _, _ = sr.build_data()
    if docs["doc_id_v3"].astype(str).tolist() != oof["doc_ids"]:
        raise ValueError("документы CV ≠ OOF")
    v5 = pio.read_parquet(PROJECT_ROOT / "data" / "filtered" / "all_documents_v5.parquet", columns=["doc_id", "actor_type", "language"]).set_index("doc_id")
    code = {lay: i for i, lay in enumerate(t.LAYER_ORDER)}
    ids = docs["doc_id_v3"].astype(str)
    s_cv = ss.s_score(np.asarray(oof["p"], dtype=float))
    y_cv = docs["y"].to_numpy(dtype=int)
    lay_cv = v5.loc[ids, "actor_type"].map(code).to_numpy()
    lang_cv = v5.loc[ids, "language"].astype(str).to_numpy()
    f, cids, _ = amc.population()
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    b_ids = [d for d, m in zip(cids, both) if m]
    scores = pio.read_parquet(checkout / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet", columns=["doc_id", "S"]).set_index("doc_id")
    s_ch = scores.loc[b_ids, "S"].to_numpy(dtype=float)
    y_ch = f["c_sent"].to_numpy(dtype=int)[both]
    lay_ch = v5.loc[b_ids, "actor_type"].map(code).to_numpy()
    lang_ch = v5.loc[b_ids, "language"].astype(str).to_numpy()
    neutral = np.array([float((y_cv[lay_cv == i] == 0).mean()) for i in range(3)])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = POOLS.with_name("pools_tmp.npz")
    save_pools(tmp, {"model_cv": (lay_cv, lang_cv, y_cv, s_cv), "model_check": (lay_ch, lang_ch, y_ch, s_ch)}, neutral)
    os.replace(tmp, POOLS)
    rep = {}
    for sc, a in (("model_cv", (lay_cv, lang_cv, y_cv, s_cv)), ("model_check", (lay_ch, lang_ch, y_ch, s_ch))):
        p = build_pools(*a)
        rows = p.report()
        rep[sc] = {"documents": int(len(a[0])), "min_count": MIN_COUNT, "levels": {lv: sum(r["level"] == lv for r in rows) for lv in ("cell", "layer", "all")},
                   "cells": rows}
    (OUT_DIR / "pools.json").write_text(json.dumps({"neutral_share_by_layer": dict(zip(t.LAYER_ORDER, neutral.tolist())), **rep}, indent=1), encoding="utf-8")
    print({sc: rep[sc]["levels"] for sc in rep})
    sd.verified("grid pools", [] if POOLS.is_file() else [f"нет {POOLS}"])
    return 0


def cmd_guard() -> int:
    import _chain_length_mc as clm
    import _chain_v1_mc as cv1
    import relevance_v0 as rv
    ref = json.loads((cv1.OUT_DIR / "chain_v1.json").read_text(encoding="utf-8"))["cells"]
    _ = clm
    cell = next(c for c in cells() if c["key"] == "N2_L1_base")
    identity = rv.run_identity()
    got = run_cells(real_inputs(), [cell], REPS, identity, OUT_DIR)
    bad = guard_mismatches(got, ref)
    print(json.dumps({"guard": cell["key"], "mismatches": bad}))
    sd.verified("grid guard", [f"расхождение {b}" for b in bad])
    return 1 if bad else 0


def cmd_run(part: str) -> int:
    import relevance_v0 as rv
    k, n = (int(x) for x in part.split("/"))
    identity = rv.run_identity()
    if not identity.get("code_clean"):
        raise SystemExit("код не закоммичен — сетка запускается чистым коммитом")
    if not POOLS.is_file():
        raise SystemExit(f"нет {POOLS}: сначала этап pools")
    run_cells(real_inputs(), part_of(cells(), k, n), REPS, identity, OUT_DIR)
    sd.verified(f"grid part {part}", [])
    return 0


def tost_table(cs: dict) -> dict:
    """Доля TOST под истинным нулём (N0): путь x форма x T; первое T с долей >= 0.5 и >= 0.8."""
    out = {}
    for path in ("P1", "P2"):
        for s in SHAPES:
            rates = {}
            for key, c in cs.items():
                if c["config"] == "N0" and c["shape"] == s and c["scenario"] == "base" and c["T"] >= BASE_T:
                    rates[c["T"]] = c["rates"]["main/HC3"][f"tost_{path}"]
            out[f"{path}_{s}"] = {"rates": {str(a): b for a, b in sorted(rates.items())}, "first_T_0.5": first_T(rates, 0.5), "first_T_0.8": first_T(rates, 0.8)}
    return out


def mde_table(cs: dict) -> dict:
    out = {}
    for path, test, cum in (("A1", "P1", "c7_P1"), ("B2", "P2", "c7_P2")):
        for s in SHAPES:
            sw = [c for c in cs.values() if c.get("group") == "sweep" and c["path"] == path and c["shape"] == s]
            out[f"{test}_{s}"] = {"maxt": mde({c["effect"]: c["rates"]["main/HC3"][test] for c in sw}),
                                  "c7": mde({c["effect"]: c["rates"]["main/HC3"][cum] for c in sw})}
    return out


def cmd_merge() -> int:
    import _chain_v1_mc as cv1
    import relevance_v0 as rv
    identity = rv.run_identity()
    all_cells = cells()
    res = {c["key"]: read_part(OUT_DIR, c, identity, REPS) for c in all_cells}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    ref = json.loads((cv1.OUT_DIR / "chain_v1.json").read_text(encoding="utf-8"))["cells"]
    base = {k: c for k, c in res.items() if c["scenario"] == "base" and c.get("group") == "scenario"}
    bad = guard_mismatches(base, ref)
    scen = {k: c for k, c in res.items() if c.get("group") == "scenario"}
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res),
           "guard": {"cells": len(base), "mismatches": bad}, "decisions": decide(scen), "tost": tost_table(res), "mde_80": mde_table(res),
           "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res}
    rv.write_summary(out, SUMMARY)
    print(json.dumps({"guard_mismatches": len(bad), "decisions": out["decisions"]["inference"]["chosen"]}))
    sd.verified("grid merge", [f"расхождений со chain_v1: {len(bad)}"] if bad else [])
    return 1 if bad else 0


def cmd_smoke(reps: int) -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    inp = real_inputs()
    picks = ["N2_L1_base", "N2_L1_ar05", "N2_L1_weekday", "N2_L1_model_cv", "N2_L1_gov_m4", "N2_L1_channel", "T396_N0_L1", "T547_N0_L1", "T122_N0_L1"]
    by = {c["key"]: c for c in cells()}
    t0 = time.time()
    out = run_cells(inp, [by[k] for k in picks], reps, identity, None)
    rate = {k: round(v["seconds"] / reps, 4) for k, v in out.items()}
    n_by = {"base": 0, "channel": 0, "model": 0, "weekday": 0, "T": 0}
    print(json.dumps({"seconds_per_replication": rate, "wall": round(time.time() - t0, 1), "_": n_by}))
    total = 0.0
    for c in cells():
        key = (c["key"] if c["key"] in rate else None)
        if key is None:
            pick = {"model_cv": "N2_L1_model_cv", "model_check": "N2_L1_model_cv", "channel": "N2_L1_channel", "weekday": "N2_L1_weekday",
                    "ar02": "N2_L1_ar05", "ar05": "N2_L1_ar05", "ar08": "N2_L1_ar05", "gov_m4": "N2_L1_gov_m4", "gov_m16": "N2_L1_gov_m4"}.get(c["scenario"], "N2_L1_base")
            if c["group"] == "T":
                pick = {122: "T122_N0_L1", 396: "T396_N0_L1", 547: "T547_N0_L1"}.get(c["T"], "T396_N0_L1")
            key = pick
        total += rate[key] * REPS
    print(json.dumps({"process_hours_total": round(total / 3600, 2)}))
    sd.verified("grid smoke", [])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Сетка поправки перед рядами")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pools")
    a.add_argument("--checkout", type=Path, required=True)
    sub.add_parser("guard")
    a = sub.add_parser("run")
    a.add_argument("--part", required=True)
    sub.add_parser("merge")
    a = sub.add_parser("smoke")
    a.add_argument("--reps", type=int, default=5)
    args = p.parse_args(argv)
    if args.cmd == "pools":
        return cmd_pools(args.checkout)
    if args.cmd == "guard":
        return cmd_guard()
    if args.cmd == "run":
        return cmd_run(args.part)
    if args.cmd == "merge":
        return cmd_merge()
    return cmd_smoke(args.reps)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
