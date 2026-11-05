from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
import integrity_manifest as im
import stage_done as sd
import parquet_io as pio

LAG_RANGE = 7
ALPHA = 0.05
SERIES_ORDER = ("S_mass", "S_gov", "S_blog")
N_Z = 5000
B_BOOT = 199
Z_SEED = 20261029
DECISION = "deconvolution"
REPORT = "main"
N_PERIODS = 274
STEP_DATE = "2026-09-01"    # первый день второго сбора: объединённое окно (запись 2026-11-01, п. 12)
# Варианты (решение 2026-10-29, (iii)+(ii)): деконволюция подмножеств - свой размер из сетки подмножеств;
# жёсткий порог - сетка его не моделировала, только описательно.
DECONV_PREFIX = "deconvolution:"
THRESHOLD_VARIANT = "hard_threshold"
SUBSET_SIZE = "own size from the subset grid (tests/_chain_subset_mc.py); the full-set grid does not cover subsets"
THRESHOLD_SIZE = "not size-controlled: the chain grid did not simulate the threshold series (descriptive only)"
FAMILY = ("chain", "D", "P1", "P2")    # семья Holm решений п. 7 (запись 2026-11-01)
DECISION_RULE = "item 7 decisions: Holm over {chain, D, P1, P2}; holm_chain and holm_direct (holm2) are kept for comparison with the grid and do not decide"
SESOI = 0.20
TOST_Z = float(stats.norm.ppf(0.95))     # 90 % CI, как в сетке
TOST_READING = ("A pass means C7 of this regression lies within ±0.20: the coefficient on the observed S scale, which measurement error attenuates, not the true effect. "
                "It is too strong on its own: it is reported next to its false-pass rate under measured error, and it does not exclude an effect at single lags.")
DOWNGRADE = "association not separable from common shocks"
D_SENTENCE = ("Because the measured blogger series is unreliable, a lead over and above it can also arise from influence through bloggers that the series does not capture; "
              "the simulated rate of this is reported.")
ITEM7_STATEMENT = {
    "chain": "Evidence consistent with the two-step path at the pre-registered level; this is temporal precedence, not proof of causation.",
    "only_P1": "Government sentiment leads blogger sentiment; no evidence for the second step.",
    "only_P2": "Blogger sentiment leads mass sentiment; the first step is not shown.",
    "nothing": "The chain was not detected. This is not evidence of absence.",
    "only_D": "The chain was not detected; government sentiment leads mass sentiment over and above blogger sentiment. This is temporal precedence, not proof of causation, and not evidence of absence of the chain. " + D_SENTENCE,
    "only_P1_and_D": "Government sentiment leads blogger sentiment and, over and above blogger sentiment, mass sentiment; no evidence for the second step. " + D_SENTENCE,
    "only_P2_and_D": "Blogger sentiment leads mass sentiment, and government sentiment leads mass sentiment over and above blogger sentiment; the first step is not shown. " + D_SENTENCE,
    "chain_and_D": "Evidence consistent with the two-step path at the pre-registered level, and government sentiment leads mass sentiment over and above blogger sentiment; this is temporal precedence, not proof of causation. " + D_SENTENCE}
SIZE_CONTROLLED = tuple(DECONV_PREFIX + v for v in ("ru_only", "no_coordinated", "no_charity", "host:blogger", "host:news",   # прогон с дамми, запись 2026-11-02
                                                    "floor", "equal_weights", "channel_fe"))                                # сетка с дамми, запись 2026-11-03
OPPOSITE_SIGNS = ("Evidence consistent with a two-step path at the pre-registered level, with opposite signs on the two steps (first step {first}, second step {second}), "
                  "implying an indirect association of {indirect}; this is temporal precedence, not proof of causation.")
SIGN_WORD = {1: "positive", -1: "negative", 0: "zero"}
OFFTOPIC_APPLIED = ("P1",)          # калибровка 6e96fec, запись 54b8554: (a) и (b) держат только на P1
OFFTOPIC_STATUS = ("applied on P1 only (54b8554): an off-topic rejection on P1 with a positive main test downgrades P1 and the chain; "
                   "on P2 the off-topic test is reported descriptively and does not downgrade, because rule (a) failed in calibration")
BG_NOTE = "Breusch–Godfrey on the residuals of the P1 and P2 equations, orders 1–7; descriptive only, no switching rule: the inference was settled on the grid"


# Функции симуляции (95f6f91) - те же операции / Симуляция функциялары
def lagged(series: dict, K: int, cols: tuple = SERIES_ORDER) -> tuple[np.ndarray, list[str]]:
    """Константа и лаги 1..K рядов cols (порядок как в se.design), строки t = K..T-1."""
    T = len(series[cols[0]])
    mats, names = [np.ones(T - K)], ["const"]
    for c in cols:
        for j in range(1, K + 1):
            mats.append(series[c][K - j:T - j])
            names.append(f"{c}_L{j}")
    return np.column_stack(mats), names


def cov_ols(X: np.ndarray, u: np.ndarray, kind: str) -> np.ndarray:
    """Ковариация МНК HC3 (как в симуляции); другие виды тесту цепочки не нужны - ValueError."""
    if kind != "HC3":
        raise ValueError(kind)
    XtXi = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Xu = X * (u / (1 - h))[:, None]
    return XtXi @ (Xu.T @ Xu) @ XtXi


def maxt_cv(V: np.ndarray, Z: np.ndarray, alpha: float = 0.05) -> float:
    """Критическое значение max|t| при H0: квантиль 1 - α max|z|, z ~ N(0, corr(V)); Z - N(0, 1), draws x q."""
    d = np.sqrt(np.diag(V))
    L = np.linalg.cholesky(V / np.outer(d, d))
    return float(np.quantile(np.abs(Z @ L.T).max(axis=1), 1 - alpha))


def pw_block_length(x: np.ndarray) -> float:
    n = len(x)
    e = x - x.mean()
    b_max = np.ceil(min(3 * np.sqrt(n), n / 3))
    kn = max(5, int(np.log10(n)))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    cv = 2 * np.sqrt(np.log10(n) / n)
    acv = np.zeros(m_max + 1)
    opt = None
    small = np.zeros(m_max + 1, dtype=bool)
    for i in range(m_max + 1):
        acv[i] = e[i:] @ e[:n - i] / n
        small[i] = abs(acv[i] / acv[0]) < cv
        if i >= kn and opt is None and small[i - kn + 1:i + 1].all():
            opt = i - kn
    M = min(2 * max(opt, 1), m_max) if opt is not None else m_max
    k = np.arange(1, M + 1)
    lam = np.where(k / M <= 0.5, 1.0, 2 * (1 - k / M))
    G = 2 * np.sum(lam * k * acv[1:M + 1])
    g0 = acv[0] + 2 * np.sum(lam * acv[1:M + 1])
    b = (2 * G ** 2 / (4 / 3 * g0 ** 2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(b, b_max))


def cbb_index(n: int, b: int, rng) -> np.ndarray:
    """
    Индексы кругового блочного бутстрэпа: ряд замкнут в круг, блоки длины b подряд (по модулю n), старты
    равновероятны в 0..n-1 - к нему прямо применяется правило длины блока Politis-White (константа D_CB).
    """
    starts = rng.integers(0, n, size=-(-n // b))
    return ((starts[:, None] + np.arange(b)[None, :]) % n).ravel()[:n]


def _gmax(b: np.ndarray, V: np.ndarray, idx: list[int], Z: np.ndarray, alpha: float) -> tuple[bool, float, float]:
    """gmax по блоку idx: решение max|t| > maxt_cv (как выбранный тест), p - доля max|z| >= max|t| на тех же Z."""
    Vb = V[np.ix_(idx, idx)]
    d = np.sqrt(np.diag(Vb))
    tm = float(np.abs(b[idx] / d).max())
    mz = np.abs(Z @ np.linalg.cholesky(Vb / np.outer(d, d)).T).max(axis=1)
    return bool(tm > maxt_cv(Vb, Z, alpha)), float((mz >= tm).mean()), tm


def holm2(p_a: float, p_b: float, alpha: float = ALPHA) -> tuple[bool, bool]:
    """Holm для двух гипотез: меньшее p против α/2; если отвергнута - большее против α. Равные p - по порядку."""
    if not all(np.isfinite([p_a, p_b])) or not (0 <= p_a <= 1 and 0 <= p_b <= 1):
        raise ValueError(f"p вне [0, 1] или пусто: {p_a}, {p_b}")
    (p_lo, i_lo), (p_hi, i_hi) = sorted([(p_a, 0), (p_b, 1)])
    rej = [False, False]
    if p_lo <= alpha / 2:
        rej[i_lo] = True
        rej[i_hi] = p_hi <= alpha
    return rej[0], rej[1]


def chain_tests(series: dict, Z: np.ndarray, K: int = LAG_RANGE, alpha: float = ALPHA, B: int = 0,
                boot_rng=None, exog: np.ndarray | None = None) -> dict:
    """
    Строки S_blog и S_mass VAR(K), МНК по уравнениям на общих регрессорах (константа и лаги 1..K S_mass,
    S_gov, S_blog), HC3:
    """
    T = len(series["S_mass"])
    E = np.empty((T, 0)) if exog is None else np.asarray(exog, dtype=float)
    if E.shape[0] != T:
        raise ValueError(f"exog: {E.shape[0]} строк при T = {T}")
    n, k = T - K, 1 + len(SERIES_ORDER) * K + E.shape[1]
    if n <= k:
        raise ValueError(f"строк {max(n, 0)} при {k} регрессорах")
    X, names = lagged(series, K)
    X = np.column_stack([X, E[K:]])
    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("ряды с пустыми или бесконечными значениями")
    XtXi = np.linalg.inv(X.T @ X)
    Bc = XtXi @ (X.T @ Y)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = (Y - X @ Bc) / (1 - h)[:, None]

    def sandwich(a: int, b: int) -> np.ndarray:
        return XtXi @ ((X * (Ut[:, a] * Ut[:, b])[:, None]).T @ X) @ XtXi

    Vb, Vm, Cbm = sandwich(0, 0), sandwich(1, 1), sandwich(0, 1)
    ig = [names.index(f"S_gov_L{j}") for j in range(1, K + 1)]
    ib = [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]
    out: dict = {"n_rows": int(n)}
    for key, (b, V, idx) in {"P1": (Bc[:, 0], Vb, ig), "P2": (Bc[:, 1], Vm, ib), "D": (Bc[:, 1], Vm, ig)}.items():
        out[key], out[f"{key}_p"], out[f"{key}_maxt"] = _gmax(b, V, idx, Z, alpha)
    Xn, nn = lagged(series, K, ("S_gov", "S_blog"))
    Xn = np.column_stack([Xn, E[K:]])
    bn = np.linalg.lstsq(Xn, Y[:, 0], rcond=None)[0]
    out["P1nc"], out["P1nc_p"], out["P1nc_maxt"] = _gmax(bn, cov_ols(Xn, Y[:, 0] - Xn @ bn, "HC3"),
                                                       [nn.index(f"S_gov_L{j}") for j in range(1, K + 1)], Z, alpha)
    out["chain"] = out["P1"] and out["P2"]
    out["p_chain"] = max(out["P1_p"], out["P2_p"])
    out["holm_chain"], out["holm_direct"] = holm2(out["p_chain"], out["D_p"], alpha)
    v1, v2 = np.zeros(k), np.zeros(k)
    v1[ig], v2[ib] = 1.0, 1.0
    c1, c2 = float(v1 @ Bc[:, 0]), float(v2 @ Bc[:, 1])
    var = c2 ** 2 * (v1 @ Vb @ v1) + c1 ** 2 * (v2 @ Vm @ v2) + 2 * c1 * c2 * (v1 @ Cbm @ v2)
    out.update({"C7_P1": c1, "C7_P2": c2, "theta": c1 * c2, "z_delta": c1 * c2 / math.sqrt(var)})
    out["delta_reject"] = bool(abs(out["z_delta"]) > stats.norm.ppf(1 - alpha / 2))
    if B > 0:
        blen = max(1, int(np.ceil(max(pw_block_length(np.asarray(series[c], dtype=float)) for c in SERIES_ORDER))))
        draws = np.empty(B)
        for i in range(B):
            ix = cbb_index(n, blen, boot_rng)
            bb = np.linalg.lstsq(X[ix], Y[ix], rcond=None)[0]
            draws[i] = bb[ig, 0].sum() * bb[ib, 1].sum()
        lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
        out.update({"block_length": blen, "boot_lo": float(lo), "boot_hi": float(hi),
                    "boot_reject": bool(not lo <= 0 <= hi)})
    return out


# Реальные ряды
def holm(ps: dict, alpha: float = ALPHA) -> dict:
    vals = list(ps.values())
    if not vals or not all(np.isfinite(vals)) or not all(0 <= v <= 1 for v in vals):
        raise ValueError(f"p вне [0, 1], пусто или нет гипотез: {ps}")
    m = len(ps)
    out = dict.fromkeys(ps, False)
    for i, (p, name) in enumerate(sorted((p, name) for name, p in ps.items())):
        if p > alpha / (m - i):
            break
        out[name] = True
    return out


def family_decisions(res: dict, alpha: float = ALPHA) -> dict:
    rej = holm({"chain": res["p_chain"], "D": res["D_p"], "P1": res["P1_p"], "P2": res["P2_p"]}, alpha)
    return {"holm4_chain": rej["chain"], "holm4_direct": rej["D"], "holm4_P1": rej["P1"], "holm4_P2": rej["P2"], "item7_outcome": item7_outcome(rej)}


def item7_outcome(rej: dict) -> str:
    """Восемь исходов: пути x D. С отвергнутым D исход не бывает «nothing»."""
    name = "chain" if rej["chain"] else "only_P1" if rej["P1"] else "only_P2" if rej["P2"] else None
    if name is None:
        return "only_D" if rej["D"] else "nothing"
    return name + "_and_D" if rej["D"] else name


def _empty_exog(series: dict, exog) -> np.ndarray:
    return np.empty((len(series["S_mass"]), 0)) if exog is None else np.asarray(exog, dtype=float)


def path_details(series: dict, exog=None, K: int = LAG_RANGE) -> dict:
    E = _empty_exog(series, exog)
    X, names = lagged(series, K)
    X = np.column_stack([X, E[K:]])
    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ (X.T @ Y)
    U = Y - X @ B
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = U / (1 - h)[:, None]
    out: dict = {}
    for path, e, lead in (("P1", 0, "S_gov"), ("P2", 1, "S_blog")):
        V = XtXi @ ((X * (Ut[:, e] ** 2)[:, None]).T @ X) @ XtXi
        idx = [names.index(f"{lead}_L{j}") for j in range(1, K + 1)]
        v = np.zeros(X.shape[1])
        v[idx] = 1.0
        c, se = float(v @ B[:, e]), float(np.sqrt(v @ V @ v))
        tv = B[idx, e] / np.sqrt(np.diag(V)[idx])
        at = int(np.argmax(np.abs(tv)))
        out.update({f"C7_{path}": c, f"se_C7_{path}": se, f"hw90_{path}": TOST_Z * se, f"tost_{path}": bool(abs(c) + TOST_Z * se < SESOI),
                    f"max_lag_{path}": at + 1, f"sign_max_lag_{path}": int(np.sign(tv[at])), f"sign_C7_{path}": int(np.sign(c)),
                    f"sign_conflict_{path}": bool(np.sign(tv[at]) != np.sign(c))})
    indirect = out["sign_C7_P1"] * out["sign_C7_P2"]
    out.update({"indirect_sign": indirect, "opposite_signs": indirect < 0, "tost_reading": TOST_READING})
    return out


def lead_design(series: dict, y_name: str, lead: str, E: np.ndarray, K: int = LAG_RANGE) -> tuple[np.ndarray, np.ndarray, list[str]]:
    T = len(series["S_mass"])
    if T - 2 * K <= 1 + 4 * K + E.shape[1]:
        raise ValueError(f"T = {T}: строк меньше регрессоров")
    X, names = lagged(series, K)
    X = X[:T - 2 * K]
    leads = [np.asarray(series[lead])[K + j:T - K + j] for j in range(1, K + 1)]
    ex = E[K:T - K]
    return (np.column_stack([X, ex, *leads]), np.asarray(series[y_name])[K:T - K],
            names + [f"exog_{i}" for i in range(E.shape[1])] + [f"lead_{lead}_{j}" for j in range(1, K + 1)])


def lead_tests(series: dict, Z: np.ndarray, E: np.ndarray, K: int = LAG_RANGE, alpha: float = ALPHA) -> dict:
    out: dict = {}
    for path, y_name, lead in (("P1", "S_blog", "S_gov"), ("P2", "S_mass", "S_blog"), ("D", "S_mass", "S_gov")):
        X, y, names = lead_design(series, y_name, lead, E, K)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        V = cov_ols(X, y - X @ b, "HC3")
        idx = [names.index(f"lead_{lead}_{j}") for j in range(1, K + 1)]
        rej, p, tm = _gmax(b, V, idx, Z, alpha)
        Xl, nl = lagged(series, K)
        Xl = np.column_stack([Xl, E[K:]])
        yl = np.asarray(series[y_name])[K:]
        bl = np.linalg.lstsq(Xl, yl, rcond=None)[0]
        Vl = cov_ols(Xl, yl - Xl @ bl, "HC3")
        il = [nl.index(f"{lead}_L{j}") for j in range(1, K + 1)]
        cv = maxt_cv(Vl[np.ix_(il, il)], Z, alpha)
        out.update({f"lead_{path}": rej, f"lead_{path}_p": p, f"lead_{path}_maxt": tm, f"lag_cv_{path}": cv, f"lead_{path}_lagcv": bool(tm > cv)})
    out["n_lead_rows"] = len(y)
    return out


def downgraded(res: dict) -> list[str]:
    out = []
    for path in ("P1", "P2"):
        if res["holm4_" + path] and res["lead_" + path]:
            out.append(path)
    if res["holm4_chain"] and (res["lead_P1"] or res["lead_P2"]):
        out.append("chain")
    if res["holm4_direct"] and res["lead_D"]:
        out.append("D")
    return out


def reverse_directions(series: dict, Z: np.ndarray, E: np.ndarray, K: int = LAG_RANGE, alpha: float = ALPHA) -> dict:
    """Обратные направления, только описательно: без решения (вне всех семей, 8677fe7)."""
    out = {}
    X, names = lagged(series, K)
    X = np.column_stack([X, E[K:]])
    for key, y_name, lag in (("blog_to_gov", "S_gov", "S_blog"), ("mass_to_blog", "S_blog", "S_mass")):
        y = np.asarray(series[y_name])[K:]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        _, p, tm = _gmax(b, cov_ols(X, y - X @ b, "HC3"), [names.index(f"{lag}_L{j}") for j in range(1, K + 1)], Z, alpha)
        out[key] = {"maxt": tm, "p": p}
    return out


def sign_statement(outcome: str, det: dict) -> str | None:
    if outcome not in ("chain", "chain_and_D"):
        return None
    if det["sign_conflict_P1"] or det["sign_conflict_P2"]:
        w = SIGN_WORD
        return ("Signs by path; no sign of the indirect association is stated: "
                f"first step: C7 {w[det['sign_C7_P1']]}, at lag {det['max_lag_P1']} {w[det['sign_max_lag_P1']]}; "
                f"second step: C7 {w[det['sign_C7_P2']]}, at lag {det['max_lag_P2']} {w[det['sign_max_lag_P2']]}.")
    if det["opposite_signs"]:
        return OPPOSITE_SIGNS.format(first=SIGN_WORD[det["sign_C7_P1"]], second=SIGN_WORD[det["sign_C7_P2"]], indirect=SIGN_WORD[det["indirect_sign"]])
    return None


def breusch_godfrey(series: dict, exog=None, K: int = LAG_RANGE) -> dict:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey
    E = _empty_exog(series, exog)
    X, _ = lagged(series, K)
    X = np.column_stack([X, E[K:]])
    out: dict = {"note": BG_NOTE}
    for path, name in (("P1", "S_blog"), ("P2", "S_mass")):
        fit = sm.OLS(np.asarray(series[name][K:], dtype=float), X).fit()
        rows = []
        for k in range(1, LAG_RANGE + 1):
            lm, p = acorr_breusch_godfrey(fit, nlags=k)[:2]
            rows.append({"order": k, "lm": float(lm), "p": float(p)})
        out[path] = rows
    return out


def offtopic_adds(fam: dict, off: dict) -> list[str]:
    return [path for path in OFFTOPIC_APPLIED if fam["holm4_" + path] and off[path]]


def offtopic_result(off: dict, fam: dict) -> dict:
    """Понижение по правилу (путь и цепочка с ним, как у плацебо); P2 - описательно, с p."""
    adds = offtopic_adds(fam, off) if fam else []
    return {"adds": adds, "downgraded": adds + (["chain"] if adds and fam.get("holm4_chain") else []),
            "descriptive": {"P2": {"rejected": bool(off["P2"]), "p": off["P2_p"], "applied": False}}}


def offtopic_test(frame, fam: dict) -> dict:
    if frame is None:
        return {"defined": False, "reason": "no off_topic series", "status": OFFTOPIC_STATUS, "adds": [], "downgraded": [], "descriptive": {}}
    series = {c: frame[c].to_numpy(dtype=float) for c in SERIES_ORDER}
    Z = np.random.default_rng(Z_SEED).standard_normal((N_Z, LAG_RANGE))
    try:
        res = chain_tests(series, Z, exog=calendar_exog(frame_periods(frame)))
    except ValueError as exc:
        return {"defined": False, "reason": str(exc), "status": OFFTOPIC_STATUS, "adds": [], "downgraded": [], "descriptive": {}}
    out = {"defined": True, "P1": res["P1"], "P2": res["P2"], "P1_p": res["P1_p"], "P2_p": res["P2_p"], "status": OFFTOPIC_STATUS}
    return {**out, **offtopic_result(out, fam)}


def report_details(res: dict, series: dict, Z: np.ndarray, exog=None) -> dict:
    E = _empty_exog(series, exog)
    fam = family_decisions(res)
    leads = lead_tests(series, Z, E)
    det = path_details(series, exog)
    return {**det, **leads, "downgraded": downgraded({**fam, **leads}), "reverse": reverse_directions(series, Z, E),
            "item7_statement": ITEM7_STATEMENT[fam["item7_outcome"]], "sign_statement": sign_statement(fam["item7_outcome"], det),
            "breusch_godfrey": breusch_godfrey(series, exog)}


def variants_disagree(primary: dict, variants: dict) -> dict:
    out: dict = {"fragile": False, "checked": 0, "disagreeing": [], "undefined": [], "missing": []}
    for name in SIZE_CONTROLLED:
        rec = variants.get(name)
        if rec is None:
            out["missing"].append(name)
            continue
        if not rec.get("defined"):
            out["undefined"].append(name)
            continue
        out["checked"] += 1
        why = []
        if rec["item7_outcome"] != primary["item7_outcome"]:
            why.append(f"item 7 outcome {rec['item7_outcome']}")
        for w in ("C7_P1", "C7_P2"):
            if np.sign(rec[w]) != np.sign(primary[w]):
                why.append(f"sign of {w}")
        if why:
            out["disagreeing"].append({"variant": name, "why": why})
    out["fragile"] = bool(out["disagreeing"])
    return out


def calendar_exog(periods) -> np.ndarray:
    days = pd.PeriodIndex(periods, freq="D")
    wd = days.dayofweek
    cols = [(wd == i).astype(float) for i in range(6)]
    step = pd.Period(STEP_DATE, "D")
    if days.min() < step <= days.max():
        after = days >= step
        cols.append(np.asarray(after, dtype=float))
    return np.column_stack(cols)


def frame_periods(frame: pd.DataFrame):
    """Даты рамки: колонка period или индекс периодов."""
    if "period" in frame.columns:
        return frame["period"].astype(str).tolist()
    if isinstance(frame.index, pd.PeriodIndex):
        return frame.index
    raise ValueError("нет дат: колонки period и индекса периодов")


def run_chain(frame: pd.DataFrame, *, boot: bool, dummies: bool = True) -> dict:
    """chain_tests на рамке рядов (колонки S_gov, S_blog, S_mass): Z из Z_SEED, CBB (если boot) из [Z_SEED, 4]."""
    missing = [c for c in SERIES_ORDER if c not in frame.columns]
    if missing:
        raise ValueError(f"нет рядов {missing}")
    series = {c: frame[c].to_numpy(dtype=float) for c in SERIES_ORDER}
    Z = np.random.default_rng(Z_SEED).standard_normal((N_Z, LAG_RANGE))
    exog = calendar_exog(frame_periods(frame)) if dummies else None
    res = chain_tests(series, Z, B=B_BOOT if boot else 0, boot_rng=np.random.default_rng([Z_SEED, 4]), exog=exog)
    return {**res, **family_decisions(res), **report_details(res, series, Z, exog), "n_regressors": 1 + len(SERIES_ORDER) * LAG_RANGE + (0 if exog is None else exog.shape[1])}


def read_series(path: Path) -> pd.DataFrame:
    """Файл ряда команды сборки рядов: колонка period и N_PERIODS суток окна анализа подряд."""
    fr = pio.read_parquet(path)
    periods = fr["period"].astype(str).tolist() if "period" in fr.columns else []
    if (len(periods) != N_PERIODS or periods[0] != cfg.ANALYSIS_START_LOCAL_DAY
            or periods[-1] != cfg.ANALYSIS_END_LOCAL_DAY):
        raise ValueError(f"{Path(path).name}: не {N_PERIODS} суток окна {cfg.ANALYSIS_START_LOCAL_DAY}…{cfg.ANALYSIS_END_LOCAL_DAY}")
    return fr


def run_variant(path: Path, *, boot: bool) -> dict:
    """Тест цепочки на ряде варианта; не 274 суток, пустые или бесконечные значения - «не определён» с причиной."""
    try:
        frame = read_series(path)
    except ValueError as exc:
        return {"defined": False, "reason": str(exc)}
    bad = {c: int((~np.isfinite(frame[c].to_numpy(dtype=float))).sum()) for c in SERIES_ORDER if c in frame.columns}
    if any(bad.values()):
        return {"defined": False, "reason": f"NaN or inf values in {bad} periods: the chain test is not defined"}
    try:
        return {"defined": True, "reason": None, **run_chain(frame, boot=boot)}
    except ValueError as exc:
        return {"defined": False, "reason": str(exc)}


def run_variants(series_dir: Path) -> dict:
    summ_path = Path(series_dir) / "series_summary.json"
    if not summ_path.exists():
        raise ValueError(f"нет {summ_path.name}: варианты и их вырожденность берутся из сводки сборки")
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    diag = summ.get("deconvolution_diagnostics", {})
    out = {}
    for name, rec in summ["variants"].items():
        if name.startswith(DECONV_PREFIX):
            if name not in diag:
                raise ValueError(f"{name}: нет диагностики вырожденности в сводке")
            kind, boot, size, degenerate = "deconvolution", True, SUBSET_SIZE, diag[name]["degenerate"]
        elif name == THRESHOLD_VARIANT:
            kind, boot, size, degenerate = "threshold", False, THRESHOLD_SIZE, None
        else:
            continue
        path = Path(series_dir) / rec["file"]
        out[name] = {"file": rec["file"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "series": kind,
                     "size": size, "degenerate": degenerate, **run_variant(path, boot=boot)}
    return out


def run(series_dir: Path, out: Path, *, variants: bool = False) -> dict:
    """Решения по ряду деконволюции (с CBB), основной ряд - для отчёта; variants - и варианты; сводка JSON."""
    import relevance_v0 as rv
    identity = rv.run_identity()
    frames, inputs = {}, {}
    for name in (DECISION, REPORT):
        path = Path(series_dir) / f"{name}.parquet"
        inputs[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        frames[name] = read_series(path)
    res = {DECISION: run_chain(frames[DECISION], boot=True), REPORT: run_chain(frames[REPORT], boot=False)}
    periods = frames[DECISION]["period"].astype(str)
    summary = {"run_identity": identity, "decision_rule": DECISION_RULE, "decision_series": DECISION, "report_series": REPORT,
               "seeds": {"z": Z_SEED, "boot": [Z_SEED, 4]}, "n_z": N_Z, "b_boot": B_BOOT, "lags": LAG_RANGE,
               "alpha": ALPHA, "periods": [periods.iloc[0], periods.iloc[-1]], "inputs": inputs,
               "without_dummies": {DECISION: run_chain(frames[DECISION], boot=True, dummies=False)},
               "sanity": {"periods": int(len(periods)), "rows_per_regression": res[DECISION]["n_rows"],
                          "regressors": res[DECISION]["n_regressors"],
                          "nonfinite_series": "0 (chain_tests refuses NaN/inf)"}, **res}
    off = Path(series_dir) / "off_topic.parquet"
    summary["offtopic"] = offtopic_test(read_series(off) if off.exists() else None, res[DECISION])
    summary["downgraded_placebo_or_offtopic"] = sorted(set(res[DECISION]["downgraded"]) | set(summary["offtopic"].get("downgraded", [])))
    if variants:
        summary["variants"] = run_variants(series_dir)
        summary["variants_disagree"] = variants_disagree(res[DECISION], summary["variants"])
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Тест цепочки на реальных рядах (функция симуляции 95f6f91)")
    p.add_argument("--series-dir", type=Path, required=True, help="каталог deconvolution.parquet и main.parquet")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", action="store_true",
                   help="и варианты: deconvolution:<вариант> и hard_threshold (описательно); нужна series_summary.json")
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.out, variants=a.variants)
    d = s[DECISION]
    print(f"сводка: {a.out}; исход п. 7 {d.get('item7_outcome')}; цепочка {d['chain']} (p {d['p_chain']:.4f}), P1 {d['P1']}, P2 {d['P2']}, D {d['D']}; "
          f"строк {d['n_rows']}", flush=True)
    if a.variants:
        print(f"вариантов {len(s['variants'])}, тест не определён: "
              f"{sorted(k for k, v in s['variants'].items() if not v['defined'])}", flush=True)
    sd.verified("chain", [] if a.out.is_file() and DECISION in json.loads(a.out.read_text(encoding="utf-8"))
                else [f"нет решения в {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
