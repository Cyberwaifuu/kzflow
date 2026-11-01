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
    outcome = "chain" if rej["chain"] else "only_P1" if rej["P1"] else "only_P2" if rej["P2"] else "nothing"
    return {"holm4_chain": rej["chain"], "holm4_direct": rej["D"], "holm4_P1": rej["P1"], "holm4_P2": rej["P2"], "item7_outcome": outcome}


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
    return {**res, **family_decisions(res), "n_regressors": 1 + len(SERIES_ORDER) * LAG_RANGE + (0 if exog is None else exog.shape[1])}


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
    if variants:
        summary["variants"] = run_variants(series_dir)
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
