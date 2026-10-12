from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

SERIES: tuple[str, ...] = ("S_gov", "S_blog", "S_mass")
ALPHA: float = 0.05
DOW: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MIN_OBS: int = 10


@dataclass(frozen=True)
class Event:
    """Событийная dummy: 1 с first по last включительно (YYYY-MM-DD)."""
    name: str
    first: str
    last: str


@dataclass(frozen=True)
class Equation:
    """y = dep; own_lags - лаги 1..own_lags самого ряда; lags - ряд -> его лаги (>= 1)."""
    dep: str
    own_lags: int = 1
    lags: dict[str, tuple[int, ...]] = field(default_factory=dict)


# 1. Окно наблюдений
def window(frame: pd.DataFrame, cols: list[str] | tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    """Колонки cols без краевых пустых периодов; пустой период внутри, разрыв календаря -> отказ."""
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"нет колонок: {missing}")
    idx = frame.index
    if not isinstance(idx, pd.PeriodIndex):
        raise ValueError(f"индекс должен быть PeriodIndex, а не {type(idx).__name__}")
    if len(idx) and not idx.equals(pd.period_range(idx[0], idx[-1], freq=idx.freq)):
        raise ValueError("календарь с разрывами или не по порядку")
    w = frame[list(cols)].astype(float)
    full = w.notna().all(axis=1).to_numpy()
    if not full.any():
        raise ValueError(f"нет ни одного периода, где заполнены все {list(cols)}")
    first, last = int(np.argmax(full)), len(full) - 1 - int(np.argmax(full[::-1]))
    inner = int((~full[first:last + 1]).sum())
    if inner:
        raise ValueError(f"пустых периодов внутри окна: {inner} — как их учитывать, решает спецификация")
    out = w.iloc[first:last + 1]
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("нечисловые значения (inf)")
    return out, {"periods_in": len(w), "trimmed_head": first, "trimmed_tail": len(full) - 1 - last}


def nw_maxlags(n: int) -> int:
    """Правило Newey-West (1994): ⌊4*(n/100)^(2/9)⌋."""
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


# 2. Матрица регрессоров / Регрессорлар матрицасы
def _check_equation(eq: Equation) -> None:
    if not isinstance(eq.own_lags, int) or eq.own_lags < 0:
        raise ValueError(f"own_lags должно быть целым ≥ 0: {eq.own_lags!r}")
    if eq.dep in eq.lags:
        raise ValueError(f"{eq.dep}: собственные лаги задаются own_lags, не в lags")
    for x, ks in eq.lags.items():
        if not ks:
            raise ValueError(f"{x}: пустой список лагов")
        if any((not isinstance(k, int)) or k < 1 for k in ks):
            raise ValueError(f"{x}: лаги должны быть целыми ≥ 1 (без лага 0): {ks}")
        if len(set(ks)) != len(ks):
            raise ValueError(f"{x}: повтор лага {ks}")


def _check_events(events: tuple[Event, ...] | list[Event]) -> None:
    names = [e.name for e in events]
    if len(set(names)) != len(names):
        raise ValueError(f"повтор имени события: {names}")
    for e in events:
        if pd.Period(e.first, "D") > pd.Period(e.last, "D"):
            raise ValueError(f"событие {e.name}: first позже last")


def design(frame: pd.DataFrame, eq: Equation, *, dow: bool = False, events: tuple[Event, ...] = (),
           hold: int | None = None) -> tuple[pd.Series, pd.DataFrame, dict]:
    """y и X уравнения eq на окне; первые hold периодов (по умолчанию - наибольший лаг) отбрасываются."""
    _check_equation(eq)
    _check_events(events)
    w, info = window(frame, [eq.dep, *eq.lags])
    max_lag = max([eq.own_lags, *[max(ks) for ks in eq.lags.values()]])
    hold = max_lag if hold is None else hold
    if hold < max_lag:
        raise ValueError(f"hold {hold} меньше наибольшего лага {max_lag}")
    cols: dict[str, pd.Series] = {"const": pd.Series(1.0, index=w.index)}
    for j in range(1, eq.own_lags + 1):
        cols[f"{eq.dep}_L{j}"] = w[eq.dep].shift(j)
    for x, ks in eq.lags.items():
        for k in sorted(ks):
            cols[f"{x}_L{k}"] = w[x].shift(k)
    if dow:
        if w.index.freqstr != "D":
            raise ValueError(f"дни недели только для суточного ряда, а не {w.index.freqstr}")
        wd = np.asarray(w.index.dayofweek)
        for d in range(1, 7):
            cols[f"dow_{DOW[d]}"] = pd.Series((wd == d).astype(float), index=w.index)
    for e in events:
        if w.index.freqstr != "D":
            raise ValueError(f"событийные dummy только для суточного ряда, а не {w.index.freqstr}")
        inside = (w.index >= pd.Period(e.first, "D")) & (w.index <= pd.Period(e.last, "D"))
        cols[f"event_{e.name}"] = pd.Series(inside.astype(float), index=w.index)
    X = pd.DataFrame(cols).iloc[hold:]
    y = w[eq.dep].iloc[hold:]
    n, k = X.shape
    if n < MIN_OBS or n <= k:
        raise ValueError(f"наблюдений {n} при {k} параметрах — мало")
    for e in events:
        if X[f"event_{e.name}"].sum() == 0:
            raise ValueError(f"событие {e.name} не попадает в выборку оценивания")
    if np.linalg.matrix_rank(X.to_numpy()) < k:
        raise ValueError("регрессоры линейно зависимы (например, событие на всю выборку или постоянный ряд)")
    info = {**info, "hold": hold, "first": str(X.index[0]), "last": str(X.index[-1])}
    return y, X, info


def info_criteria(ssr: float, n: int, k: int) -> dict:
    """AIC, BIC, HQIC гауссовой регрессии по SSR; k - все параметры, включая константу."""
    llf = -n / 2 * (math.log(2 * math.pi) + math.log(ssr / n) + 1)
    return {"llf": llf, "aic": -2 * llf + 2 * k, "bic": -2 * llf + k * math.log(n),
            "hqic": -2 * llf + 2 * k * math.log(math.log(n))}


# 3. Оценивание
def ljung_box(resid: np.ndarray, lags: tuple[int, ...]) -> dict:
    """Ljung-Box по остаткам на лагах lags (model_df = 0)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    r = np.asarray(resid, dtype=float)
    if any(m < 1 or m >= len(r) for m in lags):
        raise ValueError(f"лаги Ljung–Box {lags} вне 1..{len(r) - 1}")
    lb = acorr_ljungbox(r, lags=list(lags))
    return {str(m): {"Q": float(lb.loc[m, "lb_stat"]), "p": float(lb.loc[m, "lb_pvalue"])} for m in lags}


def fit(frame: pd.DataFrame, eq: Equation, *, dow: bool = False, events: tuple[Event, ...] = (),
        hac_maxlags: int | None = None, lb_lags: tuple[int, ...] = (7, 14), hold: int | None = None) -> dict:
    """OLS уравнения eq, ошибки Newey-West HAC; коэффициенты, IC, Ljung-Box остатков."""
    from statsmodels.regression.linear_model import OLS
    y, X, info = design(frame, eq, dow=dow, events=events, hold=hold)
    n, k = X.shape
    m = nw_maxlags(n) if hac_maxlags is None else hac_maxlags
    if not isinstance(m, int) or m < 0:
        raise ValueError(f"hac_maxlags должно быть целым ≥ 0: {m!r}")
    res = OLS(y.to_numpy(), X.to_numpy()).fit(cov_type="HAC", cov_kwds={"maxlags": m, "use_correction": True})
    ci = np.asarray(res.conf_int(ALPHA))
    coef = {name: {"coef": float(res.params[i]), "se": float(res.bse[i]), "z": float(res.tvalues[i]),
                   "p": float(res.pvalues[i]), "ci_low": float(ci[i, 0]), "ci_high": float(ci[i, 1])}
            for i, name in enumerate(X.columns)}
    ssr = float(np.sum(res.resid ** 2))
    return {"dep": eq.dep, "own_lags": eq.own_lags, "lags": {x: list(ks) for x, ks in eq.lags.items()},
            "dow": dow, "events": [e.__dict__ for e in events], "sample": info, "n_obs": n, "n_params": k,
            "cov": {"type": "HAC", "kernel": "bartlett", "maxlags": m, "small_sample_correction": True,
                    "inference": "normal"},
            "coef": coef, "r2": float(res.rsquared), "ssr": ssr, **info_criteria(ssr, n, k),
            "ljung_box": ljung_box(res.resid, lb_lags)}


def select_orders(frame: pd.DataFrame, dep: str, regressors: tuple[str, ...], *, own_lags: int = 1,
                  max_order: int = 7, dow: bool = False, events: tuple[Event, ...] = ()) -> dict:
    """Сетка ARDL-порядков q_x ∈ 1..max_order (лаги 1..q_x) на общей выборке; выбор по AIC, BIC, HQIC."""
    if not isinstance(max_order, int) or max_order < 1:
        raise ValueError(f"max_order должно быть целым ≥ 1: {max_order!r}")
    if not regressors:
        raise ValueError("нет регрессоров для выбора порядка")
    hold = max(max_order, own_lags)
    grid = []
    for orders in product(range(1, max_order + 1), repeat=len(regressors)):
        eq = Equation(dep, own_lags, {x: tuple(range(1, q + 1)) for x, q in zip(regressors, orders)})
        y, X, info = design(frame, eq, dow=dow, events=events, hold=hold)
        beta, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)
        ssr = float(np.sum((y.to_numpy() - X.to_numpy() @ beta) ** 2))
        grid.append({"orders": dict(zip(regressors, orders)), "n_obs": len(y), "n_params": X.shape[1],
                     **info_criteria(ssr, len(y), X.shape[1])})
    if len({g["n_obs"] for g in grid}) != 1:
        raise AssertionError("выборка не общая для сетки")  # инвариант: hold одинаков
    chosen = {ic: min(grid, key=lambda g: g[ic])["orders"] for ic in ("aic", "bic", "hqic")}
    return {"dep": dep, "own_lags": own_lags, "max_order": max_order, "n_obs": grid[0]["n_obs"],
            "chosen": chosen, "grid": grid}


def _var_data(frame: pd.DataFrame, cols: tuple[str, ...], dow: bool,
              events: tuple[Event, ...]) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    _check_events(events)
    w, info = window(frame, cols)
    exog = {}
    if dow or events:
        if w.index.freqstr != "D":
            raise ValueError(f"дни недели и события только для суточного ряда, а не {w.index.freqstr}")
    if dow:
        wd = np.asarray(w.index.dayofweek)
        for d in range(1, 7):
            exog[f"dow_{DOW[d]}"] = (wd == d).astype(float)
    for e in events:
        inside = (w.index >= pd.Period(e.first, "D")) & (w.index <= pd.Period(e.last, "D"))
        if not inside.any():
            raise ValueError(f"событие {e.name} не попадает в окно")
        if inside.all():
            raise ValueError(f"событие {e.name} на всё окно — неотличимо от константы")
        exog[f"event_{e.name}"] = inside.astype(float)
    endog = w.reset_index(drop=True)
    if len(endog) < MIN_OBS:
        raise ValueError(f"периодов {len(endog)} — мало")
    for c in cols:
        if endog[c].nunique() < 2:
            raise ValueError(f"{c}: постоянный ряд")
    return endog, (pd.DataFrame(exog) if exog else None), {**info, "first": str(w.index[0]), "last": str(w.index[-1])}


def var_orders(frame: pd.DataFrame, *, cols: tuple[str, ...] = SERIES, maxlags: int = 7, dow: bool = False,
               events: tuple[Event, ...] = ()) -> dict:
    """Порядок VAR по AIC, BIC, HQIC, FPE (statsmodels VAR.select_order, константа)."""
    from statsmodels.tsa.api import VAR
    endog, exog, info = _var_data(frame, cols, dow, events)
    if not isinstance(maxlags, int) or maxlags < 1:
        raise ValueError(f"maxlags должно быть целым ≥ 1: {maxlags!r}")
    sel = VAR(endog, exog=exog).select_order(maxlags=maxlags, trend="c")
    return {"cols": list(cols), "maxlags": maxlags, "sample": info,
            "chosen": {k: int(v) for k, v in sel.selected_orders.items()}}


def granger(frame: pd.DataFrame, p: int, *, cols: tuple[str, ...] = SERIES, dow: bool = False,
            events: tuple[Event, ...] = ()) -> dict:
    """Granger в VAR(p) рядов cols: F для каждого направления x -> y. Описательно, не вывод."""
    from statsmodels.tsa.api import VAR
    if not isinstance(p, int) or p < 1:
        raise ValueError(f"порядок VAR должен быть целым ≥ 1: {p!r}")
    endog, exog, info = _var_data(frame, cols, dow, events)
    res = VAR(endog, exog=exog).fit(p, trend="c")
    tests = []
    for causing in cols:
        for caused in cols:
            if causing == caused:
                continue
            t = res.test_causality(caused, [causing], kind="f", signif=ALPHA)
            tests.append({"causing": causing, "caused": caused, "F": float(t.test_statistic),
                          "df_num": int(t.df[0]), "df_denom": int(t.df[1]), "p": float(t.pvalue)})
    return {"role": "descriptive", "p": p, "cols": list(cols), "sample": info, "n_obs": int(res.nobs), "tests": tests}


def stationarity(series: pd.Series, *, adf_lags: int | None = None) -> dict:
    """ADF (константа) и KPSS (константа); вердикт при ALPHA. adf_lags = None -> лаг по AIC."""
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import adfuller, kpss
    w, info = window(series.to_frame(name="x"), ["x"])
    x = w["x"].to_numpy()
    if len(x) < MIN_OBS:
        raise ValueError(f"периодов {len(x)} — мало")
    if np.unique(x).size < 2:
        raise ValueError("постоянный ряд")
    if adf_lags is None:
        adf = adfuller(x, regression="c", autolag="AIC", result_object=True)
    else:
        if not isinstance(adf_lags, int) or adf_lags < 0:
            raise ValueError(f"adf_lags должно быть целым ≥ 0: {adf_lags!r}")
        adf = adfuller(x, maxlag=adf_lags, regression="c", autolag=None, result_object=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        kp = kpss(x, regression="c", nlags="auto", result_object=True)
    bounded = any(issubclass(c.category, InterpolationWarning) for c in caught)
    adf_rejects, kpss_rejects = adf.pvalue < ALPHA, kp.pvalue < ALPHA
    verdict = ("stationary" if adf_rejects and not kpss_rejects else
               "unit_root" if kpss_rejects and not adf_rejects else "inconclusive")
    return {"n": len(x), "sample": info,
            "adf": {"stat": float(adf.statistic), "p": float(adf.pvalue), "lags": int(adf.lags),
                    "lag_rule": "AIC" if adf_lags is None else "fixed"},
            "kpss": {"stat": float(kp.statistic), "p": float(kp.pvalue), "lags": int(kp.lags), "p_bounded": bounded},
            "verdict": verdict}
