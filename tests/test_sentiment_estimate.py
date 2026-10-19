# -*- coding: utf-8 -*-
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

OUT_DIR: Path | None = None
FAILURES: list[str] = []
START = dt.date(2025, 12, 1)
BURN = 100
R_COEF = 200
R_SEL = 100
R_GRANGER = 300
R_CONF = 300
R_PROC = 300
LAG_RANGE = 7          # диапазон лагов 1..7 для сравнения процедур (неделя суточных лагов); итог - в спецификации
# Истинные коэффициенты процесса - литералы теста, не из модуля.
TRUE_MASS = {"const": 0.05, "S_gov_L3": 0.25, "S_blog_L1": 0.45}
TRUE_BLOG = {"const": 0.0, "S_blog_L1": 0.3, "S_gov_L2": 0.35}
DOW_EFFECT = {6: 0.10, 2: -0.05}                      # weekday(): вс +0.10, ср -0.05
EVENT = ("shock", dt.date(2026, 3, 15), dt.date(2026, 3, 19), 0.20)
MC: dict = {}


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def _se():
    import sentiment_estimate as se
    return se


# Процесс статьи
def dgp(seed: int, T: int = 200, *, effects: bool = False, beta_gov: float = 0.25,
        beta_blog: float = 0.45, rho: float = 0.0) -> pd.DataFrame:
    """Три ряда процесса статьи; effects - добавить к S_mass дни недели и событие;"""
    rng = np.random.default_rng(seed)
    n = T + BURN
    eta, nu, eps = rng.normal(0, 0.2, n), rng.normal(0, 0.18, n), rng.normal(0, 0.15, n)
    days = [START + dt.timedelta(days=t - BURN) for t in range(n)]
    gov, blog, mass = np.zeros(n), np.zeros(n), np.zeros(n)

    def lag(a, t, k):
        return a[t - k] if t >= k else 0.0

    u = 0.0
    for t in range(n):
        gov[t] = np.clip(0.6 * lag(gov, t, 1) + eta[t], -1, 1)
        blog[t] = np.clip(0.3 * lag(blog, t, 1) + 0.35 * lag(gov, t, 2) + nu[t], -1, 1)
        extra = 0.0
        if effects:
            extra = DOW_EFFECT.get(days[t].weekday(), 0.0) + (EVENT[3] if EVENT[1] <= days[t] <= EVENT[2] else 0.0)
        u = rho * u + eps[t]
        mass[t] = np.clip(0.05 + beta_gov * lag(gov, t, 3) + beta_blog * lag(blog, t, 1) + extra + u, -1, 1)
    idx = pd.period_range(pd.Period(START, "D"), periods=T, freq="D")
    return pd.DataFrame({"S_gov": gov[BURN:], "S_blog": blog[BURN:], "S_mass": mass[BURN:]}, index=idx)


def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def newey_west_cov(X: np.ndarray, u: np.ndarray, L: int) -> np.ndarray:
    """Ковариация Newey-West: ядро Бартлетта, поправка n/(n-k) - расчёт теста."""
    n, k = X.shape
    xu = X * u[:, None]
    S = xu.T @ xu
    for lag_ in range(1, L + 1):
        G = xu[lag_:].T @ xu[:-lag_]
        S += (1 - lag_ / (L + 1)) * (G + G.T)
    inv = np.linalg.inv(X.T @ X)
    return inv @ S @ inv * n / (n - k)


def newey_west(X: np.ndarray, u: np.ndarray, L: int) -> np.ndarray:
    """Ошибки Newey-West (корень диагонали newey_west_cov)."""
    return np.sqrt(np.diag(newey_west_cov(X, u, L)))


def mass_design(f: pd.DataFrame, own: bool, dow: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Матрица уравнения S_mass срезами numpy (h = 3); дни недели - по datetime."""
    g, b, m = (f[c].to_numpy() for c in ("S_gov", "S_blog", "S_mass"))
    T, h = len(m), 3
    cols, names = [np.ones(T - h)], ["const"]
    if own:
        cols.append(m[h - 1:T - 1]); names.append("S_mass_L1")
    cols += [b[h - 1:T - 1], g[0:T - 3]]
    names += ["S_blog_L1", "S_gov_L3"]
    if dow:
        wd = np.array([(START + dt.timedelta(days=t)).weekday() for t in range(h, T)])
        for d, nm in zip(range(1, 7), ("Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
            cols.append((wd == d).astype(float)); names.append(f"dow_{nm}")
    return m[h:], np.column_stack(cols), names


def ic_from_ssr(ssr: float, n: int, k: int) -> dict:
    llf = -n / 2 * (math.log(2 * math.pi) + math.log(ssr / n) + 1)
    return {"aic": -2 * llf + 2 * k, "bic": -2 * llf + k * math.log(n), "hqic": -2 * llf + 2 * k * math.log(math.log(n))}


def mass_eq(se, own: int):
    return se.Equation("S_mass", own, {"S_gov": (3,), "S_blog": (1,)})


def blog_eq(se, own: int = 1):
    return se.Equation("S_blog", own, {"S_gov": (2,)})


# Проверки / Тексерулер
def e0_no_entry_point() -> None:
    print("\n[E0] Модуль без точки входа")
    se = _se()
    src = Path(se.__file__).read_text(encoding="utf-8")
    check(not hasattr(se, "main") and "__main__" not in src, "нет main и __main__: реальные ряды не оцениваются")


def e1_independent() -> None:
    print("\n[E1] Одна реализация: МНК, HAC, IC — пересчёт в тесте")
    se = _se()
    f = dgp(1)
    for own, dow in ((False, False), (True, True)):
        r = se.fit(f, mass_eq(se, int(own)), dow=dow, hac_maxlags=4)
        y, X, names = mass_design(f, own, dow)
        b, u = ols(y, X)
        got = np.array([r["coef"][nm]["coef"] for nm in names])
        se_got = np.array([r["coef"][nm]["se"] for nm in names])
        tag = f"own={own}, dow={dow}"
        check(set(r["coef"]) == set(names) and r["n_obs"] == len(y), f"{tag}: имена и n ({r['n_obs']})")
        check(np.max(np.abs(got - b)) < 1e-10, f"{tag}: коэффициенты = МНК теста (Δ {np.max(np.abs(got - b)):.1e})")
        nw = newey_west(X, u, 4)
        rel = np.max(np.abs(se_got / nw - 1))
        check(rel < 1e-8, f"{tag}: HAC = Newey–West теста (отн. Δ {rel:.1e})")
        ic = ic_from_ssr(float(u @ u), len(y), X.shape[1])
        check(all(abs(r[k] - ic[k]) < 1e-8 for k in ic), f"{tag}: AIC/BIC/HQIC = формулы по SSR")
    r = se.fit(f, mass_eq(se, 0))
    check(r["cov"]["maxlags"] == math.floor(4 * (r["n_obs"] / 100) ** (2 / 9)) == 4,
          f"maxlags по умолчанию = ⌊4(n/100)^(2/9)⌋ = 4 при n = {r['n_obs']}")


def _recover(label: str, T: int, eq_fn, true: dict, tol: dict, *, dow: bool = False, effects: bool = False,
             events: tuple = (), seeds: range | None = None) -> dict:
    se = _se()
    seeds = seeds or range(1000, 1000 + R_COEF)
    est = {k: [] for k in true}
    for s in seeds:
        r = se.fit(dgp(s, T, effects=effects), eq_fn(se), dow=dow, events=events)
        for k in true:
            est[k].append(r["coef"][k]["coef"])
    rows = {}
    for k, v in true.items():
        a = np.array(est[k])
        rows[k] = {"true": v, "mean": float(a.mean()), "mc_se": float(a.std(ddof=1) / math.sqrt(len(a)))}
        check(abs(a.mean() - v) <= tol[k],
              f"{label}: {k} истинное {v:+.3f}, среднее {a.mean():+.4f} (MC SE {rows[k]['mc_se']:.4f}, допуск {tol[k]})")
    MC[label] = rows
    return rows


def e2_recovery() -> None:
    print(f"\n[E2] Восстановление в среднем по {R_COEF} повторениям (Table III)")
    tol3 = {"const": 0.015, "S_gov_L3": 0.015, "S_blog_L1": 0.015}
    for T in (200, 274):
        _recover(f"статья T={T}", T, lambda se: mass_eq(se, 0), TRUE_MASS, tol3)
    ardl_true = {**TRUE_MASS, "S_mass_L1": 0.0, **{f"dow_{d}": 0.0 for d in ("Tue", "Wed", "Thu", "Fri", "Sat", "Sun")}}
    ardl_tol = {**tol3, "const": 0.02, "S_mass_L1": 0.03, **{f"dow_{d}": 0.015 for d in ("Tue", "Wed", "Thu", "Fri", "Sat", "Sun")}}
    _recover("ARDL S_mass(t−1) + дни недели T=200", 200, lambda se: mass_eq(se, 1), ardl_true, ardl_tol, dow=True)
    blog_tol = {"const": 0.01, "S_blog_L1": 0.03, "S_gov_L2": 0.015}
    for T in (200, 274):
        _recover(f"S_blog T={T}", T, blog_eq, TRUE_BLOG, blog_tol)


def e3_inference() -> None:
    print(f"\n[E3] Вывод по {R_COEF} повторениям: покрытие, размер, мощность")
    se = _se()
    cover = {"S_gov_L3": 0, "S_blog_L1": 0}
    size = power = 0
    for s in range(1000, 1000 + R_COEF):
        f = dgp(s)
        r = se.fit(f, mass_eq(se, 0))
        for k in cover:
            c = r["coef"][k]
            cover[k] += c["ci_low"] <= TRUE_MASS[k] <= c["ci_high"]
        power += r["coef"]["S_gov_L3"]["p"] < 0.05
        size += se.fit(f, mass_eq(se, 1))["coef"]["S_mass_L1"]["p"] < 0.05
    for k, c in cover.items():
        check(0.90 <= c / R_COEF <= 0.99, f"покрытие 95 % HAC-интервала {k}: {c / R_COEF:.3f} ∈ [0.90, 0.99]")
    check(0.01 <= size / R_COEF <= 0.10, f"отвержение для S_mass_L1 (истинно 0): {size / R_COEF:.3f} ∈ [0.01, 0.10]")
    check(power / R_COEF >= 0.95, f"мощность для S_gov_L3 = 0.25: {power / R_COEF:.3f} ≥ 0.95")


def e4_selection() -> None:
    print(f"\n[E4] Выбор ARDL-порядков по сетке 1..5, {R_SEL} повторений")
    se = _se()
    f = dgp(7)
    sel = se.select_orders(f, "S_mass", ("S_gov", "S_blog"), own_lags=1, max_order=5)
    check(len(sel["grid"]) == 25 and {g["n_obs"] for g in sel["grid"]} == {200 - 5},
          f"25 ячеек, общая выборка n = {sel['n_obs']}")
    m, g, b = (f[c].to_numpy() for c in ("S_mass", "S_gov", "S_blog"))
    ok = True
    for cell in sel["grid"]:
        qg, qb = cell["orders"]["S_gov"], cell["orders"]["S_blog"]
        h, T = 5, len(m)
        X = np.column_stack([np.ones(T - h), m[h - 1:T - 1]]
                            + [g[h - k:T - k] for k in range(1, qg + 1)] + [b[h - k:T - k] for k in range(1, qb + 1)])
        _, u = ols(m[h:], X)
        ic = ic_from_ssr(float(u @ u), T - h, X.shape[1])
        ok &= all(abs(cell[k] - ic[k]) < 1e-8 for k in ic)
    check(ok, "IC каждой ячейки = пересчёт в тесте на общей выборке")
    best = min(sel["grid"], key=lambda c: c["bic"])["orders"]
    check(sel["chosen"]["bic"] == best, f"выбор BIC = минимум сетки {best}")
    picks = {k: [] for k in ("aic", "bic", "hqic")}
    for s in range(2000, 2000 + R_SEL):
        ch = se.select_orders(dgp(s), "S_mass", ("S_gov", "S_blog"), own_lags=1, max_order=5)["chosen"]
        for k in picks:
            picks[k].append((ch[k]["S_gov"], ch[k]["S_blog"]))
    share = {k: sum(p == (3, 1) for p in v) / R_SEL for k, v in picks.items()}
    modal = {k: max(set(v), key=v.count) for k, v in picks.items()}
    MC["selection"] = {"share_true_3_1": share, "modal": {k: list(v) for k, v in modal.items()}}
    check(share["bic"] >= 0.70, f"BIC выбирает (3, 1) в {share['bic']:.2f} ≥ 0.70 повторений")
    check(modal["aic"] == modal["hqic"] == (3, 1), f"модальный выбор AIC и HQIC = (3, 1) ({share})")


def var_ic_choice(data: np.ndarray, maxlags: int) -> dict:
    """Порядок VAR по AIC/BIC/HQIC - расчёт теста: общая выборка, log det Σ_mle, p*k² + k параметров."""
    T, k = data.shape
    n = T - maxlags
    ic = {}
    for p in range(maxlags + 1):
        X = np.column_stack([np.ones(n)] + [data[maxlags - j:T - j] for j in range(1, p + 1)])
        B, *_ = np.linalg.lstsq(X, data[maxlags:], rcond=None)
        U = data[maxlags:] - X @ B
        ld = np.linalg.slogdet(U.T @ U / n)[1]
        free = p * k * k + k
        ic[p] = {"aic": ld + 2 * free / n, "bic": ld + math.log(n) * free / n,
                 "hqic": ld + 2 * math.log(math.log(n)) * free / n}
    return {c: min(ic, key=lambda p: ic[p][c]) for c in ("aic", "bic", "hqic")}


def e5_var_order() -> None:
    print(f"\n[E5] Порядок VAR, {R_SEL} повторений")
    se = _se()
    r = se.var_orders(dgp(7), maxlags=7)
    check(set(r["chosen"]) == {"aic", "bic", "hqic", "fpe"} and all(0 <= v <= 7 for v in r["chosen"].values()),
          f"ключи и диапазон {r['chosen']}")
    same, bic = 0, []
    for s in range(3000, 3000 + R_SEL):
        f = dgp(s)
        ch = se.var_orders(f, maxlags=7)["chosen"]
        same += {c: ch[c] for c in ("aic", "bic", "hqic")} == var_ic_choice(f[["S_gov", "S_blog", "S_mass"]].to_numpy(), 7)
        bic.append(ch["bic"])
    check(same == R_SEL, f"выбор AIC/BIC/HQIC = расчёт теста в {same} из {R_SEL} повторений")
    # Наблюдение, не проверка: BIC VAR штрафует k² = 9 параметров за лаг и недооценивает порядок 3.
    MC["var_bic_order_counts"] = {str(k): bic.count(k) for k in sorted(set(bic))}
    print(f"  наблюдение: порядок VAR по BIC {MC['var_bic_order_counts']} (истинный 3)")


def e6_granger() -> None:
    print(f"\n[E6] Granger в VAR(3), {R_GRANGER} повторений")
    se = _se()
    f = dgp(7)
    r = se.granger(f, 3)
    t = {(x["causing"], x["caused"]): x for x in r["tests"]}
    check(r["role"] == "descriptive" and len(t) == 6, "6 направлений, роль descriptive")
    data = f[["S_gov", "S_blog", "S_mass"]].to_numpy()
    T, p = len(data), 3
    lags = [data[p - k:T - k] for k in range(1, p + 1)]              # каждый: (T-p) x 3
    full = np.column_stack([np.ones(T - p)] + lags)
    keep = [0] + [1 + 3 * (k - 1) + j for k in range(1, p + 1) for j in (1, 2)]   # без лагов S_gov
    y = data[p:, 2]
    _, u_u = ols(y, full)
    _, u_r = ols(y, full[:, keep])
    F = ((u_r @ u_r - u_u @ u_u) / p) / (u_u @ u_u / (T - p - full.shape[1]))
    got = t[("S_gov", "S_mass")]["F"]
    check(abs(got / F - 1) < 1e-8, f"F(S_gov → S_mass) = {got:.4f}, в тесте {F:.4f}")
    true_dirs = {("S_gov", "S_blog"), ("S_gov", "S_mass"), ("S_blog", "S_mass")}
    rej = {k: 0 for k in t}
    for s in range(4000, 4000 + R_GRANGER):
        for x in se.granger(dgp(s), 3)["tests"]:
            rej[(x["causing"], x["caused"])] += x["p"] < 0.05
    MC["granger_reject"] = {f"{a}->{b}": v / R_GRANGER for (a, b), v in rej.items()}
    for k, v in rej.items():
        if k in true_dirs:
            check(v / R_GRANGER >= 0.90, f"{k[0]} → {k[1]} (есть): отвергнуто {v / R_GRANGER:.3f} ≥ 0.90")
        else:   # 0.10 ~ номинал 0.05 + 4 SD биномиального разброса при R = 300
            check(v / R_GRANGER <= 0.10, f"{k[0]} → {k[1]} (нет): отвергнуто {v / R_GRANGER:.3f} ≤ 0.10")


def _p_of(r: dict, causing: str, caused: str) -> float:
    return next(x["p"] for x in r["tests"] if x["causing"] == causing and x["caused"] == caused)


def e10_granger_confounding() -> None:
    print(f"\n[E10] Granger S_blog → S_mass при β2 = 0 (сценарий A), T = 200, {R_CONF} повторений")
    se = _se()
    f = dgp(7, beta_blog=0.0)
    r = se.granger(f, 3, cols=("S_blog", "S_mass"))
    data = f[["S_blog", "S_mass"]].to_numpy()
    T, p = len(data), 3
    full = np.column_stack([np.ones(T - p)] + [data[p - k:T - k] for k in range(1, p + 1)])
    keep = [0] + [2 + 2 * (k - 1) for k in range(1, p + 1)]          # без лагов S_blog
    _, u_u = ols(data[p:, 1], full)
    _, u_r = ols(data[p:, 1], full[:, keep])
    F = ((u_r @ u_r - u_u @ u_u) / p) / (u_u @ u_u / (T - p - full.shape[1]))
    got = next(x["F"] for x in r["tests"] if x["causing"] == "S_blog")
    check(len(r["tests"]) == 2 and abs(got / F - 1) < 1e-8, f"двумерный F(S_blog → S_mass) = {got:.4f}, в тесте {F:.4f}")
    lags = (1, 2, 3, 4)
    rej = {(kind, k): 0 for kind in ("bivariate", "trivariate") for k in lags}
    ctrl = 0
    for s in range(7000, 7000 + R_CONF):
        g = dgp(s, beta_blog=0.0)
        for k in lags:
            rej[("bivariate", k)] += _p_of(se.granger(g, k, cols=("S_blog", "S_mass")), "S_blog", "S_mass") < 0.05
            rej[("trivariate", k)] += _p_of(se.granger(g, k), "S_blog", "S_mass") < 0.05
        none = dgp(s, beta_gov=0.0, beta_blog=0.0)       # нет общего драйвера: S_gov не входит в S_mass
        ctrl += _p_of(se.granger(none, 3, cols=("S_blog", "S_mass")), "S_blog", "S_mass") < 0.05
    rate = {f"{kind}_p{k}": v / R_CONF for (kind, k), v in rej.items()}
    MC["granger_scenario_A"] = {**rate, "bivariate_p3_no_common_driver": ctrl / R_CONF, "replications": R_CONF}
    half = 1.96 * math.sqrt(0.25 / R_CONF)
    print(f"  наблюдение (95 % CI ±{half:.3f} и меньше): " + ", ".join(f"{k} {v:.3f}" for k, v in rate.items()))
    check(rate["trivariate_p3"] <= 0.10, f"трёхмерный VAR(3), S_gov учтён: отвергнуто {rate['trivariate_p3']:.3f} ≤ 0.10")
    check(rate["bivariate_p3"] >= 0.30,
          f"двумерный VAR(3) без S_gov (общий драйвер опущен): отвергнуто {rate['bivariate_p3']:.3f} ≥ 0.30")
    check(ctrl / R_CONF <= 0.10, f"двумерный VAR(3) без общего драйвера (β1 = β2 = 0): отвергнуто {ctrl / R_CONF:.3f} ≤ 0.10")


def ardl_blog_tests(se, f: pd.DataFrame, K: int = LAG_RANGE) -> dict:
    """ARDL для S_mass на общей выборке (hold = K), выбор по BIC, совместный HAC Wald лагов S_blog."""
    from statsmodels.regression.linear_model import OLS
    y, X, _ = se.design(f, se.Equation("S_mass", K, {"S_gov": tuple(range(1, K + 1)),
                                                     "S_blog": tuple(range(1, K + 1))}), hold=K)
    yv, Xv, names = y.to_numpy(), X.to_numpy(), list(X.columns)
    n = len(yv)

    def cols(qm, qg, qb):
        return [names.index(c) for c in ["const"] + [f"S_mass_L{j}" for j in range(1, qm + 1)]
                + [f"S_gov_L{j}" for j in range(1, qg + 1)] + [f"S_blog_L{j}" for j in range(1, qb + 1)]]

    def bic(c):
        A = Xv[:, c]
        b, *_ = np.linalg.lstsq(A, yv, rcond=None)
        r = yv - A @ b
        return se.info_criteria(float(r @ r), n, A.shape[1])["bic"]

    def wald(c, qb):
        A = Xv[:, c]
        res = OLS(yv, A).fit(cov_type="HAC", cov_kwds={"maxlags": se.nw_maxlags(n), "use_correction": True})
        idx = [c.index(names.index(f"S_blog_L{j}")) for j in range(1, qb + 1)]
        b, V = res.params[idx], np.asarray(res.cov_params())[np.ix_(idx, idx)]
        W = float(b @ np.linalg.solve(V, b))
        Vc = np.asarray(OLS(yv, A).fit().cov_params())[np.ix_(idx, idx)]
        Wc = float(b @ np.linalg.solve(Vc, b))
        return {"W": W, "p": float(stats.chi2.sf(W, qb)), "W_classic": Wc, "p_classic": float(stats.chi2.sf(Wc, qb)),
                "n": n, "k": A.shape[1], "cols": c, "idx": idx}

    grid = range(1, K + 1)
    qm, qg = min(product(grid, grid), key=lambda q: bic(cols(q[0], q[1], K)))
    qm2, qg2, qb2 = min(product(grid, grid, grid), key=lambda q: bic(cols(*q)))
    return {"c": {"q_mass": qm, "q_gov": qg, **wald(cols(qm, qg, K), K)},
            "c_post": {"q_mass": qm2, "q_gov": qg2, "q_blog": qb2, **wald(cols(qm2, qg2, qb2), qb2)},
            "y": yv, "X": Xv, "n": n}


def fixed_b_cv(q: int, b: float, *, N: int = 1000, draws: int = 10000, alpha: float = 0.05,
               seed: int = 20261013) -> float:
    rng = np.random.default_rng(seed)
    M = max(1, round(b * N))
    stats_ = []
    for start in range(0, draws, 1000):
        e = rng.standard_normal((min(1000, draws - start), N, q))
        mean = e.mean(axis=1)
        S = bartlett_lrv(e - mean[:, None, :], M)
        stats_.append(N * np.einsum("mi,mi->m", mean, np.linalg.solve(S, mean[..., None])[..., 0]))
    return float(np.quantile(np.concatenate(stats_), 1 - alpha))


def bartlett_lrv(u: np.ndarray, M: int) -> np.ndarray:
    """Долгосрочная ковариация по ядру Бартлетта (веса 1 - j/M), /N; u - пачка (m, N, q)."""
    N = u.shape[1]
    ut = np.ascontiguousarray(u.transpose(0, 2, 1))
    S = ut @ u / N
    for j in range(1, M):
        G = ut[:, :, j:] @ u[:, :N - j, :] / N
        S += (1 - j / M) * (G + G.transpose(0, 2, 1))
    return S


def oracle_blog_wald(se, f: pd.DataFrame, K: int = LAG_RANGE) -> dict:
    """Истинные порядки (q_mass = 1, q_gov = 3), лаги S_blog 1..q_b: p-значения HAC и классического Wald."""
    from statsmodels.regression.linear_model import OLS
    out = {}
    for qb in (K, 1):
        y, X, _ = se.design(f, se.Equation("S_mass", 1, {"S_gov": (1, 2, 3), "S_blog": tuple(range(1, qb + 1))}),
                            hold=K)
        idx = [list(X.columns).index(f"S_blog_L{j}") for j in range(1, qb + 1)]
        n = len(y)
        for name, kw in (("hac", {"cov_type": "HAC", "cov_kwds": {"maxlags": se.nw_maxlags(n), "use_correction": True}}),
                         ("classic", {})):
            res = OLS(y.to_numpy(), X.to_numpy()).fit(**kw)
            b, V = res.params[idx], np.asarray(res.cov_params())[np.ix_(idx, idx)]
            out[f"{name}_{qb}"] = float(stats.chi2.sf(float(b @ np.linalg.solve(V, b)), qb))
    return out


SCENARIOS = (("A", 0.0), ("b005", 0.05), ("b020", 0.20), ("full", 0.45))   # β2: размер и мощность


def e11_procedures() -> None:
    print(f"\n[E11] Процедуры теста S_blog → S_mass: ложные отвержения (β2 = 0) и мощность (β2 = 0.05, 0.20, "
          f"0.45), T = 200, лаги 1..{LAG_RANGE}, {R_PROC} повторений")
    se = _se()
    K = LAG_RANGE
    # Независимая проверка Wald (c): ковариация Newey-West, посчитанная в тесте.
    r = ardl_blog_tests(se, dgp(7, beta_blog=0.0))
    c = r["c"]
    A = r["X"][:, c["cols"]]
    b, u = ols(r["y"], A)
    V = newey_west_cov(A, u, math.floor(4 * (r["n"] / 100) ** (2 / 9)))
    bi = b[c["idx"]]
    W = float(bi @ np.linalg.solve(V[np.ix_(c["idx"], c["idx"])], bi))
    check(abs(c["W"] / W - 1) < 1e-8, f"(c) HAC Wald по {K} лагам S_blog = {c['W']:.4f}, в тесте {W:.4f}")
    Vc = (u @ u / (r["n"] - A.shape[1])) * np.linalg.inv(A.T @ A)
    Wc = float(bi @ np.linalg.solve(Vc[np.ix_(c["idx"], c["idx"])], bi))
    check(abs(c["W_classic"] / Wc - 1) < 1e-8, f"(c) классический Wald = {c['W_classic']:.4f}, в тесте {Wc:.4f}")
    # Фиксированное b: ширина статистики M = L + 1 (веса 1 - l/(L+1)), b = M / n.
    b_ratio = (se.nw_maxlags(r["n"]) + 1) / r["n"]
    chi_cv = float(stats.chi2.ppf(0.95, K))
    from statsmodels.stats.sandwich_covariance import S_hac_simple
    x = np.random.default_rng(1).standard_normal((1000, K))
    M_sim = round(b_ratio * 1000)
    ref = S_hac_simple(x, nlags=M_sim - 1) / 1000
    dev = float(np.max(np.abs(bartlett_lrv(x[None], M_sim)[0] - ref)))
    check(dev < 1e-12, f"ядро симулятора (M = {M_sim}) = S_hac_simple statsmodels (Δ {dev:.1e})")
    cv0 = fixed_b_cv(K, 0.0, draws=40000)
    cv_fb = fixed_b_cv(K, b_ratio)
    check(abs(cv0 / chi_cv - 1) < 0.03, f"симулятор без автоковариаций (M = 1): {cv0:.3f} ≈ χ²({K}) {chi_cv:.3f}")
    check(cv_fb > chi_cv, f"фиксированное b = {b_ratio:.4f}: критическое значение {cv_fb:.3f} > χ²({K}) {chi_cv:.3f}")
    procs = ("a_bic", "a_aic", "a_hqic", "b_var_max", "c_ardl", "c_fixed_b", "c_fixed_b_df", "c_classic", "c_post")
    rej = {(s, pr): 0 for s, _ in SCENARIOS for pr in procs}
    orders = {(s, k): [] for s in ("A", "full") for k in ("bic", "aic", "hqic", "c_q_gov", "c_post_q_blog")}
    zeros = 0
    by_qgov = {"under": [0, 0], "ok": [0, 0]}                 # (c) в сценарии A: q_gov < 3 и >= 3
    oracle = {k: 0 for k in (f"hac_{K}", f"classic_{K}", "hac_1", "classic_1")}
    for s in range(8000, 8000 + R_PROC):
        for scen, beta in SCENARIOS:
            f = dgp(s, beta_blog=beta)
            ch = se.var_orders(f, maxlags=K)["chosen"]
            cache: dict[int, float] = {}

            def gp(p):
                if p not in cache:
                    cache[p] = _p_of(se.granger(f, p), "S_blog", "S_mass")
                return cache[p]

            for crit in ("bic", "aic", "hqic"):
                zeros += ch[crit] == 0
                p = max(ch[crit], 1)
                if (scen, crit) in orders:
                    orders[(scen, crit)].append(p)
                rej[(scen, f"a_{crit}")] += gp(p) < 0.05
            rej[(scen, "b_var_max")] += gp(K) < 0.05
            t = ardl_blog_tests(se, f)
            tc = t["c"]
            rej[(scen, "c_ardl")] += tc["p"] < 0.05
            rej[(scen, "c_fixed_b")] += tc["W"] * tc["n"] / (tc["n"] - tc["k"]) > cv_fb   # без поправки n/(n-k)
            rej[(scen, "c_fixed_b_df")] += tc["W"] > cv_fb                                 # с поправкой, как модуль
            rej[(scen, "c_classic")] += tc["p_classic"] < 0.05
            rej[(scen, "c_post")] += t["c_post"]["p"] < 0.05
            if (scen, "c_q_gov") in orders:
                orders[(scen, "c_q_gov")].append(tc["q_gov"])
                orders[(scen, "c_post_q_blog")].append(t["c_post"]["q_blog"])
            if scen == "A":
                cell = by_qgov["under" if t["c"]["q_gov"] < 3 else "ok"]
                cell[0] += 1
                cell[1] += t["c"]["p"] < 0.05
                for k, p in oracle_blog_wald(se, f).items():
                    oracle[k] += p < 0.05
    rate = {f"{scen}:{pr}": v / R_PROC for (scen, pr), v in rej.items()}
    dist = {f"{scen}:{k}": {str(o): v.count(o) for o in sorted(set(v))} for (scen, k), v in orders.items()}
    split = {k: {"n": v[0], "false_rejection": v[1] / max(v[0], 1)} for k, v in by_qgov.items()}
    orc = {k: v / R_PROC for k, v in oracle.items()}
    MC["procedures"] = {"rates": rate, "counts": {f"{s_}:{pr}": v for (s_, pr), v in rej.items()}, "orders": dist,
                        "var_order_zero_selected": zeros, "replications": R_PROC, "lag_range": K,
                        "c_by_q_gov_A": split, "oracle_wald_A": orc,
                        "fixed_b": {"b": b_ratio, "cv": cv_fb, "cv_M1": cv0, "chi2_cv": chi_cv}}
    for pr in procs:
        print(f"  наблюдение: {pr:12s} " + ", ".join(f"β2={beta:.2f} {rate[f'{scen}:{pr}']:.3f}" for scen, beta in SCENARIOS))
    for k in ("bic", "aic", "hqic", "c_q_gov", "c_post_q_blog"):
        print(f"  наблюдение: порядки {k}: A {dist['A:' + k]}, полный {dist['full:' + k]}")
    print(f"  наблюдение: (c) по q_gov в сценарии A {split}; истинные порядки, Wald {orc}")
    # Ошибки процесса iid нормальные: классический Wald при истинных порядках - около номинала.
    check(orc[f"classic_{K}"] <= 0.10, f"классический Wald по {K} лагам при истинных порядках: {orc[f'classic_{K}']:.3f} ≤ 0.10")
    check(zeros == 0, f"ни один критерий не выбрал порядок VAR 0 ({zeros})")
    check(rate["A:b_var_max"] <= 0.10, f"(b) VAR({K}): ложные отвержения {rate['A:b_var_max']:.3f} ≤ 0.10")
    check(rate["A:a_bic"] >= 0.30, f"(a) VAR, порядок по BIC: ложные отвержения {rate['A:a_bic']:.3f} ≥ 0.30 (недобор порядка)")
    weak = {pr: rate["full:" + pr] for pr in procs if rate["full:" + pr] < 0.90}
    check(not weak, f"мощность при β2 = 0.45 ≥ 0.90 у всех процедур ({weak or 'все'})")
    # Та же статистика, критическое значение больше χ² -> не чаще χ² в каждом сценарии.
    check(all(rej[(s_, "c_fixed_b_df")] <= rej[(s_, "c_ardl")] for s_, _ in SCENARIOS),
          "фиксированное b (с поправкой) отвергает не чаще χ² в каждом сценарии")
    mono = {pr: [round(rate[f"{s_}:{pr}"], 3) for s_ in ("b005", "b020", "full")] for pr in ("b_var_max", "c_classic")}
    check(all(v[1] > v[0] and v[2] >= v[1] for v in mono.values()),
          f"мощность растёт с β2 (0.05 → 0.20 → 0.45): {mono}")


BLOGGER_BLOCKS = {"c": tuple(range(1, LAG_RANGE + 1)), "d1": (1,), "d2": (2,), "d3": (3,)}
LB_PRETEST_LAG = 7


def maxt_cv(V: np.ndarray, Z: np.ndarray, alpha: float = 0.05) -> float:
    """Критическое значение max|t| при H0: квантиль 1 - α max|z|, z ~ N(0, corr(V)); Z - N(0, 1), draws x q."""
    d = np.sqrt(np.diag(V))
    L = np.linalg.cholesky(V / np.outer(d, d))
    return float(np.quantile(np.abs(Z @ L.T).max(axis=1), 1 - alpha))


def blog_procedures(se, f: pd.DataFrame, cv_fb: dict, Z: np.ndarray, K: int = LAG_RANGE) -> dict:
    from statsmodels.regression.linear_model import OLS
    y, X, _ = se.design(f, se.Equation("S_mass", K, {"S_gov": tuple(range(1, K + 1)),
                                                     "S_blog": tuple(range(1, K + 1))}), hold=K)
    yv, Xv = y.to_numpy(), X.to_numpy()
    col = {c: i for i, c in enumerate(X.columns)}
    n = len(yv)
    grid = range(1, K + 1)
    out: dict = {}
    for blk, lags in BLOGGER_BLOCKS.items():
        tail = [col[f"S_blog_L{j}"] for j in lags]

        def cols(qm, qg):
            return ([col["const"]] + [col[f"S_mass_L{j}"] for j in range(1, qm + 1)]
                    + [col[f"S_gov_L{j}"] for j in range(1, qg + 1)] + tail)

        def bic(c):
            A = Xv[:, c]
            b_, *_ = np.linalg.lstsq(A, yv, rcond=None)
            r_ = yv - A @ b_
            return se.info_criteria(float(r_ @ r_), n, A.shape[1])["bic"]

        qm, qg = min(product(grid, grid), key=lambda q_: bic(cols(*q_)))
        c = cols(qm, qg)
        A = Xv[:, c]
        k, q = A.shape[1], len(lags)
        b, *_ = np.linalg.lstsq(A, yv, rcond=None)
        u = yv - A @ b
        Vc = (u @ u / (n - k)) * np.linalg.inv(A.T @ A)
        Vh = np.asarray(OLS(yv, A).fit(cov_type="HAC", cov_kwds={"maxlags": se.nw_maxlags(n),
                                                                  "use_correction": True}).cov_params())
        idx = list(range(k - q, k))
        bb = b[idx]
        Wc = float(bb @ np.linalg.solve(Vc[np.ix_(idx, idx)], bb))
        Wfb = float(bb @ np.linalg.solve(Vh[np.ix_(idx, idx)] * (n - k) / n, bb))
        lb_pass = se.ljung_box(u, (LB_PRETEST_LAG,))[str(LB_PRETEST_LAG)]["p"] >= 0.05
        rC, rFB = Wc > stats.chi2.ppf(0.95, q), Wfb > cv_fb[q]
        out.update({f"{blk}_C": rC, f"{blk}_FB": rFB, f"{blk}_TS": rC if lb_pass else rFB,
                    f"{blk}_lb_pass": lb_pass, f"{blk}_q_mass": qm, f"{blk}_q_gov": qg,
                    f"{blk}_Wc": Wc, f"{blk}_Wfb": Wfb, f"{blk}_cols": c})
        if blk == "c":
            Vcb, Vhb = Vc[np.ix_(idx, idx)], Vh[np.ix_(idx, idx)]
            out["e_C"] = float(np.abs(bb / np.sqrt(np.diag(Vcb))).max()) > maxt_cv(Vcb, Z)
            out["e_HAC"] = float(np.abs(bb / np.sqrt(np.diag(Vhb))).max()) > maxt_cv(Vhb, Z)
    out.update(full_ardl_tests(se, yv, Xv, list(X.columns), Z, K))
    out["n"] = n
    return out


def full_ardl_tests(se, yv: np.ndarray, Xv: np.ndarray, names: list[str], Z: np.ndarray,
                    K: int = LAG_RANGE) -> dict:
    from statsmodels.regression.linear_model import OLS
    n = len(yv)
    z975 = float(stats.norm.ppf(0.975))
    out: dict = {}
    keep_g1alt = [i for i, c in enumerate(names) if not c.startswith("S_blog_L") or c == "S_blog_L1"]
    for tag, cols in (("g", list(range(len(names)))), ("g1alt", keep_g1alt)):
        A = Xv[:, cols]
        k = A.shape[1]
        b, *_ = np.linalg.lstsq(A, yv, rcond=None)
        u = yv - A @ b
        Vc = (u @ u / (n - k)) * np.linalg.inv(A.T @ A)
        Vh = np.asarray(OLS(yv, A).fit(cov_type="HAC", cov_kwds={"maxlags": se.nw_maxlags(n),
                                                                  "use_correction": True}).cov_params())
        sub = [names[i] for i in cols]
        idx = [sub.index(f"S_blog_L{j}") for j in range(1, K + 1) if f"S_blog_L{j}" in sub]
        for v, V in (("C", Vc), ("HAC", Vh)):
            Vb = V[np.ix_(idx, idx)]
            t = b[idx] / np.sqrt(np.diag(Vb))
            if tag == "g":
                out[f"g_{v}"] = float(np.abs(t).max()) > maxt_cv(Vb, Z)
                out[f"g1_{v}"] = abs(float(t[0])) > z975
                out[f"g_t_{v}"] = t.tolist()
            else:
                out[f"g1alt_{v}"] = abs(float(t[0])) > z975
        if tag == "g":
            out["g_lb_pass"] = se.ljung_box(u, (LB_PRETEST_LAG,))[str(LB_PRETEST_LAG)]["p"] >= 0.05
    return out


def e12_procedure_parts() -> None:
    print("\n[E12] Части процедур (d), (e), (f) и ошибки AR(1): расчёты теста; сетка — tests/_granger_mc.py")
    se = _se()
    K = LAG_RANGE
    same = all(dgp(s).equals(dgp(s, rho=0.0)) for s in range(9000, 9005))
    check(same, "ρ = 0: ряды совпадают с прежним процессом")
    ac = {}
    for rho in (0.0, 0.3):
        vals = []
        for s in range(9000, 9050):
            f = dgp(s, beta_blog=0.0, rho=rho)
            m, g = f["S_mass"].to_numpy(), f["S_gov"].to_numpy()
            u = m[3:] - 0.05 - 0.25 * g[:-3]                       # истинная ошибка при β2 = 0
            u = u - u.mean()
            vals.append(float(u[1:] @ u[:-1] / (u @ u)))
        ac[rho] = float(np.mean(vals))
    check(abs(ac[0.0]) < 0.03 and abs(ac[0.3] - 0.3) < 0.03,
          f"автокорреляция ошибок S_mass первого порядка: ρ = 0 → {ac[0.0]:+.3f}, ρ = 0.3 → {ac[0.3]:+.3f}")
    Z = np.random.default_rng(1).standard_normal((200000, K))
    analytic = float(stats.norm.ppf((1 + 0.95 ** (1 / K)) / 2))
    got = maxt_cv(np.eye(K), Z)
    check(abs(got / analytic - 1) < 0.01, f"max|t|, независимые t: {got:.4f} ≈ аналитически {analytic:.4f}")
    check(maxt_cv(4 * np.eye(K), Z) == got, "max|t|: критическое значение не зависит от масштаба V (4·I = I)")
    near = np.full((K, K), 0.999999) + np.eye(K) * 0.000001
    got1 = maxt_cv(near, Z)
    check(abs(got1 / 1.959964 - 1) < 0.01, f"max|t|, почти полная корреляция: {got1:.4f} ≈ 1.960")
    cv1 = fixed_b_cv(1, 0.0, draws=40000)
    check(abs(cv1 / stats.chi2.ppf(0.95, 1) - 1) < 0.03, f"фиксированное b, q = 1, M = 1: {cv1:.3f} ≈ χ²(1) 3.841")
    from statsmodels.regression.linear_model import OLS
    Zs = np.random.default_rng(2).standard_normal((5000, K))
    cv = {1: 5.0, K: 20.0}
    ok_w = ok_ts = ok_g = True
    for s in range(9100, 9120):
        f = dgp(s, beta_blog=0.0, rho=0.3)
        r = blog_procedures(se, f, cv, Zs)
        y, X, _ = se.design(f, se.Equation("S_mass", K, {"S_gov": tuple(range(1, K + 1)),
                                                         "S_blog": tuple(range(1, K + 1))}), hold=K)
        res = OLS(y.to_numpy(), X.to_numpy()[:, r["d1_cols"]]).fit()
        ok_w &= abs(r["d1_Wc"] / float(res.tvalues[-1]) ** 2 - 1) < 1e-8
        bl = [list(X.columns).index(f"S_blog_L{j}") for j in range(1, K + 1)]
        full = OLS(y.to_numpy(), X.to_numpy()).fit()
        Xa = X.to_numpy()
        bh, uh = ols(y.to_numpy(), Xa)
        nw = np.sqrt(np.diag(newey_west_cov(Xa, uh, math.floor(4 * (len(uh) / 100) ** (2 / 9)))))
        ok_g &= (np.allclose(r["g_t_C"], np.asarray(full.tvalues)[bl], rtol=1e-8, atol=0)
                 and np.allclose(r["g_t_HAC"], (bh / nw)[bl], rtol=1e-8, atol=0))
        for blk in BLOGGER_BLOCKS:
            ok_ts &= r[f"{blk}_TS"] == (r[f"{blk}_C"] if r[f"{blk}_lb_pass"] else r[f"{blk}_FB"])
    check(ok_w, "(d1) классический Wald = t² statsmodels на выбранной модели (20 повторений)")
    check(ok_g, "(g) t лагов S_blog в ARDL без выбора: классические = statsmodels, HAC = Newey–West теста (20 повторений)")
    check(ok_ts, "(f) TS = C при проходе Ljung–Box, иначе FB (20 повторений, 4 блока)")


# Шум измерения дневных рядов (E13; сетка - tests/_noise_mc.py)
LAYER_SERIES = {"government": "S_gov", "blogger": "S_blog", "mass": "S_mass"}
SERIES_ORDER = ("S_mass", "S_gov", "S_blog")
N_MIN = 5


def observe(true: pd.DataFrame, n: dict, sigma2: dict, rng, m: float = 1.0) -> dict:
    """
    Наблюдаемые дневные ряды: половины A и B - S_true + независимый шум с Var = 2*m*σ²_слоя / n_t,
    полный ряд - их среднее (Var = m*σ²/n_t). День с n_t = 0: значения (A, B, полный) переносятся с
    """
    out: dict = {"full": {}, "A": {}, "B": {}}
    for lay, col in LAYER_SERIES.items():
        s = true[col].to_numpy(dtype=float)
        nt = np.asarray(n[lay], dtype=float)
        sd = np.sqrt(2 * m * sigma2[lay] / np.where(nt > 0, nt, 1.0))
        a = s + rng.standard_normal(len(s)) * sd
        b = s + rng.standard_normal(len(s)) * sd
        for arr in (a, b):
            for t in np.flatnonzero(nt <= 0):
                arr[t] = arr[t - 1] if t > 0 else np.nan
        out["A"][col], out["B"][col], out["full"][col] = a, b, (a + b) / 2
    return out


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
    """Ковариация МНК: classic - s²(X'X)⁻¹; HC3; HAC - Newey-West теста (L по правилу модуля, n/(n-k))."""
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    if kind == "classic":
        return (u @ u / (n - k)) * XtXi
    if kind == "HC3":
        h = np.einsum("ij,jk,ik->i", X, XtXi, X)
        Xu = X * (u / (1 - h))[:, None]
        return XtXi @ (Xu.T @ Xu) @ XtXi
    if kind == "HAC":
        return newey_west_cov(X, u, math.floor(4 * (n / 100) ** (2 / 9)))
    raise ValueError(kind)


def tsls(y: np.ndarray, X: np.ndarray, Z: np.ndarray, clusters: np.ndarray | None = None) -> tuple:
    """2SLS: b = (X'PX)⁻¹X'Py; ковариация σ̂²(X'PX)⁻¹ (σ̂² = u'u/(n-k)) или кластерная по clusters."""
    Q, _ = np.linalg.qr(Z)
    Xh = Q @ (Q.T @ X)
    A = np.linalg.inv(Xh.T @ X)
    b = A @ (Xh.T @ y)
    u = y - X @ b
    if clusters is None:
        V = (u @ u / (len(y) - X.shape[1])) * A
    else:
        S = np.zeros((X.shape[1], X.shape[1]))
        for c in np.unique(clusters):
            s = Xh[clusters == c].T @ u[clusters == c]
            S += np.outer(s, s)
        V = A @ S @ A.T
    return b, V


def sw_first_stage_f(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """F Сандерсона-Виндмейера по каждому эндогенному регрессору (константа отпартиализована)."""
    Xc, Zc = X - X.mean(axis=0), Z - Z.mean(axis=0)
    n, kx = Xc.shape
    kz = Zc.shape[1]
    Q, _ = np.linalg.qr(Zc)
    P = lambda v: Q @ (Q.T @ v)                                   # noqa: E731
    PX = P(Xc)
    out = np.empty(kx)
    for j in range(kx):
        o = [i for i in range(kx) if i != j]
        if o:
            d = np.linalg.solve(Xc[:, o].T @ PX[:, o], PX[:, o].T @ Xc[:, j])
            e = Xc[:, j] - Xc[:, o] @ d
        else:
            e = Xc[:, j]
        pe = P(e)
        with np.errstate(divide="ignore"):                       # без шума (m = 0) инструмент точен: F = inf
            out[j] = (e @ pe / (kz - kx + 1)) / ((e @ e - e @ pe) / (n - kz - 1))
    return out


def min_n_rows(n: dict, K: int, n_min: float) -> np.ndarray:
    """Строки t = K..T-1, у которых во всех днях t-K..t у всех слоёв n >= n_min."""
    low = np.zeros(len(next(iter(n.values()))), dtype=bool)
    for v in n.values():
        low |= np.asarray(v, dtype=float) < n_min
    return np.array([not low[t - K:t + 1].any() for t in range(K, len(low))])


def weekly(series: dict, n: dict) -> dict:
    """Недели пн-вс от начала окна: среднее дневных значений слоя с весами n (как недельный ряд модуля)."""
    out = {}
    for lay, col in LAYER_SERIES.items():
        s, w = series[col], np.asarray(n[lay], dtype=float)
        wk = np.arange(len(s)) // 7
        out[col] = np.array([np.sum(w[wk == i] * s[wk == i]) / np.sum(w[wk == i]) for i in range(wk.max() + 1)])
    return out


def noise_procedures(obs: dict, n: dict, Z: np.ndarray, K: int = LAG_RANGE, n_min: float = N_MIN) -> dict:
    """Модель (g) на наблюдаемых рядах (лаги S_mass, S_gov, S_blog 1..K, без выбора); зависимая - полный S_mass."""
    full, A, B = obs["full"], obs["A"], obs["B"]
    X, names = lagged(full, K)
    XA, _ = lagged(A, K)
    XB, _ = lagged(B, K)
    y = full["S_mass"][K:]
    blog = [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]
    key = {"b1": names.index("S_gov_L3"), "b2": names.index("S_blog_L1"), "own": names.index("S_mass_L1")}
    z975 = float(stats.norm.ppf(0.975))
    res: dict = {"est": {}, "g": {}, "g1": {}}

    def record(tag, b, V, idx=blog, coef=key):
        Vb = V[np.ix_(idx, idx)]
        t = b[idx] / np.sqrt(np.diag(Vb))
        res["g"][tag] = bool(np.abs(t).max() > maxt_cv(Vb, Z[:, :len(idx)]))
        res["g1"][tag] = bool(abs(t[0]) > z975)
        return {k: float(b[i]) for k, i in coef.items()}

    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    for kind in ("classic", "HC3", "HAC"):
        est = record(f"ols_{kind}", b, cov_ols(X, u, kind))
    res["est"]["ols"] = est
    sw = np.sqrt(np.asarray(n["mass"], dtype=float)[K:])
    bw, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res["est"]["wls"] = record("wls", bw, cov_ols(X * sw[:, None], (y - X @ bw) * sw, "classic"))
    bi, Vi = tsls(y, XA, XB)
    res["est"]["iv_ab"] = record("iv_ab", bi, Vi)
    bba, _ = tsls(y, XB, XA)
    res["est"]["iv_avg"] = {k: (bi[i] + bba[i]) / 2 for k, i in key.items()}
    day = np.arange(len(y))
    bs, Vs = tsls(np.concatenate([y, y]), np.vstack([XA, XB]), np.vstack([XB, XA]), clusters=np.concatenate([day, day]))
    res["est"]["iv_sym"] = record("iv_sym", bs, Vs)
    keep = min_n_rows(n, K, n_min)
    res["rows_kept"] = int(keep.sum())
    if keep.sum() > X.shape[1] + 5:
        bm, Vm = tsls(y[keep], XA[keep], XB[keep])
        res["est"]["iv_minn"] = record("iv_minn", bm, Vm)
        bo, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        res["est"]["ols_minn"] = record("ols_minn", bo, cov_ols(X[keep], y[keep] - X[keep] @ bo, "classic"))
    res["sw_f"] = sw_first_stage_f(XA[:, 1:], XB[:, 1:]).tolist()
    wk = weekly(full, n)
    Xw = np.column_stack([np.ones(len(wk["S_mass"]) - 1), wk["S_mass"][:-1], wk["S_gov"][1:], wk["S_gov"][:-1],
                          wk["S_blog"][1:], wk["S_blog"][:-1]])
    yw = wk["S_mass"][1:]
    bwk, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    res["est"]["week"] = record("week", bwk, cov_ols(Xw, yw - Xw @ bwk, "classic"), idx=[4, 5],
                                coef={"b_blog_w": 4, "b_blog_w1": 5, "b_gov_w": 2})
    return res


def e13_noise_parts() -> None:
    print("\n[E13] Шум измерения: части процедур на синтетических n_t; сетка — tests/_noise_mc.py")
    se = _se()
    K = LAG_RANGE
    T = 120
    rng = np.random.default_rng(3)
    n = {"government": rng.uniform(2, 40, T), "blogger": rng.uniform(5, 80, T), "mass": rng.uniform(10, 120, T)}
    n["government"][[0, 10, 11, 50]] = 0.0
    sig = {"government": 0.29, "blogger": 0.11, "mass": 0.34}
    true = dgp(5, T)
    obs = observe(true, n, sig, np.random.default_rng(4))
    g = obs["full"]["S_gov"]
    check(np.isnan(g[0]) and g[10] == g[9] and g[11] == g[9] and g[50] == g[49] and np.isfinite(g[1:]).all(),
          "n_gov = 0: перенос с последнего непустого дня, до первого — пусто")
    check(np.allclose(obs["full"]["S_blog"], (obs["A"]["S_blog"] + obs["B"]["S_blog"]) / 2),
          "полный ряд = среднее половин")
    draws = np.array([observe(true, n, sig, np.random.default_rng(100 + i))["A"]["S_mass"] for i in range(400)])
    ratio = (draws - true["S_mass"].to_numpy()).var(axis=0) / (2 * sig["mass"] / n["mass"])
    check(abs(float(ratio.mean()) - 1) < 0.02, f"дисперсия шума половины / (2σ²/n_t) в среднем {ratio.mean():.3f} ≈ 1")
    f = dgp(6, T)
    ser = {c: f[c].to_numpy() for c in SERIES_ORDER}
    X, names = lagged(ser, K)
    _, Xd, _ = se.design(f, se.Equation("S_mass", K, {"S_gov": tuple(range(1, K + 1)),
                                                     "S_blog": tuple(range(1, K + 1))}), hold=K)
    check(names == list(Xd.columns) and np.array_equal(X, Xd.to_numpy()), "лаговая матрица = se.design модуля")
    from statsmodels.regression.linear_model import OLS, WLS
    from statsmodels.sandbox.regression.gmm import IV2SLS
    y = ser["S_mass"][K:]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    hc3 = np.asarray(OLS(y, X).fit(cov_type="HC3").cov_params())
    check(np.allclose(cov_ols(X, y - X @ b, "HC3"), hc3, rtol=1e-8, atol=0), "HC3 = statsmodels")
    w = n["mass"][K:]
    wr = WLS(y, X, weights=w).fit()
    sw_ = np.sqrt(w)
    bw, *_ = np.linalg.lstsq(X * sw_[:, None], y * sw_, rcond=None)
    Vw = cov_ols(X * sw_[:, None], (y - X @ bw) * sw_, "classic")
    check(np.allclose(bw, wr.params, rtol=1e-8) and np.allclose(np.sqrt(np.diag(Vw)), wr.bse, rtol=1e-8),
          "WLS = statsmodels (коэффициенты и ошибки)")
    XA, _ = lagged(obs["A"], K)
    XB, _ = lagged(obs["B"], K)
    yo = obs["full"]["S_mass"][K:]
    ok = np.isfinite(XA).all(axis=1) & np.isfinite(XB).all(axis=1)
    bi, Vi = tsls(yo[ok], XA[ok], XB[ok])
    ivr = IV2SLS(yo[ok], XA[ok], XB[ok]).fit()
    check(np.allclose(bi, ivr.params, rtol=1e-8) and np.allclose(np.sqrt(np.diag(Vi)), ivr.bse, rtol=1e-6),
          "2SLS = statsmodels IV2SLS (коэффициенты и ошибки)")
    x1 = XA[ok][:, names.index("S_gov_L1")]
    z = XB[ok][:, 1:]
    fv = float(OLS(x1, np.column_stack([np.ones(len(x1)), z])).fit().fvalue)
    check(abs(sw_first_stage_f(x1[:, None], z)[0] / fv - 1) < 1e-8, f"F первого шага, один регрессор = F statsmodels ({fv:.2f})")
    keep = min_n_rows(n, K, 10.0)
    low = (n["government"] < 10) | (n["blogger"] < 10) | (n["mass"] < 10)
    brute = np.array([all(not low[s] for s in range(t - K, t + 1)) for t in range(K, T)])
    check(np.array_equal(keep, brute) and 0 < keep.sum() < len(keep), f"правило min-n: оставлено {keep.sum()} из {len(keep)}")
    wk = weekly(ser, n)
    dfw = pd.DataFrame({"w": np.arange(T) // 7, "n": n["mass"], "s": ser["S_mass"]})
    ref = (dfw.assign(ns=dfw["n"] * dfw["s"]).groupby("w")[["ns", "n"]].sum().pipe(lambda d: d["ns"] / d["n"])).to_numpy()
    check(np.allclose(wk["S_mass"], ref), "недельный ряд = взвешенное среднее pandas")
    flat = {k: np.full(274, 30.0) for k in n}
    r = noise_procedures(observe(dgp(7, 274), flat, sig, np.random.default_rng(8)), flat,
                         np.random.default_rng(9).standard_normal((5000, K)))
    check(set(r["est"]) >= {"ols", "wls", "iv_ab", "iv_avg", "iv_sym", "iv_minn", "ols_minn", "week"}
          and len(r["sw_f"]) == 3 * K and r["rows_kept"] == 274 - K,
          f"noise_procedures: все оценки, {len(r['sw_f'])} F первого шага, строк {r['rows_kept']}")


# Ряды из документов, коррекции затухания (E14; сетка - tests/_correction_mc.py)
LAYER_ORDER = ("government", "blogger", "mass")            # строки массивов 3 x T
SERIES_ORDER_LAYER = tuple(LAYER_SERIES[lay] for lay in LAYER_ORDER)   # S_gov, S_blog, S_mass
SIMEX_LAMBDAS = (0.5, 1.0, 1.5, 2.0)


def doc_series(day: np.ndarray, layer: np.ndarray, p: np.ndarray, q: np.ndarray, signal: np.ndarray,
               mu: np.ndarray, sigma: np.ndarray, rng, m: float = 1.0, mu_off: float = 0.0) -> dict:
    T = signal.shape[1]
    n = len(p)
    on = rng.random(n) < q
    S = np.where(on, mu[layer] + signal[layer, day], mu_off) + np.sqrt(m) * sigma[layer] * rng.standard_normal(n)
    key = layer * T + day
    size = 3 * T
    sp = np.bincount(key, p, size)
    R = np.bincount(key, p * S, size) / sp
    res = S - R[key]
    cnt = np.bincount(key, minlength=size)
    V = cnt / (cnt - 1) * np.bincount(key, p * p * res * res, size) / sp ** 2
    kh = key * 2 + (rng.random(n) < 0.5)
    sph = np.bincount(kh, p, 2 * size)
    AB = np.bincount(kh, p * S, 2 * size) / np.where(sph > 0, sph, np.nan)
    a = np.bincount(key, p * q, size) / sp
    shape = (3, T)
    return {"R": R.reshape(shape), "A": AB[0::2].reshape(shape), "B": AB[1::2].reshape(shape),
            "V": V.reshape(shape), "a": a.reshape(shape), "true": mu[:, None] + signal}


def as_series(arr: np.ndarray) -> dict:
    """Массив 3 x T -> словарь S_gov, S_blog, S_mass."""
    return {LAYER_SERIES[lay]: arr[i] for i, lay in enumerate(LAYER_ORDER)}


def split_half_reliability(A: np.ndarray, B: np.ndarray) -> float:
    """Надёжность ряда по половинам: r = corr(A, B) по дням, поправка Спирмена-Брауна 2r/(1+r)."""
    ok = np.isfinite(A) & np.isfinite(B)
    r = float(np.corrcoef(A[ok], B[ok])[0, 1])
    return 2 * r / (1 + r)


def eiv_mom(y: np.ndarray, X: np.ndarray, sigma_uu: np.ndarray) -> np.ndarray:
    """
    Метод моментов с известной дисперсией ошибок регрессоров (Fuller 1987): β = (Mxx - Σuu)⁻¹ Mxy по
    центрированным моментам; X - с константой в столбце 0, sigma_uu - дисперсии ошибок остальных столбцов.
    """
    Xc = X[:, 1:] - X[:, 1:].mean(axis=0)
    yc = y - y.mean()
    n = len(y)
    b = np.linalg.solve(Xc.T @ Xc / n - np.diag(sigma_uu), Xc.T @ yc / n)
    return np.concatenate([[y.mean() - X[:, 1:].mean(axis=0) @ b], b])


def simex(y: np.ndarray, X: np.ndarray, Vx: np.ndarray, rng, B: int = 20,
          lambdas: tuple = SIMEX_LAMBDAS) -> np.ndarray:
    lam = [0.0, *lambdas]
    est = [np.linalg.lstsq(X, y, rcond=None)[0]]
    sd = np.sqrt(Vx)
    for lm in lambdas:
        acc = np.zeros(X.shape[1])
        for _ in range(B):
            Xn = X.copy()
            Xn[:, 1:] += np.sqrt(lm) * sd * rng.standard_normal(sd.shape)
            acc += np.linalg.lstsq(Xn, y, rcond=None)[0]
        est.append(acc / B)
    coef = np.polyfit(np.array(lam), np.array(est), 2)        # 3 x k: a*λ² + b*λ + c
    return coef[0] - coef[1] + coef[2]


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


# Формы лагов и оцениваемые величины (E15; сетка - tests/_estimand_mc.py)
ALMON_DEG = 2
GEO_DECAY = 0.6


def lag_shape(name: str, K: int = LAG_RANGE) -> np.ndarray:
    """Нормированные (сумма 1) веса лагов 1..K: L<k> - всё на лаге k; U - поровну; G - геометрическое 0.6^(k-1)."""
    if name.startswith("L"):
        w = np.zeros(K)
        w[int(name[1:]) - 1] = 1.0
        return w
    if name == "U":
        return np.full(K, 1.0 / K)
    if name == "G":
        w = GEO_DECAY ** np.arange(K)
        return w / w.sum()
    raise ValueError(name)


def dgp_shapes(seed: int, T: int, w_gov: np.ndarray, w_blog: np.ndarray, rho: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = T + BURN
    eta, nu, eps = rng.normal(0, 0.2, n), rng.normal(0, 0.18, n), rng.normal(0, 0.15, n)
    gov, blog, mass = np.zeros(n), np.zeros(n), np.zeros(n)

    def lag(a, t, k):
        return a[t - k] if t >= k else 0.0

    u = 0.0
    for t in range(n):
        gov[t] = np.clip(0.6 * lag(gov, t, 1) + eta[t], -1, 1)
        blog[t] = np.clip(0.3 * lag(blog, t, 1) + 0.35 * lag(gov, t, 2) + nu[t], -1, 1)
        u = rho * u + eps[t]
        eff = sum(w_gov[k - 1] * lag(gov, t, k) + w_blog[k - 1] * lag(blog, t, k) for k in range(1, len(w_gov) + 1))
        mass[t] = np.clip(0.05 + eff + u, -1, 1)
    idx = pd.period_range(pd.Period(START, "D"), periods=T, freq="D")
    return pd.DataFrame({"S_gov": gov[BURN:], "S_blog": blog[BURN:], "S_mass": mass[BURN:]}, index=idx)


def almon_basis(K: int = LAG_RANGE, deg: int = ALMON_DEG) -> np.ndarray:
    """Базис полинома Альмона K x (deg+1): столбец j - (k - (K+1)/2)^j, k = 1..K."""
    k = np.arange(1, K + 1) - (K + 1) / 2
    return np.column_stack([k ** j for j in range(deg + 1)])


def to_almon(X: np.ndarray, names: list[str], K: int = LAG_RANGE) -> tuple[np.ndarray, list[str]]:
    """Из матрицы модели (g) - матрица Альмона: константа и лаги S_mass без ограничений, лаги S_gov и S_blog
    заменены на L*B (полином степени ALMON_DEG по лагу), столбцы <ряд>_A<j>."""
    B = almon_basis(K)
    keep = [i for i, c in enumerate(names) if not c.startswith(("S_gov_L", "S_blog_L"))]
    parts, out_names = [X[:, keep]], [names[i] for i in keep]
    for c in ("S_gov", "S_blog"):
        parts.append(X[:, [names.index(f"{c}_L{k}") for k in range(1, K + 1)]] @ B)
        out_names += [f"{c}_A{j}" for j in range(B.shape[1])]
    return np.hstack(parts), out_names


def estimands(b: np.ndarray, V: np.ndarray, names: list[str], model: str, K: int = LAG_RANGE) -> dict:
    """Оцениваемые величины по коэффициентам и их ковариации: C3 и C7 - суммы лаговых коэффициентов 1..3 и 1..K;"""
    kk = len(b)
    own = [names.index(f"S_mass_L{k}") for k in range(1, K + 1)]
    sel = {}
    if model == "g":
        for c in ("S_gov", "S_blog"):
            sel[c] = [names.index(f"{c}_L{k}") for k in range(1, K + 1)]
        lagmap = {c: np.eye(K) for c in sel}
    else:
        B = almon_basis(K)
        for c in ("S_gov", "S_blog"):
            sel[c] = [names.index(f"{c}_A{j}") for j in range(B.shape[1])]
        lagmap = {c: B for c in sel}
    out = {}
    for name, upto in (("C3", 3), ("C7", K)):
        vec = {}
        for c in sel:
            v = np.zeros(kk)
            v[sel[c]] = lagmap[c][:upto].sum(axis=0)
            vec[c] = v
        d = vec["S_blog"] - vec["S_gov"]
        out[name] = {"gov": float(vec["S_gov"] @ b), "blog": float(vec["S_blog"] @ b), "diff": float(d @ b),
                     "se_diff": float(np.sqrt(d @ V @ d))}
    s_own = float(b[own].sum())
    den = 1 - s_own
    c7 = {c: np.zeros(kk) for c in sel}
    for c in sel:
        c7[c][sel[c]] = lagmap[c].sum(axis=0)
    d7 = c7["S_blog"] - c7["S_gov"]
    diff = float(d7 @ b)
    grad = d7 / den
    grad[own] += diff / den ** 2
    out["LRM"] = {"gov": float(c7["S_gov"] @ b) / den, "blog": float(c7["S_blog"] @ b) / den, "diff": diff / den,
                  "se_diff": float(np.sqrt(grad @ V @ grad))}
    return out


def simex_models(y: np.ndarray, X: np.ndarray, Vx: np.ndarray, rng, transforms: list, B: int = 20,
                 lambdas: tuple = SIMEX_LAMBDAS) -> list[np.ndarray]:
    lam = [0.0, *lambdas]
    est = [[np.linalg.lstsq(f(X), y, rcond=None)[0]] for f in transforms]
    sd = np.sqrt(Vx)
    for lm in lambdas:
        acc = [None] * len(transforms)
        for _ in range(B):
            Xn = X.copy()
            Xn[:, 1:] += np.sqrt(lm) * sd * rng.standard_normal(sd.shape)
            for i, f in enumerate(transforms):
                bi = np.linalg.lstsq(f(Xn), y, rcond=None)[0]
                acc[i] = bi if acc[i] is None else acc[i] + bi
        for i in range(len(transforms)):
            est[i].append(acc[i] / B)
    out = []
    for e in est:
        coef = np.polyfit(np.array(lam), np.array(e), 2)
        out.append(coef[0] - coef[1] + coef[2])
    return out


# Разбавление и общее настроение off-topic (E16; сетка - tests/_dilution_mc.py)
MOOD_SD, EP_RATE, EP_LEN, EP_AMP = 0.2, 1 / 30, (3, 7), 0.4
TAU_THR, P_OFF, N_SAMPLE = 0.7, 0.05, 50


def mood_series(T: int, rho: float, rng, sd: float = MOOD_SD, ep_rate: float = EP_RATE, ep_len: tuple = EP_LEN,
                ep_amp: float = EP_AMP, burn: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """
    Общее настроение off-topic текстов всех слоёв: AR(1) с ρ и стационарным SD sd плюс эпизоды - в день с
    вероятностью ep_rate начинается эпизод длиной U{ep_len} дней и амплитудой ±ep_amp (знак случайный).
    """
    n = T + burn
    z = rng.standard_normal(n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * sd * z[t]
    x[0] = sd * z[0]
    ep = np.zeros(n)
    cover = np.zeros(n, dtype=int)
    starts = np.flatnonzero(rng.random(n) < ep_rate)
    lens = rng.integers(ep_len[0], ep_len[1] + 1, size=len(starts))
    signs = rng.choice([-1.0, 1.0], size=len(starts))
    for s0, ln, sg in zip(starts, lens, signs):
        ep[s0:s0 + ln] += sg * ep_amp
        cover[s0:s0 + ln] += 1
    return (x + ep)[burn:], cover[burn:]


def _carry(arr: np.ndarray) -> np.ndarray:
    """Пустые (NaN) дни <- последнее непустое значение; ведущие пустые <- первое непустое."""
    out = arr.copy()
    ok = np.isfinite(out)
    if not ok.any():
        return out
    idx = np.where(ok, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = out[idx]
    first = np.flatnonzero(ok)[0]
    out[:first] = arr[first]
    return out


def doc_series_mood(day: np.ndarray, layer: np.ndarray, p: np.ndarray, q: np.ndarray, signal: np.ndarray,
                    mu: np.ndarray, sigma: np.ndarray, mood: np.ndarray, rng, m: float = 1.0,
                    tau: float = TAU_THR, p_off: float = P_OFF, n_sample: int = N_SAMPLE) -> dict:
    """
    Ряды из документов, когда off-topic тексты несут общее настроение: S_i = μ_слоя + сигнал (on-topic) или
    mood[день] (off-topic) + √m*σ*e. Варианты (массивы 3 x T):
    """
    T = signal.shape[1]
    n = len(p)
    on = rng.random(n) < q
    S = np.where(on, mu[layer] + signal[layer, day], mood[day]) + np.sqrt(m) * sigma[layer] * rng.standard_normal(n)
    key = layer * T + day
    size = 3 * T

    def wmean(w, sel=None):
        if sel is None:
            return np.bincount(key, w * S, size) / np.bincount(key, w, size)
        num = np.bincount(key[sel], (w * S)[sel], size)
        den = np.bincount(key[sel], w[sel], size)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    sp, sp2 = np.bincount(key, p, size), np.bincount(key, p * p, size)
    s1 = np.bincount(key, 1 - p, size)
    a_hat = sp2 / sp
    b_hat = (sp - sp2) / s1
    R_p, R_1 = wmean(p), wmean(1 - p)
    deconv = ((1 - b_hat) * R_p - (1 - a_hat) * R_1) / (a_hat - b_hat)
    ones = np.ones(n)
    thr = wmean(ones, p >= tau)
    off = wmean(ones, p < p_off)
    idx0 = np.flatnonzero(p < p_off)
    order = np.lexsort((rng.random(len(idx0)), key[idx0]))
    ks = key[idx0][order]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    rank = np.arange(len(ks)) - np.repeat(starts, np.diff(np.r_[starts, len(ks)]))
    chosen = np.zeros(n, dtype=bool)
    chosen[idx0[order][rank < n_sample]] = True
    off_s = wmean(ones, chosen)
    shape = (3, T)
    thr_raw = thr.reshape(shape)
    # Перенос пустых дней - только для регрессоров; зависимая S_mass остаётся пустой (строка выпадает),
    # иначе перенос завысил бы коэффициент собственного лага.
    thr = np.vstack([_carry(r) for r in thr_raw])
    return {"plain": R_p.reshape(shape), "deconv": deconv.reshape(shape), "thr": thr,
            "thr_y": thr_raw[LAYER_ORDER.index("mass")].copy(), "thr_empty": np.isnan(thr_raw).sum(axis=1),
            "off": off.reshape(shape), "off_s": off_s.reshape(shape),
            "a_true": (np.bincount(key, p * q, size) / sp).reshape(shape), "ab_gap": (a_hat - b_hat).reshape(shape),
            "n_off": np.bincount(key, (p < p_off).astype(float), size).reshape(shape),
            "n_off_s": np.bincount(key, chosen.astype(float), size).reshape(shape),
            "true": mu[:, None] + signal}


def blog_test_c7(series: dict, Z: np.ndarray, controls: dict | None = None, K: int = LAG_RANGE,
                 y_raw: np.ndarray | None = None) -> dict:
    """
    Модель (g) на рядах series (+ лаги 1..K рядов-контролей); HC3: (g) max|t| по лагам S_blog с критическим
    значением по данным; C7 S_gov и S_blog, z-тест C7_blog = 0 и C7_blog - C7_gov = 0. y_raw - зависимая
    """
    X, names = lagged(series, K)
    if controls:
        Xc, nc = lagged(controls, K, tuple(controls))
        X, names = np.hstack([X, Xc[:, 1:]]), names + nc[1:]
    y = series["S_mass"][K:] if y_raw is None else y_raw[K:]
    keep = np.isfinite(y)
    X, y = X[keep], y[keep]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    V = cov_ols(X, y - X @ b, "HC3")
    ib = [names.index(f"S_blog_L{k}") for k in range(1, K + 1)]
    ig = [names.index(f"S_gov_L{k}") for k in range(1, K + 1)]
    Vb = V[np.ix_(ib, ib)]
    t = b[ib] / np.sqrt(np.diag(Vb))
    vb, vg = np.zeros(len(b)), np.zeros(len(b))
    vb[ib], vg[ig] = 1, 1
    d = vb - vg
    return {"gmax": bool(np.abs(t).max() > maxt_cv(Vb, Z)), "C7_gov": float(vg @ b), "C7_blog": float(vb @ b),
            "n_rows": int(len(y)),
            "z_blog": bool(abs(vb @ b) / np.sqrt(vb @ V @ vb) > 1.959964),
            "z_diff": bool(abs(d @ b) / np.sqrt(d @ V @ d) > 1.959964)}


# Тесты влияния блогеров и правило выбора (E17; сетка - tests/_blogtest_mc.py)
BLOG_TESTS = ("gmax", "wald", "c7", "almon_c7")    # этот порядок разрешает точное равенство в правиле
SIZE_MAX, TIE_MCSE, TIE_DEFAULT = 0.075, 2.0, "wald"


def blog_tests(series: dict, Z: np.ndarray, K: int = LAG_RANGE, alpha: float = 0.05) -> dict:
    """Четыре теста H0 «S_blog не влияет на S_mass» в модели (g): константа и лаги 1..K S_mass, S_gov, S_blog;"""
    n, k = len(series["S_mass"]) - K, 1 + len(SERIES_ORDER) * K
    if n <= k:
        raise ValueError(f"строк {max(n, 0)} при {k} регрессорах")
    X, names = lagged(series, K)
    y = np.asarray(series["S_mass"][K:], dtype=float)
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("ряды с пустыми или бесконечными значениями")
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    V = cov_ols(X, y - X @ b, "HC3")
    ib = [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]
    bb, Vb = b[ib], V[np.ix_(ib, ib)]
    t = bb / np.sqrt(np.diag(Vb))
    wald = float(bb @ np.linalg.solve(Vb, bb))
    c7, se7 = float(bb.sum()), float(np.sqrt(Vb.sum()))
    XA, nA = to_almon(X, names, K)
    bA, *_ = np.linalg.lstsq(XA, y, rcond=None)
    VA = cov_ols(XA, y - XA @ bA, "HC3")
    ia = [nA.index(f"S_blog_A{j}") for j in range(ALMON_DEG + 1)]
    w = almon_basis(K).sum(axis=0)                      # C7 = Σ_k (B*a)_k = (1′B)*a
    c7a, se7a = float(w @ bA[ia]), float(np.sqrt(w @ VA[np.ix_(ia, ia)] @ w))
    zc = stats.norm.ppf(1 - alpha / 2)
    return {"gmax": bool(np.abs(t).max() > maxt_cv(Vb, Z, alpha)), "wald": bool(wald > stats.chi2.ppf(1 - alpha, K)),
            "c7": bool(abs(c7) / se7 > zc), "almon_c7": bool(abs(c7a) / se7a > zc),
            "maxt": float(np.abs(t).max()), "wald_stat": wald, "C7_blog": c7, "z_c7": c7 / se7,
            "C7_blog_almon": c7a, "z_almon": c7a / se7a, "n_rows": int(len(y))}


def select_blog_test(size: dict, power: dict, R: int, size_max: float = SIZE_MAX, tie_mcse: float = TIE_MCSE,
                     default: str = TIE_DEFAULT, order: tuple = BLOG_TESTS) -> dict:
    """Правило выбора подтверждающего теста влияния блогеров (§11, решения 2026-10-14); применяется механически."""
    tests = list(size)
    if not tests or set(tests) != set(power) or R < 1:
        raise ValueError("пустой набор тестов, разные тесты в size и power или R < 1")
    cells_s, cells_p = set(size[tests[0]]), set(power[tests[0]])
    for k in tests:
        if not cells_s or not cells_p or set(size[k]) != cells_s or set(power[k]) != cells_p:
            raise ValueError(f"{k}: ячейки пусты или не совпадают")
        if not all(np.isfinite(v) and 0 <= v <= 1 for v in [*size[k].values(), *power[k].values()]):
            raise ValueError(f"{k}: доля пустая или вне [0, 1]")
    rank = {k: order.index(k) if k in order else len(order) for k in tests}
    max_size = {k: max(size[k].values()) for k in tests}
    maximin = {k: min(power[k].values()) for k in tests}
    passing = [k for k in tests if max_size[k] <= size_max + 1e-12]
    out = {"max_size": max_size, "maximin": maximin, "passing": passing, "size_max": size_max, "R": R}
    if not passing:
        sel = min(tests, key=lambda k: (max_size[k], -maximin[k], rank[k]))
        return {**out, "selected": sel, "size_failed": True, "best": None, "tie_set": [], "tie_width": None,
                "reason": "ни один тест не прошёл критерий размера: наименьший максимум размера"}
    best = min(passing, key=lambda k: (-maximin[k], max_size[k], rank[k]))
    p = maximin[best]
    width = tie_mcse * math.sqrt(p * (1 - p) / R)
    tie = [k for k in passing if maximin[k] >= p - width]
    sel = default if default in tie else best
    return {**out, "selected": sel, "size_failed": False, "best": best, "tie_set": tie, "tie_width": width,
            "reason": "в ничьей тест по умолчанию" if sel != best else "наибольший maximin"}


ALPHA = 0.05
# Доли отклонений в сводке ячейки сетки (ряд deconv и plain).
CHAIN_RATES = ("P1", "P2", "D", "P1nc", "chain", "holm_chain", "holm_direct", "delta_reject")
CHAIN_NULL_CONFIGS = ("N0", "N1", "N2", "N1f", "N2f")             # R1: размер цепочки
CHAIN_COMPONENT_NULLS = {"P2": ("N2", "N2f"), "P1": ("N1", "N1f")}  # R1: компонента, где другой путь ≠ 0
DIRECT_NULL_CONFIGS = ("M",)                                        # R2: размер прямого эффекта
# Стресс F = 0.60 (дополнение §11 2026-10-19): в R1-R2 не входит, превышения описываются отдельно.
STRESS_NULLS = {"chain": ("N1f6", "N2f6"), "P1": ("N1f6",), "P2": ("N2f6",)}
CHAIN_CONFIGS = ("N0", "N1", "N2", "P", "N1f", "N2f", "Pf", "M", "N1f6", "N2f6", "Pf6")


def dgp_chain(seed: int, T: int, w_p1: np.ndarray, w_fb: np.ndarray, w_gov: np.ndarray, w_blog: np.ndarray,
              rho: float = 0.0) -> pd.DataFrame:
    """Процесс цепочки (§11, 2026-10-19), k = 1..K:"""
    rng = np.random.default_rng(seed)
    n = T + BURN
    eta, nu, eps = rng.normal(0, 0.2, n), rng.normal(0, 0.18, n), rng.normal(0, 0.15, n)
    gov, blog, mass = np.zeros(n), np.zeros(n), np.zeros(n)
    K = len(w_gov)

    def lag(a, t, k):
        return a[t - k] if t >= k else 0.0

    u = 0.0
    for t in range(n):
        gov[t] = np.clip(0.6 * lag(gov, t, 1) + eta[t], -1, 1)
        into_blog = sum(w_p1[k - 1] * lag(gov, t, k) + w_fb[k - 1] * lag(mass, t, k) for k in range(1, K + 1))
        blog[t] = np.clip(0.3 * lag(blog, t, 1) + into_blog + nu[t], -1, 1)
        u = rho * u + eps[t]
        eff = sum(w_gov[k - 1] * lag(gov, t, k) + w_blog[k - 1] * lag(blog, t, k) for k in range(1, K + 1))
        mass[t] = np.clip(0.05 + eff + u, -1, 1)
    idx = pd.period_range(pd.Period(START, "D"), periods=T, freq="D")
    return pd.DataFrame({"S_gov": gov[BURN:], "S_blog": blog[BURN:], "S_mass": mass[BURN:]}, index=idx)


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
                boot_rng=None) -> dict:
    """
    Строки S_blog и S_mass VAR(K), МНК по уравнениям на общих регрессорах (константа и лаги 1..K S_mass,
    S_gov, S_blog), HC3:
    """
    n, k = len(series["S_mass"]) - K, 1 + len(SERIES_ORDER) * K
    if n <= k:
        raise ValueError(f"строк {max(n, 0)} при {k} регрессорах")
    X, names = lagged(series, K)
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


def chain_rule(cells: dict, size_max: float = SIZE_MAX) -> dict:
    """
    Правило решения симуляции цепочки (§11, R1-R2), механически, только ряд deconv; cells - {ячейка: {"config",
    "series": {"deconv": {показатель: доля}}}}.
    """
    if not cells:
        raise ValueError("нет ячеек")
    r1, r2, stress = [], [], []
    for key, c in cells.items():
        cfg = c.get("config")
        if cfg not in CHAIN_CONFIGS:
            raise ValueError(f"{key}: неизвестная конфигурация {cfg!r}")
        rates = {k: c["series"]["deconv"][k] for k in ("chain", "P1", "P2", "D")}   # только доли правила
        if not all(isinstance(v, (int, float)) and np.isfinite(v) and 0 <= v <= 1 for v in rates.values()):
            raise ValueError(f"{key}: доля пустая или вне [0, 1]")
        if cfg in CHAIN_NULL_CONFIGS:
            r1.append({"rate": rates["chain"], "cell": key, "what": "chain"})
        for comp, cfgs in CHAIN_COMPONENT_NULLS.items():
            if cfg in cfgs:
                r1.append({"rate": rates[comp], "cell": key, "what": comp})
        if cfg in DIRECT_NULL_CONFIGS:
            r2.append({"rate": rates["D"], "cell": key, "what": "D"})
        for what, cfgs in STRESS_NULLS.items():
            if cfg in cfgs:
                stress.append({"rate": rates[what], "cell": key, "what": what})

    def worst(items: list) -> dict | None:
        return max(items, key=lambda x: (x["rate"], x["cell"], x["what"])) if items else None

    fail1 = [x for x in r1 if x["rate"] > size_max + 1e-12]
    fail2 = [x for x in r2 if x["rate"] > size_max + 1e-12]
    return {"size_max": size_max, "R1_pass": bool(r1) and not fail1, "R1_max": worst(r1), "R1_failures": fail1,
            "R2_pass": bool(r2) and not fail2, "R2_max": worst(r2), "R2_failures": fail2,
            "stress_max": worst(stress), "stress_failures": [x for x in stress if x["rate"] > size_max + 1e-12]}


def chain_companion(w_p1: np.ndarray, w_fb: np.ndarray, w_gov: np.ndarray, w_blog: np.ndarray) -> np.ndarray:
    """
    Сопровождающая матрица линейной части dgp_chain (без клиппинга и константы; u - внешний шум): состояние
    (S_gov, S_blog, S_mass)_t, ..., (...)_{t-K+1}; верхний блок - A_1 ... A_K, ниже - единичная поддиагональ.
    """
    K = len(w_gov)
    C = np.zeros((3 * K, 3 * K))
    for k in range(1, K + 1):
        A = np.zeros((3, 3))
        A[1, 0], A[1, 2] = w_p1[k - 1], w_fb[k - 1]
        A[2, 0], A[2, 1] = w_gov[k - 1], w_blog[k - 1]
        if k == 1:
            A[0, 0], A[1, 1] = 0.6, 0.3
        C[:3, 3 * (k - 1):3 * k] = A
    C[3:, :-3] = np.eye(3 * K - 3)
    return C


def e15_estimand_parts() -> None:
    print("\n[E15] Формы лагов и оцениваемые величины: расчёты теста; сетка — tests/_estimand_mc.py")
    K = LAG_RANGE
    sh = {s: lag_shape(s) for s in ("L1", "L5", "U", "G")}
    check(all(abs(w.sum() - 1) < 1e-12 for w in sh.values()) and sh["L1"][0] == 1 and sh["L5"][4] == 1
          and np.all(np.diff(sh["G"]) < 0) and np.allclose(sh["U"], 1 / K), "формы лагов: сумма 1, L1/L5 точечные, G убывает, U ровная")
    wg, wb = 0.25 * lag_shape("L3"), 0.2 * lag_shape("L1")
    dshape, dbase = dgp_shapes(31, 200, wg, wb), dgp(31, 200, beta_blog=0.2)
    gap = float(np.abs(dshape.to_numpy() - dbase.to_numpy()).max())
    check(gap < 1e-12 and dshape.index.equals(dbase.index), f"dgp_shapes с лагами статьи = dgp() (до порядка сложения: {gap:.1e})")
    rng = np.random.default_rng(5)
    f = dgp(32, 274)
    ser = {c: f[c].to_numpy() for c in SERIES_ORDER}
    X, names = lagged(ser, K)
    Bm = almon_basis(K)
    a_true = {"S_gov": np.array([0.05, 0.01, -0.004]), "S_blog": np.array([0.03, -0.02, 0.002])}
    b_true = np.zeros(X.shape[1])
    b_true[0] = 0.1
    b_true[[names.index(f"S_mass_L{k}") for k in range(1, K + 1)]] = rng.normal(0, 0.05, K)
    for c, a in a_true.items():
        b_true[[names.index(f"{c}_L{k}") for k in range(1, K + 1)]] = Bm @ a
    y = X @ b_true
    XA, nA = to_almon(X, names)
    bA = np.linalg.lstsq(XA, y, rcond=None)[0]
    eg = estimands(b_true, np.eye(len(b_true)) * 1e-4, names, "g")
    ea = estimands(bA, np.eye(len(bA)) * 1e-4, nA, "almon")
    ok = all(abs(eg[e][k] - ea[e][k]) < 1e-9 for e in ("C3", "C7", "LRM") for k in ("gov", "blog", "diff"))
    true7 = {c: float((Bm @ a).sum()) for c, a in a_true.items()}
    true3 = {c: float((Bm @ a)[:3].sum()) for c, a in a_true.items()}
    check(ok and abs(eg["C7"]["gov"] - true7["S_gov"]) < 1e-12 and abs(eg["C3"]["blog"] - true3["S_blog"]) < 1e-12,
          f"Альмон: полиномиальные лаги восстановлены точно; C3, C7, LRM совпадают с моделью (g) (C7 gov {true7['S_gov']:.4f})")
    Arnd = rng.normal(0, 1, (len(b_true), len(b_true)))
    V = Arnd @ Arnd.T * 1e-3 / len(b_true)                    # общая ковариация: знак членов градиента важен
    own = [names.index(f"S_mass_L{k}") for k in range(1, K + 1)]
    b_lrm = b_true.copy()                                     # большая разность - член собственных лагов заметен
    b_lrm[[names.index(f"S_blog_L{k}") for k in range(1, K + 1)]] += 0.1
    b_lrm[own] = 0.06
    e0 = estimands(b_lrm, V, names, "g")

    def lrm_diff(bb):
        return estimands(bb, V, names, "g")["LRM"]["diff"]

    grad = np.array([(lrm_diff(b_lrm + 1e-6 * np.eye(len(b_lrm))[i]) - lrm_diff(b_lrm - 1e-6 * np.eye(len(b_lrm))[i])) / 2e-6
                     for i in range(len(b_lrm))])
    check(abs(e0["LRM"]["se_diff"] / np.sqrt(grad @ V @ grad) - 1) < 1e-6 and abs(e0["LRM"]["diff"] - e0["C7"]["diff"] / (1 - b_lrm[own].sum())) < 1e-12,
          f"LRM: значение и SE дельта-методом = численный градиент (разность {e0['LRM']['diff']:.3f})")
    Vx = np.full((X.shape[0], X.shape[1] - 1), 0.01)
    s1 = simex(y, X, Vx, np.random.default_rng(7), B=3)
    s2 = simex_models(y, X, Vx, np.random.default_rng(7), [lambda M: M], B=3)[0]
    check(np.allclose(s1, s2), "simex_models с тождественной моделью = simex")


def e16_dilution_parts() -> None:
    print("\n[E16] Настроение off-topic, деконволюция, порог, контроль: расчёты теста; сетка — tests/_dilution_mc.py")
    mo, cover = mood_series(200000, 0.8, np.random.default_rng(1), ep_rate=0.0)
    ac = float(np.corrcoef(mo[1:], mo[:-1])[0, 1])
    check(abs(mo.std() / MOOD_SD - 1) < 0.03 and abs(ac - 0.8) < 0.01 and cover.max() == 0,
          f"настроение AR(1): SD {mo.std():.3f} ≈ {MOOD_SD}, автокорреляция {ac:.3f} ≈ 0.8")
    mo2, cover2 = mood_series(5000, 0.5, np.random.default_rng(2))
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, (cover2 > 0).astype(int), 0])))[::2]
    check(cover2.max() >= 1 and runs.min() >= EP_LEN[0], f"эпизоды: есть, длина ≥ {EP_LEN[0]} дней (минимум {runs.min()})")
    rng = np.random.default_rng(3)
    T, n = 40, 12000
    day, layer = rng.integers(0, T, n), rng.integers(0, 3, n)
    p = np.where(rng.random(n) < 0.4, rng.uniform(0, 0.04, n), rng.uniform(0.04, 1, n))
    mu, sigma = np.array([0.4, -0.1, -0.6]), np.array([0.5, 0.3, 0.6])
    signal = rng.normal(0, 0.2, (3, T))
    mood = rng.normal(0, 0.3, T)
    r = doc_series_mood(day, layer, p, p, signal, mu, sigma, mood, np.random.default_rng(4))
    r0 = doc_series(day, layer, p, p, signal, mu, sigma, np.random.default_rng(4))
    no_mood = doc_series_mood(day, layer, p, p, signal, mu, sigma, np.zeros(T), np.random.default_rng(4))
    check(np.allclose(no_mood["plain"], r0["R"]), "без настроения plain = doc_series (тот же порядок случайных чисел)")
    rng2 = np.random.default_rng(4)
    on = rng2.random(n) < p
    S = np.where(on, mu[layer] + signal[layer, day], mood[day]) + sigma[layer] * rng2.standard_normal(n)
    df = pd.DataFrame({"k": layer * T + day, "S": S, "p": p})
    thr_ref = df[df["p"] >= TAU_THR].groupby("k")["S"].mean()
    off_ref = df[df["p"] < P_OFF].groupby("k")["S"].mean()
    check(np.allclose(r["thr"].ravel()[thr_ref.index], thr_ref.to_numpy()) and np.allclose(r["off"].ravel()[off_ref.index], off_ref.to_numpy()),
          "порог и контроль off-topic = невзвешенные средние pandas")
    pool = df[df["p"] < P_OFF].groupby("k").size().reindex(range(3 * T), fill_value=0).to_numpy()
    check(np.array_equal(r["n_off_s"].ravel(), np.minimum(pool, N_SAMPLE).astype(float)) and np.array_equal(r["n_off"].ravel(), pool.astype(float)),
          f"выборочный контроль: min({N_SAMPLE}, N) документов слой-дня")
    th = np.array([np.nan, 1.0, np.nan, np.nan, 2.0, np.nan])
    check(np.array_equal(_carry(th), np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])), "перенос пустых дней порогового ряда")
    p_e = p.copy()
    p_e[(layer == 2) & (day == 20)] = np.minimum(p_e[(layer == 2) & (day == 20)], TAU_THR - 0.01)
    re = doc_series_mood(day, layer, p_e, p_e, signal, mu, sigma, mood, np.random.default_rng(4))
    Kk = LAG_RANGE
    fit_e = blog_test_c7(as_series(re["thr"]), np.random.default_rng(9).standard_normal((2000, Kk)), y_raw=re["thr_y"])
    check(np.isnan(re["thr_y"][20]) and re["thr"][2, 20] == re["thr"][2, 19] and re["thr_empty"][2] == 1
          and fit_e["n_rows"] == T - Kk - 1,
          f"порог: пустой день S_mass — регрессор перенесён, строка зависимой выпала ({fit_e['n_rows']} из {T - Kk})")
    sims = np.array([doc_series_mood(day, layer, p, p, signal, mu, sigma, mood, np.random.default_rng(100 + i))
                     ["deconv"][:, 7] for i in range(1500)])
    target = mu + signal[:, 7]
    se_ = sims.std(axis=0) / np.sqrt(len(sims))
    check(np.all(np.abs(sims.mean(axis=0) - target) < 4 * se_),
          f"деконволюция при калиброванном p: среднее {np.round(sims.mean(axis=0), 3)} ≈ on-topic {np.round(target, 3)}")


def e17_blogtest_parts() -> None:
    print("\n[E17] Тесты влияния блогеров, правило выбора, ячейки сетки; сетка — tests/_blogtest_mc.py")
    import statsmodels.api as sm
    K = LAG_RANGE
    f = dgp(41, 274, beta_blog=0.2)
    ser = {c: f[c].to_numpy() for c in SERIES_ORDER}
    Z = np.random.default_rng(41).standard_normal((5000, K))
    r = blog_tests(ser, Z)
    # Независимый расчёт: statsmodels, HC3; Вальд и контраст суммы строятся здесь, не из модуля.
    X, names = lagged(ser, K)
    y = ser["S_mass"][K:]
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    ib = [names.index(f"S_blog_L{k}") for k in range(1, K + 1)]
    Rm = np.zeros((K, X.shape[1]))
    Rm[np.arange(K), ib] = 1.0
    wt = fit.wald_test(Rm, use_f=False, scalar=True)
    tt = fit.t_test(Rm.sum(axis=0))
    check(abs(r["wald_stat"] / float(wt.statistic) - 1) < 1e-8 and r["wald"] == (float(wt.pvalue) < 0.05)
          and abs(r["z_c7"] - float(np.ravel(tt.tvalue)[0])) < 1e-8 and abs(r["C7_blog"] - fit.params[ib].sum()) < 1e-12,
          f"Вальд, C7 и их HC3 = statsmodels (χ² {float(wt.statistic):.2f}, z C7 {r['z_c7']:.2f})")
    XA, nA = to_almon(X, names, K)
    fitA = sm.OLS(y, XA).fit(cov_type="HC3")
    ia = [nA.index(f"S_blog_A{j}") for j in range(ALMON_DEG + 1)]
    Bm = almon_basis(K)
    beta = Bm @ fitA.params[ia]                                # лаговые коэффициенты, затем их сумма
    se_beta = float(np.sqrt(np.ones(K) @ (Bm @ fitA.cov_params()[np.ix_(ia, ia)] @ Bm.T) @ np.ones(K)))
    check(abs(r["C7_blog_almon"] - beta.sum()) < 1e-10 and abs(r["z_almon"] - beta.sum() / se_beta) < 1e-8,
          f"C7 Альмона и его HC3 = сумма лаговых коэффициентов statsmodels (z {r['z_almon']:.2f})")
    same = 0
    for s in range(30):
        fs = dgp(4100 + s, 274, beta_blog=0.05)
        ss = {c: fs[c].to_numpy() for c in SERIES_ORDER}
        Zs = np.random.default_rng(s).standard_normal((2000, K))
        a, b = blog_tests(ss, Zs), blog_test_c7(ss, Zs)
        same += (a["gmax"] == b["gmax"]) and (a["c7"] == b["z_blog"]) and abs(a["C7_blog"] - b["C7_blog"]) < 1e-12
    check(same == 30, f"max|t| и z-тест C7 совпадают с blog_test_c7 (E16) в {same} из 30 повторений")
    # Ряды без шума, влияние госорганов ≠ 0 (U, 0.25): размер <= 0.05 + 4 биномиальных SD при R = 300.
    rej = {k: 0 for k in BLOG_TESTS}
    mismatch = 0
    for s in range(R_PROC):
        fs = dgp_shapes(9000 + s, 274, 0.25 * lag_shape("U"), np.zeros(K))
        rr = blog_tests({c: fs[c].to_numpy() for c in SERIES_ORDER}, np.random.default_rng(s).standard_normal((2000, K)))
        for k in BLOG_TESTS:
            rej[k] += rr[k]
        # Табличные критические значения: χ²(7; 0.95) = 14.0671, z(0.975) = 1.95996.
        mismatch += (rr["wald"] != (rr["wald_stat"] > 14.0671)) + (rr["c7"] != (abs(rr["z_c7"]) > 1.95996)) \
            + (rr["almon_c7"] != (abs(rr["z_almon"]) > 1.95996))
    check(mismatch == 0, f"решения Вальда и z-тестов = табличные χ²(7) 14.0671 и z 1.960 (расхождений {mismatch} из {3 * R_PROC})")
    size = {k: v / R_PROC for k, v in rej.items()}
    bound = 0.05 + 4 * math.sqrt(0.05 * 0.95 / R_PROC)
    check(all(v <= bound for v in size.values()), f"размер без шума при влиянии госорганов ≤ {bound:.3f}: {size}")
    # Мощность без шума при β2 = 0.45 на лаге 1 (процесс статьи): SD C7 ~ 0.115 -> z ~ 3.9 -> >= 0.90 у всех.
    pw = {k: 0 for k in BLOG_TESTS}
    for s in range(100):
        fs = dgp(9500 + s, 274, beta_blog=0.45)
        rr = blog_tests({c: fs[c].to_numpy() for c in SERIES_ORDER}, np.random.default_rng(s).standard_normal((2000, K)))
        for k in BLOG_TESTS:
            pw[k] += rr[k]
    power = {k: v / 100 for k, v in pw.items()}
    check(all(v >= 0.90 for v in power.values()), f"мощность без шума при β2 = 0.45 ≥ 0.90: {power}")
    MC["blog_tests_noise_free"] = {"size_gov_U": size, "power_beta045": power, "replications": [R_PROC, 100]}
    short = {c: ser[c][:K + 10] for c in SERIES_ORDER}
    empty = {c: np.array([]) for c in SERIES_ORDER}
    bad = {c: ser[c].copy() for c in SERIES_ORDER}
    bad["S_blog"][50] = np.nan
    msgs = [raises(blog_tests, x, Z) for x in (short, empty, bad)]
    check(all(m is not None and m.startswith("ValueError") for m in msgs), f"короткий, пустой ряд и NaN → ValueError ({msgs})")

    # Правило выбора: ожидаемые исходы записаны здесь вручную.
    def sel(size_, power_, **kw):
        return select_blog_test(size_, power_, 1000, **kw)

    a = sel({"gmax": {"n1": .05, "n2": .06, "n3": .07}, "wald": {"n1": .05, "n2": .075, "n3": .05},
             "c7": {"n1": .05, "n2": .076, "n3": .05}, "almon_c7": {"n1": .04, "n2": .05, "n3": .05}},
            {"gmax": {"p1": .9, "p2": .2, "p3": .5}, "wald": {"p1": .5, "p2": .45, "p3": .48},
             "c7": {"p1": .9, "p2": .9, "p3": .9}, "almon_c7": {"p1": .6, "p2": .55, "p3": .7}})
    check(sorted(a["passing"]) == ["almon_c7", "gmax", "wald"] and a["selected"] == "almon_c7" and not a["size_failed"],
          "правило: размер 0.075 проходит, 0.076 — нет; выбран лучший maximin вне ничьей с Вальдом (almon_c7)")
    b = sel({k: {"n1": .05, "n2": .05} for k in BLOG_TESTS},
            {"gmax": {"p1": .95, "p2": .30}, "wald": {"p1": .50, "p2": .47}, "c7": {"p1": .49, "p2": .49},
             "almon_c7": {"p1": .40, "p2": .45}})
    check(b["best"] == "c7" and b["selected"] == "wald" and sorted(b["tie_set"]) == ["c7", "wald"]
          and abs(b["tie_width"] - 2 * math.sqrt(.49 * .51 / 1000)) < 1e-12,
          f"правило: Вальд в пределах 2 MCSE от лучшего maximin (0.47 против 0.49, ширина {b['tie_width']:.4f}) → Вальд")
    c = sel({"gmax": {"n1": .05}, "wald": {"n1": .08}, "c7": {"n1": .05}, "almon_c7": {"n1": .05}},
            {"gmax": {"p1": .2}, "wald": {"p1": .6}, "c7": {"p1": .49}, "almon_c7": {"p1": .48}})
    check(c["selected"] == "c7" and "wald" not in c["passing"] and sorted(c["tie_set"]) == ["almon_c7", "c7"],
          "правило: Вальд не прошёл размер — в ничьей выбран лучший maximin (c7)")
    d = sel({"gmax": {"n1": .09, "n2": .20}, "wald": {"n1": .08, "n2": .12}, "c7": {"n1": .10, "n2": .11},
             "almon_c7": {"n1": .13, "n2": .09}},
            {"gmax": {"p1": .9}, "wald": {"p1": .3}, "c7": {"p1": .3}, "almon_c7": {"p1": .3}})
    check(d["selected"] == "c7" and d["size_failed"] and d["passing"] == [],
          "правило: никто не прошёл — наименьший максимум размера (c7, 0.11), флаг size_failed")
    e = sel({"gmax": {"n1": .06}, "almon_c7": {"n1": .04}}, {"gmax": {"p1": .5}, "almon_c7": {"p1": .5}})
    check(e["selected"] == "almon_c7", "правило: точное равенство maximin — меньший максимум размера")
    errs = [raises(select_blog_test, {}, {}, 1000),
            raises(select_blog_test, {"wald": {"n1": .05}}, {"wald": {"p1": .5}, "c7": {"p1": .5}}, 1000),
            raises(select_blog_test, {"wald": {"n1": .05}, "c7": {"n2": .05}}, {"wald": {"p1": .5}, "c7": {"p1": .5}}, 1000),
            raises(select_blog_test, {"wald": {"n1": float("nan")}}, {"wald": {"p1": .5}}, 1000),
            raises(select_blog_test, {"wald": {"n1": .05}}, {"wald": {"p1": 1.2}}, 1000)]
    check(all(m is not None and m.startswith("ValueError") for m in errs),
          "правило: пусто, разные тесты, разные ячейки, NaN, доля > 1 → ValueError")

    import _blogtest_mc as bm
    cl = {c["key"]: c for c in bm.cells()}
    shapes, cals = ("L1", "L5", "U", "G"), ("calibrated", "v0_pattern")
    want = {f"null_gov{s}_{k}" for s in shapes for k in cals} | {f"power_{s}_{k}" for s in shapes for k in cals}
    nulls = [c for c in cl.values() if c["kind"] == "null"]
    powers = [c for c in cl.values() if c["kind"] == "power"]
    check(set(cl) == want and len(cl) == 16
          and all(c["total_blog"] == 0 and c["total_gov"] == 0.25 for c in nulls)
          and {(c["shape_gov"], c["calibration"]) for c in nulls} == {(s, k) for s in shapes for k in cals}
          and all(c["total_blog"] == 0.20 and c["total_gov"] == 0.25 and c["shape_gov"] == c["shape_blog"] for c in powers),
          "ячейки сетки = решения §11: 4 формы госорганов × 2 калибровки в нуле, форма госорганов = форме блогеров в мощности")
    check(bm.CALIB["calibrated"] == 1.0 and abs(bm.CALIB["v0_pattern"] - 0.675) < 0.001 and bm.RHO == 0.8
          and bm.M == 1.0 and bm.REPS == 1000 and bm.T == 274 and bm.SERIES == ("plain", "deconv"),
          f"параметры сетки: v0 {bm.CALIB['v0_pattern']:.4f}, ρ {bm.RHO}, m {bm.M}, R {bm.REPS}, T {bm.T}")
    fake = {}
    for key, c in cl.items():
        fake[key] = {"kind": c["kind"], "series": {"plain": {k: 0.5 for k in BLOG_TESTS},
                                                   "deconv": {k: (0.05 if c["kind"] == "null" else 0.4) for k in BLOG_TESTS}}}
    si, po = bm.rule_inputs(fake)
    check(set(si) == set(BLOG_TESTS) and all(set(v) == {c["key"] for c in nulls} and set(v.values()) == {0.05} for v in si.values())
          and all(set(v) == {c["key"] for c in powers} and set(v.values()) == {0.4} for v in po.values()),
          "входы правила: только ряд deconv, размер — нулевые ячейки, мощность — ячейки мощности; plain не попадает")


def e18_chain_parts() -> None:
    print("\n[E18] Двухшаговая цепочка: процесс, тесты путей, IUT, Holm, произведение, правило; сетка — tests/_chain_mc.py")
    import statsmodels.api as sm
    K = LAG_RANGE
    z0 = np.zeros(K)
    # Процесс: при пути 1 = 0.35 на лаге 2 и без обратной связи - ровно ряды dgp_shapes (те же сиды).
    same = 0
    for s, (wg, wb) in enumerate(((0.25 * lag_shape("L3"), 0.20 * lag_shape("L1")), (0.25 * lag_shape("U"), z0),
                                  (z0, 0.45 * lag_shape("G")))):
        a = dgp_chain(7100 + s, 274, 0.35 * lag_shape("L2"), z0, wg, wb)
        b = dgp_shapes(7100 + s, 274, wg, wb)
        same += a.equals(b)
    check(same == 3, f"dgp_chain при пути 1 = 0.35·L2 и F = 0 = dgp_shapes ({same} из 3 процессов)")
    # Длинный ряд без шума: МНК уравнения S_blog восстанавливает путь 1 и обратную связь (statsmodels).
    w1, wf = 0.35 * lag_shape("U"), 0.30 * lag_shape("G")
    f = dgp_chain(7200, 20000, w1, wf, 0.25 * lag_shape("U"), 0.20 * lag_shape("U"))
    ser = {c: f[c].to_numpy() for c in SERIES_ORDER}
    X, names = lagged(ser, K)
    fit = sm.OLS(ser["S_blog"][K:], X).fit()
    got1 = np.array([fit.params[names.index(f"S_gov_L{j}")] for j in range(1, K + 1)])
    gotf = np.array([fit.params[names.index(f"S_mass_L{j}")] for j in range(1, K + 1)])
    own = fit.params[names.index("S_blog_L1")]
    check(np.abs(got1 - w1).max() < 0.03 and np.abs(gotf - wf).max() < 0.03 and abs(own - 0.3) < 0.03,
          f"T = 20000: путь 1 и обратная связь восстановлены (макс. отклонение {np.abs(got1 - w1).max():.3f}, "
          f"{np.abs(gotf - wf).max():.3f}; собственный лаг {own:.3f})")

    # Тесты на одном ряду против независимого расчёта (statsmodels, HC3).
    f = dgp_chain(7300, 274, 0.35 * lag_shape("L1"), 0.30 * lag_shape("G"), 0.25 * lag_shape("U"), 0.20 * lag_shape("L1"))
    ser = {c: f[c].to_numpy() for c in SERIES_ORDER}
    Z = np.random.default_rng(73).standard_normal((5000, K))
    r = chain_tests(ser, Z)
    X, names = lagged(ser, K)
    ig = [names.index(f"S_gov_L{j}") for j in range(1, K + 1)]
    ib = [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]
    fb = sm.OLS(ser["S_blog"][K:], X).fit(cov_type="HC3")
    fm = sm.OLS(ser["S_mass"][K:], X).fit(cov_type="HC3")
    Xn, nn = lagged(ser, K, ("S_gov", "S_blog"))
    fn = sm.OLS(ser["S_blog"][K:], Xn).fit(cov_type="HC3")
    ign = [nn.index(f"S_gov_L{j}") for j in range(1, K + 1)]
    check(abs(r["P1_maxt"] - np.abs(fb.tvalues[ig]).max()) < 1e-8 and abs(r["P2_maxt"] - np.abs(fm.tvalues[ib]).max()) < 1e-8
          and abs(r["D_maxt"] - np.abs(fm.tvalues[ig]).max()) < 1e-8
          and abs(r["P1nc_maxt"] - np.abs(fn.tvalues[ign]).max()) < 1e-8
          and abs(r["C7_P1"] - fb.params[ig].sum()) < 1e-12 and abs(r["C7_P2"] - fm.params[ib].sum()) < 1e-12,
          f"max|t| P1, P2, D, P1 без S_mass и суммы C7 = statsmodels HC3 (P1 {r['P1_maxt']:.2f}, P2 {r['P2_maxt']:.2f})")

    def pval(fit_, idx):
        """p max|t| независимо: корреляция HC3 из statsmodels, свой разложение Холецкого, те же Z."""
        Vb = fit_.cov_params()[np.ix_(idx, idx)]
        d = np.sqrt(np.diag(Vb))
        mz = np.abs(Z @ np.linalg.cholesky(Vb / np.outer(d, d)).T).max(axis=1)
        return float((mz >= np.abs(fit_.tvalues[idx]).max()).mean())
    check(abs(r["P1_p"] - pval(fb, ig)) < 1e-12 and abs(r["P2_p"] - pval(fm, ib)) < 1e-12
          and abs(r["D_p"] - pval(fm, ig)) < 1e-12,
          f"p max|t| = доле max|z| ≥ max|t| по корреляции statsmodels (p1 {r['P1_p']:.3f}, p2 {r['P2_p']:.3f}, pD {r['D_p']:.3f})")
    n = X.shape[0]
    XtXi = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = np.column_stack([fb.resid, fm.resid]) / (1 - h)[:, None]
    meat = sum(np.kron(np.outer(Ut[i], Ut[i]), np.outer(X[i], X[i])) for i in range(n))
    Iinv = np.kron(np.eye(2), XtXi)
    Vs = Iinv @ meat @ Iinv
    g = np.zeros(2 * X.shape[1])
    g[ig] = fm.params[ib].sum()
    g[[X.shape[1] + j for j in ib]] = fb.params[ig].sum()
    se_theta = math.sqrt(g @ Vs @ g)
    check(abs(r["theta"] - fb.params[ig].sum() * fm.params[ib].sum()) < 1e-12 and abs(r["z_delta"] - r["theta"] / se_theta) < 1e-8,
          f"произведение C7_P1·C7_P2 и z дельта-метода = расчёту SUR по строкам (z {r['z_delta']:.2f})")
    # IUT и Holm на этом ряду.
    check(r["chain"] == (r["P1"] and r["P2"]) and r["p_chain"] == max(r["P1_p"], r["P2_p"])
          and (r["holm_chain"], r["holm_direct"]) == holm2(r["p_chain"], r["D_p"]),
          "цепочка = P1 и P2 (IUT), p цепочки = max(p1, p2), Holm по {цепочка, прямой эффект}")
    # P2 = выбранный тест блогеров (gmax модели (g)) на тех же рядах и Z.
    agree, consistent = 0, 0
    for s in range(30):
        fs = dgp_chain(7400 + s, 274, 0.35 * lag_shape("L2"), z0, 0.25 * lag_shape("L3"), 0.05 * lag_shape("L1"))
        ss = {c: fs[c].to_numpy() for c in SERIES_ORDER}
        Zs = np.random.default_rng(s).standard_normal((2000, K))
        rr = chain_tests(ss, Zs)
        agree += rr["P2"] == blog_tests(ss, Zs)["gmax"]
    check(agree == 30, f"P2 = gmax blog_tests (выбранный тест) в {agree} из 30 повторений")
    # Бутстрэп: оба уравнения на одних строках; длина блока - максимум правила по трём рядам.
    rb = chain_tests(ser, Z, B=25, boot_rng=np.random.default_rng(5))
    blen = max(1, int(np.ceil(max(pw_block_length(ser[c]) for c in SERIES_ORDER))))
    rng = np.random.default_rng(5)
    Yb, Ym = ser["S_blog"][K:], ser["S_mass"][K:]
    draws = []
    for _ in range(25):
        ix = cbb_index(n, blen, rng)
        bb = np.linalg.lstsq(X[ix], Yb[ix], rcond=None)[0]
        bm = np.linalg.lstsq(X[ix], Ym[ix], rcond=None)[0]
        draws.append(bb[ig].sum() * bm[ib].sum())
    lo, hi = np.quantile(draws, [0.025, 0.975])
    check(rb["block_length"] == blen and abs(rb["boot_lo"] - lo) < 1e-10 and abs(rb["boot_hi"] - hi) < 1e-10
          and rb["boot_reject"] == (not lo <= 0 <= hi),
          f"CBB произведения: блок {blen}, оба уравнения на одних строках, перцентильный интервал = пересчёту")

    # Без шума: размер путей <= 0.05 + 4 биномиальных SD (R = 300), мощность при сильных эффектах.
    bound = 0.05 + 4 * math.sqrt(0.05 * 0.95 / R_PROC)
    U_, G_ = lag_shape("U"), lag_shape("G")
    nulls = {"P2 при пути 2 = 0 (N2)": (0.35 * U_, z0, 0.25 * U_, z0, "P2"),
             "P1 при пути 1 = 0 (N1)": (z0, z0, 0.25 * U_, 0.20 * U_, "P1"),
             "P1 при пути 1 = 0 и обратной связи (N1f)": (z0, 0.30 * G_, 0.25 * U_, 0.20 * U_, "P1"),
             "D при прямом эффекте 0 (M)": (0.35 * U_, z0, z0, 0.20 * U_, "D")}
    size, mism, nc = {}, 0, 0
    for label, (a1, ff, gg, b2, key) in nulls.items():
        rej = 0
        for s in range(R_PROC):
            fs = dgp_chain(7500 + s, 274, a1, ff, gg, b2)
            rr = chain_tests({c: fs[c].to_numpy() for c in SERIES_ORDER}, np.random.default_rng(s).standard_normal((2000, K)))
            rej += rr[key]
            mism += sum(rr[k] != (rr[f"{k}_p"] < ALPHA) for k in ("P1", "P2", "D"))
            if key == "P1" and ff.any():
                nc += rr["P1nc"]
        size[label] = rej / R_PROC
    check(all(v <= bound for v in size.values()), f"размер без шума ≤ {bound:.3f}: {size}")
    check(mism <= 6, f"решение max|t| > критического = (p < 0.05) почти всегда (расхождений {mism} из {3 * 4 * R_PROC})")
    power = {}
    for label, (a1, b2, key) in {"P1, путь 1 = 0.35·L1": (0.35, 0.0, "P1"), "P2, путь 2 = 0.45·L1": (0.35, 0.45, "P2"),
                                 "цепочка, 0.35·L1 и 0.45·L1": (0.35, 0.45, "chain")}.items():
        hit = 0
        for s in range(100):
            fs = dgp_chain(7800 + s, 274, a1 * lag_shape("L1"), z0, 0.25 * lag_shape("L3"), b2 * lag_shape("L1"))
            hit += chain_tests({c: fs[c].to_numpy() for c in SERIES_ORDER},
                               np.random.default_rng(s).standard_normal((2000, K)))[key]
        power[label] = hit / 100
    check(all(v >= 0.85 for v in power.values()), f"мощность без шума ≥ 0.85: {power}")
    MC["chain_noise_free"] = {"size": size, "power": power, "P1_without_mass_controls_N1f": nc / R_PROC,
                              "replications": [R_PROC, 100]}
    print(f"  (наблюдение) P1 без лагов S_mass в N1f без шума: доля отклонений {nc / R_PROC:.3f}")
    short = {c: ser[c][:K + 10] for c in SERIES_ORDER}
    empty = {c: np.array([]) for c in SERIES_ORDER}
    bad = {c: ser[c].copy() for c in SERIES_ORDER}
    bad["S_gov"][40] = np.nan
    msgs = [raises(chain_tests, x, Z) for x in (short, empty, bad)]
    msgs += [raises(holm2, float("nan"), 0.1), raises(holm2, 0.1, 1.5), raises(holm2, -0.1, 0.1)]
    check(all(m is not None and m.startswith("ValueError") for m in msgs),
          f"короткий, пустой ряд, NaN; p NaN, > 1, < 0 → ValueError ({msgs})")

    # Holm и правило решения: ожидаемые исходы записаны вручную.
    cases = {(0.01, 0.04): (True, True), (0.03, 0.04): (False, False), (0.02, 0.06): (True, False),
             (0.06, 0.02): (False, True), (0.025, 0.05): (True, True), (0.04, 0.01): (True, True)}
    got = {k: holm2(*k) for k in cases}
    check(got == cases, f"Holm для двух гипотез: меньшее p против 0.025, затем большее против 0.05 ({got})")

    def cell(cfg, **rates):
        return {"config": cfg, "series": {"plain": {k: 0.9 for k in CHAIN_RATES}, "deconv": {k: rates.get(k, 0.05) for k in CHAIN_RATES}}}
    base = {f"{c}_{s}": cell(c) for c in ("N0", "N1", "N2", "N1f", "N2f", "P", "Pf", "M") for s in ("L1", "U")}
    ok = chain_rule(base)
    check(ok["R1_pass"] and ok["R2_pass"] and not ok["R1_failures"], "правило: всё ≤ 0.075 → R1 и R2 проходят; plain не учитывается")
    edge = dict(base, N2_U=cell("N2", chain=0.075, P2=0.075))
    t1 = dict(base, N1_L1=cell("N1", chain=0.076))
    t2 = dict(base, N2f_U=cell("N2f", chain=0.05, P2=0.08))
    t3 = dict(base, M_L1=cell("M", D=0.09))
    t4 = dict(base, P_U=cell("P", chain=0.9, P2=0.2, D=0.2), N0_L1=cell("N0", P1=0.3, P2=0.3))
    e, a1_, a2_, a3_, a4_ = (chain_rule(x) for x in (edge, t1, t2, t3, t4))
    check(e["R1_pass"] and not a1_["R1_pass"] and a1_["R1_max"]["cell"] == "N1_L1" and a1_["R1_max"]["what"] == "chain",
          "правило: 0.075 проходит, 0.076 цепочки в N1 — нет, названы ячейка и показатель")
    check(not a2_["R1_pass"] and a2_["R1_max"] == {"rate": 0.08, "cell": "N2f_U", "what": "P2"},
          "правило: P2 0.08 в N2f при цепочке 0.05 — R1 не проходит (компонента)")
    check(a3_["R1_pass"] and not a3_["R2_pass"] and a3_["R2_max"]["cell"] == "M_L1",
          "правило: прямой эффект 0.09 в M — R2 не проходит, R1 не затронут")
    check(a4_["R1_pass"] and a4_["R2_pass"],
          "правило: ячейки мощности и компоненты вне своих нулей (P1, P2 в N0) не входят в критерий")
    full = {k: {**v, "series": {**v["series"], "deconv": {**v["series"]["deconv"], "mcse": {"chain": 0.007},
                                                         "theta": {"median": 0.03, "sd": None}, "n_rows": 267}}}
            for k, v in base.items()}
    check(raises(chain_rule, full) is None and chain_rule(full)["R1_pass"],
          "правило читает только доли: MCSE, медианы и n_rows сводки сетки не мешают")
    errs = [raises(chain_rule, {}), raises(chain_rule, dict(base, X=cell("Q"))),
            raises(chain_rule, dict(base, N1_L1=cell("N1", chain=float("nan")))),
            raises(chain_rule, dict(base, N1_L1=cell("N1", chain=1.2)))]
    check(all(m is not None and m.startswith("ValueError") for m in errs),
          "правило: пусто, неизвестная конфигурация, NaN, доля > 1 → ValueError")

    # Стресс F = 0.60 (дополнение 2026-10-19): в R1-R2 не входит, описывается отдельно.
    st_ = chain_rule(dict(base, N1f6_U=cell("N1f6", chain=0.2, P1=0.3), N2f6_L1=cell("N2f6", P2=0.09), Pf6_U=cell("Pf6")))
    check(st_["R1_pass"] and st_["R2_pass"] and st_["stress_max"] == {"rate": 0.3, "cell": "N1f6_U", "what": "P1"}
          and {(x["cell"], x["what"]) for x in st_["stress_failures"]} == {("N1f6_U", "chain"), ("N1f6_U", "P1"),
                                                                           ("N2f6_L1", "P2")},
          "правило: ячейки стресса F = 0.60 не влияют на R1–R2, их превышения перечислены отдельно")

    # Стационарность линейной части процесса: собственные числа сопровождающей матрицы внутри круга.
    import _chain_mc as cm_
    C = chain_companion(0.35 * lag_shape("L2"), 0.60 * lag_shape("G"), 0.25 * lag_shape("U"), 0.20 * lag_shape("L1"))
    g_ = lag_shape("G")
    check(C.shape == (3 * K, 3 * K) and C[0, 0] == 0.6 and C[1, 1] == 0.3 and abs(C[1, 3 + 0] - 0.35) < 1e-15
          and abs(C[1, 2] - 0.60 * g_[0]) < 1e-15 and abs(C[1, 3 * 6 + 2] - 0.60 * g_[6]) < 1e-15
          and abs(C[2, 3 * 6 + 0] - 0.25 / 7) < 1e-15 and abs(C[2, 1] - 0.20) < 1e-15
          and (C[3:, :-3] == np.eye(3 * K - 3)).all() and not C[3:, -3:].any(),
          "сопровождающая матрица: строки S_gov, S_blog, S_mass по лагам и единичная поддиагональ (позиции вручную)")
    # Независимо: импульс без шума и без клиппинга по рекурсии процесса = степени матрицы.
    w = (0.35 * lag_shape("U"), 0.60 * lag_shape("G"), 0.25 * lag_shape("L5"), 0.20 * lag_shape("U"))
    hist = np.zeros((40, 3))
    hist[K] = [1.0, 0.5, -0.5]
    for t in range(K + 1, 40):
        lagv = lambda j, c: hist[t - j, c]  # noqa: E731
        hist[t, 0] = 0.6 * lagv(1, 0)
        hist[t, 1] = 0.3 * lagv(1, 1) + sum(w[0][j - 1] * lagv(j, 0) + w[1][j - 1] * lagv(j, 2) for j in range(1, K + 1))
        hist[t, 2] = sum(w[2][j - 1] * lagv(j, 0) + w[3][j - 1] * lagv(j, 1) for j in range(1, K + 1))
    state = np.concatenate([hist[K - j] for j in range(K)])
    Cw = chain_companion(*w)
    check(np.allclose(np.linalg.matrix_power(Cw, 39 - K) @ state, np.concatenate([hist[39 - j] for j in range(K)]),
                      atol=1e-12),
          "сопровождающая матрица = рекурсии процесса (импульс без шума, 32 шага)")
    rad = {c["key"]: float(np.abs(np.linalg.eigvals(chain_companion(c["A1"] * lag_shape(c["shape"]),
                                                                    c["F"] * lag_shape(cm_.F_SHAPE),
                                                                    c["G"] * lag_shape(c["shape"]),
                                                                    c["B2"] * lag_shape(c["shape"])))).max())
           for c in cm_.cells()}
    r06 = max(v for k_, v in rad.items() if k_.split("_")[0].endswith("6"))
    explosive = float(np.abs(np.linalg.eigvals(chain_companion(z0, 0.9 * lag_shape("L1"), z0, 1.5 * lag_shape("L1")))).max())
    check(max(rad.values()) < 1 and explosive > 1,
          f"все ячейки стационарны: наибольший модуль собственного числа {max(rad.values()):.3f} (F = 0.60: {r06:.3f}); "
          f"взрывной контроль F = 0.9, путь 2 = 1.5 → {explosive:.3f} > 1")
    MC["chain_companion_radius"] = {"max_all": max(rad.values()), "max_F060": r06, "explosive_control": explosive}

    import _chain_mc as cm_
    cl = {c["key"]: c for c in cm_.cells()}
    want_cfg = {"N0": (0, 0, 0.25, 0), "N1": (0, 0.20, 0.25, 0), "N2": (0.35, 0, 0.25, 0), "P": (0.35, 0.20, 0.25, 0),
                "N1f": (0, 0.20, 0.25, 0.30), "N2f": (0.35, 0, 0.25, 0.30), "Pf": (0.35, 0.20, 0.25, 0.30),
                "M": (0.35, 0.20, 0, 0),
                "N1f6": (0, 0.20, 0.25, 0.60), "N2f6": (0.35, 0, 0.25, 0.60), "Pf6": (0.35, 0.20, 0.25, 0.60)}
    shapes = ("L1", "L5", "U", "G")
    part_a = [c for c in cl.values() if c["part"] == "A"]
    part_b = [c for c in cl.values() if c["part"] == "B"]
    check(len(cl) == 76 and len(part_a) == 44 and len(part_b) == 32
          and {(c["config"], c["shape"]) for c in part_a} == {(k, s) for k in want_cfg for s in shapes}
          and all(c["calibration"] == "calibrated" and c["boot"] for c in part_a)
          and {(c["config"], c["shape"]) for c in part_b} == {(k, s) for k in ("N0", "N1", "N2", "N1f", "N2f", "M",
                                                                             "N1f6", "N2f6") for s in shapes}
          and all(c["calibration"] == "v0_pattern" and not c["boot"] for c in part_b)
          and all((c["A1"], c["B2"], c["G"], c["F"]) == want_cfg[c["config"]] for c in cl.values()),
          "ячейки сетки = решениям §11 (2026-10-19): часть A 11 × 4 калиброванных с бутстрэпом, часть B 8 × 4 v0 без него "
          "(в том числе стресс F = 0.60 только в ячейках обратной связи)")
    check(cm_.F_SHAPE == "G" and cm_.B_BOOT == 199 and cm_.SEED0 == 9000 and cm_.REPS == 1000 and cm_.T == 274
          and cm_.RHO == 0.8 and cm_.M == 1.0 and cm_.N_Z == 5000 and cm_.CALIB == {"calibrated": 1.0, "v0_pattern": 0.133 / 0.197}
          and cm_.SERIES == ("plain", "deconv"),
          f"параметры сетки: форма обратной связи {cm_.F_SHAPE}, B {cm_.B_BOOT}, сиды {cm_.SEED0}…, R {cm_.REPS}, T {cm_.T}")
    fake = {k: {"config": c["config"], "series": {"plain": {x: 0.9 for x in CHAIN_RATES},
                                                  "deconv": {x: 0.05 for x in CHAIN_RATES}}} for k, c in cl.items()}
    check(chain_rule(fake)["R1_pass"] and cm_.rule_inputs(fake) == {k: {"config": v["config"], "series": {"deconv": v["series"]["deconv"]}}
                                                                    for k, v in fake.items()},
          "входы правила: только ряд deconv")


def e14_correction_parts() -> None:
    print("\n[E14] Ряды из документов и коррекции затухания: расчёты теста; сетка — tests/_correction_mc.py")
    rng = np.random.default_rng(11)
    T = 30
    n = 6000
    day = rng.integers(0, T, n)
    layer = rng.integers(0, 3, n)
    p = rng.uniform(0.01, 1.0, n)
    mu, sigma = np.array([0.4, -0.1, -0.6]), np.array([0.5, 0.3, 0.6])
    signal = rng.normal(0, 0.2, (3, T))
    r = doc_series(day, layer, p, p, signal, mu, sigma, np.random.default_rng(1))
    df = pd.DataFrame({"day": day, "layer": layer, "p": p})
    rng2 = np.random.default_rng(1)
    on = rng2.random(n) < p
    S = np.where(on, mu[layer] + signal[layer, day], 0.0) + sigma[layer] * rng2.standard_normal(n)
    df["pS"] = df["p"] * S
    ref = df.groupby(["layer", "day"])[["pS", "p"]].sum()
    check(np.allclose(r["R"][ref.index.get_level_values(0), ref.index.get_level_values(1)], (ref["pS"] / ref["p"]).to_numpy()),
          "R = взвешенное p среднее pandas по слою и дню")
    both = np.isfinite(r["A"]) & np.isfinite(r["B"])
    lo, hi = np.minimum(r["A"], r["B"]), np.maximum(r["A"], r["B"])
    check(both.mean() > 0.9 and np.all((lo[both] - 1e-12 <= r["R"][both]) & (r["R"][both] <= hi[both] + 1e-12))
          and np.mean(r["A"][both] != r["B"][both]) > 0.99,
          "половины A и B — разные части дня; R (их взвешенное среднее) лежит между ними")
    sel = (layer == 2) & (day == 5)
    ps, ss = p[sel], S[sel]
    Rd = ps @ ss / ps.sum()
    Vd = len(ps) / (len(ps) - 1) * np.sum(ps ** 2 * (ss - Rd) ** 2) / ps.sum() ** 2
    check(abs(r["V"][2, 5] / Vd - 1) < 1e-10, "V по разбросу внутри дня = формула, посчитанная отдельно")
    sims = np.array([doc_series(day, layer, p, p, signal, mu, sigma, np.random.default_rng(100 + i))["R"][2, 5]
                     for i in range(2000)])
    q_ = p[sel]
    v_i = q_ * sigma[2] ** 2 + (1 - q_) * sigma[2] ** 2 + q_ * (1 - q_) * (mu[2] + signal[2, 5]) ** 2
    v_derived = np.sum(ps ** 2 * v_i) / ps.sum() ** 2
    a_ = np.sum(ps * q_) / ps.sum()
    check(abs(sims.var() / v_derived - 1) < 0.08, f"Var(R) по симуляции / выведенная формула = {sims.var() / v_derived:.3f} ≈ 1")
    check(abs(sims.mean() - a_ * (mu[2] + signal[2, 5])) < 4 * sims.std() / np.sqrt(len(sims)),
          f"E[R] = a·μ_on + (1−a)·0: {sims.mean():.4f} против {a_ * (mu[2] + signal[2, 5]):.4f} (разбавление a = {a_:.2f})")
    Ts = 20000
    xi = rng.normal(0, 1, Ts)
    Ahalf, Bhalf = xi + rng.normal(0, 1, Ts), xi + rng.normal(0, 1, Ts)
    check(abs(split_half_reliability(Ahalf, Bhalf) - 2 / 3) < 0.02,
          f"split-half: SB(r) = {split_half_reliability(Ahalf, Bhalf):.3f} ≈ надёжность полного ряда 2/3")
    x = xi + rng.normal(0, 1, Ts)
    yv = 1 + 0.5 * xi + rng.normal(0, 0.5, Ts)
    X1 = np.column_stack([np.ones(Ts), x])
    be = eiv_mom(yv, X1, np.array([1.0]))
    xc, yc = x - x.mean(), yv - yv.mean()
    fuller = (xc @ yc / Ts) / (xc @ xc / Ts - 1.0)
    check(abs(be[1] - fuller) < 1e-12 and abs(be[1] - 0.5) < 0.03, f"EIV: β = s_xy/(s_xx − σ²_u) = {be[1]:.3f} (истина 0.5)")
    bs = simex(yv, X1, np.full((Ts, 1), 1.0), np.random.default_rng(2), B=5)
    b0 = np.linalg.lstsq(X1, yv, rcond=None)[0][1]
    check(b0 < bs[1] < 0.5 + 0.02 and abs(bs[1] - 0.5) < abs(b0 - 0.5),
          f"SIMEX: МНК {b0:.3f} → SIMEX {bs[1]:.3f}, ближе к 0.5")
    phi, Nn = 0.6, 100000
    eps = rng.standard_normal(Nn)
    ar = np.empty(Nn)
    ar[0] = eps[0]
    for t in range(1, Nn):
        ar[t] = phi * ar[t - 1] + eps[t]
    b_theory = (1.5 * (2 * phi / (1 - phi ** 2)) ** 2) ** (1 / 3) * Nn ** (1 / 3)
    b_hat = pw_block_length(ar)
    # Охраняет константу кругового блочного бутстрэпа D_CB = (4/3)ĝ(0)² (бутстрэп сетки - круговой):
    # константа стационарного бутстрэпа 2ĝ(0)² дала бы -16 %, допуск 10 %.
    check(abs(b_hat / b_theory - 1) < 0.10, f"Politis–White (CB): AR(1) φ = 0.6, n = 1e5: {b_hat:.1f} ≈ теория {b_theory:.1f}")
    check(pw_block_length(rng.standard_normal(10000)) < 3, "Politis–White: белый шум → блок < 3")
    idx = np.concatenate([cbb_index(100, 7, np.random.default_rng(3 + i)) for i in range(50)])
    blocks = idx.reshape(-1, 100)[:, :98].reshape(-1, 7)
    steps = np.diff(blocks, axis=1) % 100
    wraps = int(((blocks[:, :-1] == 99) & (blocks[:, 1:] == 0)).sum())
    check(len(idx) == 5000 and (steps == 1).all() and idx.min() >= 0 and idx.max() <= 99 and wraps > 0,
          f"CBB: блоки по 7 подряд по модулю n, есть переходы через конец ряда ({wraps})")


def e7_ljung_box() -> None:
    print(f"\n[E7] Ljung–Box, {R_SEL} повторений")
    se = _se()
    f = dgp(7)
    y, X, _ = mass_design(f, False, False)
    _, u = ols(y, X)
    n = len(u)
    ac = [float(np.sum((u[k:] - u.mean()) * (u[:-k] - u.mean())) / np.sum((u - u.mean()) ** 2)) for k in range(1, 15)]
    for h in (7, 14):
        Q = n * (n + 2) * sum(ac[k - 1] ** 2 / (n - k) for k in range(1, h + 1))
        got = se.ljung_box(u, (h,))[str(h)]
        check(abs(got["Q"] / Q - 1) < 1e-9 and abs(got["p"] - stats.chi2.sf(Q, h)) < 1e-9,
              f"Q({h}) = {got['Q']:.4f}, в тесте {Q:.4f}; p = χ²")
    r = se.fit(f, mass_eq(se, 0), lb_lags=(7, 14))
    check(abs(r["ljung_box"]["14"]["Q"] / se.ljung_box(u, (14,))["14"]["Q"] - 1) < 1e-9, "fit: Ljung–Box по своим остаткам")
    ok_rej = blog_rej = gov_rej = 0
    for s in range(5000, 5000 + R_SEL):
        g = dgp(s)
        ok_rej += se.fit(g, blog_eq(se, 1))["ljung_box"]["14"]["p"] < 0.05
        blog_rej += se.fit(g, blog_eq(se, 0))["ljung_box"]["14"]["p"] < 0.05
        gov_rej += se.fit(g, se.Equation("S_gov", 0, {"S_blog": (1,)}))["ljung_box"]["14"]["p"] < 0.05
    MC["ljung_box_reject"] = {"S_blog_correct": ok_rej / R_SEL, "S_blog_no_own_lag": blog_rej / R_SEL,
                              "S_gov_no_own_lag": gov_rej / R_SEL}
    check(ok_rej / R_SEL <= 0.12, f"S_blog с собственным лагом: отвергнуто {ok_rej / R_SEL:.2f} ≤ 0.12")
    # Остаток S_gov без своего лага ~ AR(0.6): n*Σρ_k² ~ 110 при χ²(14) - мощность ~ 1.
    check(gov_rej / R_SEL >= 0.95, f"S_gov без собственного лага (ρ₁ ≈ 0.6): отвергнуто {gov_rej / R_SEL:.2f} ≥ 0.95")
    print(f"  наблюдение: S_blog без собственного лага (ρ₁ слабее) отвергнуто {blog_rej / R_SEL:.2f}")


def e8_stationarity() -> None:
    print(f"\n[E8] ADF и KPSS, {R_SEL} повторений")
    se = _se()
    x = dgp(7)["S_gov"]
    r = se.stationarity(x, adf_lags=2)
    a = x.to_numpy()
    d = np.diff(a)
    p_ = 2
    yv = d[p_:]
    Xv = np.column_stack([np.ones(len(yv)), a[p_:-1]] + [d[p_ - j:len(d) - j] for j in range(1, p_ + 1)])
    b, u = ols(yv, Xv)
    s2 = u @ u / (len(yv) - Xv.shape[1])
    t_adf = b[1] / math.sqrt(s2 * np.linalg.inv(Xv.T @ Xv)[1, 1])
    check(abs(r["adf"]["stat"] - t_adf) < 1e-8 and r["adf"]["lags"] == 2, f"ADF(2) = {r['adf']['stat']:.4f}, в тесте {t_adf:.4f}")
    e = a - a.mean()
    L, n = r["kpss"]["lags"], len(e)
    lrv = (e @ e + 2 * sum((1 - k / (L + 1)) * (e[k:] @ e[:-k]) for k in range(1, L + 1))) / n
    eta_ = float(np.sum(np.cumsum(e) ** 2) / (n ** 2 * lrv))
    check(abs(r["kpss"]["stat"] - eta_) < 1e-8, f"KPSS(L={L}) = {r['kpss']['stat']:.4f}, в тесте {eta_:.4f}")
    st = rw = flag_ok = 0
    for s in range(6000, 6000 + R_SEL):
        rs = se.stationarity(dgp(s)["S_gov"])
        st += rs["verdict"] == "stationary"
        walk = pd.Series(np.cumsum(np.random.default_rng(s).normal(0, 0.2, 200)),
                         index=pd.period_range("2025-12-01", periods=200, freq="D"))
        rr = se.stationarity(walk)
        rw += rr["verdict"] == "unit_root"
        # Таблица KPSS (константа): p = 0.10 при 0.347, p = 0.01 при 0.739 - вне неё p ограничено.
        flag_ok += all(r_["kpss"]["p_bounded"] == (r_["kpss"]["stat"] < 0.347 or r_["kpss"]["stat"] > 0.739)
                       for r_ in (rs, rr))
    check(flag_ok == R_SEL, f"флаг p_bounded KPSS = статистика вне [0.347, 0.739] в {flag_ok} из {R_SEL}")
    MC["stationarity"] = {"S_gov_stationary": st / R_SEL, "random_walk_unit_root": rw / R_SEL}
    check(st / R_SEL >= 0.80, f"S_gov (AR 0.6): stationary в {st / R_SEL:.2f} ≥ 0.80")
    check(rw / R_SEL >= 0.60, f"случайное блуждание: unit_root в {rw / R_SEL:.2f} ≥ 0.60")


def e9_calendar() -> None:
    print(f"\n[E9] Дни недели и событие, {R_COEF} повторений")
    se = _se()
    ev = se.Event(EVENT[0], EVENT[1].isoformat(), EVENT[2].isoformat())
    f = dgp(7)
    _, X, _ = se.design(f, mass_eq(se, 1), dow=True, events=(ev,))
    days = [START + dt.timedelta(days=t) for t in range(3, 200)]
    ok = all(np.array_equal(X[f"dow_{nm}"].to_numpy(), np.array([float(x.weekday() == d) for x in days]))
             for d, nm in zip(range(1, 7), ("Tue", "Wed", "Thu", "Fri", "Sat", "Sun")))
    check(ok, "колонки дней недели = календарь datetime теста (понедельник — база)")
    inside = np.array([float(EVENT[1] <= x <= EVENT[2]) for x in days])
    check(np.array_equal(X["event_shock"].to_numpy(), inside) and inside.sum() == 5, "колонка события = дни 15–19.03.2026")
    true = {"S_gov_L3": 0.25, "S_blog_L1": 0.45, "dow_Sun": DOW_EFFECT[6], "dow_Wed": DOW_EFFECT[2], "dow_Fri": 0.0,
            "event_shock": EVENT[3]}
    tol = {"S_gov_L3": 0.015, "S_blog_L1": 0.015, "dow_Sun": 0.015, "dow_Wed": 0.015, "dow_Fri": 0.015, "event_shock": 0.02}
    _recover("эффекты календаря T=200", 200, lambda se: mass_eq(se, 1), true, tol, dow=True, effects=True, events=(ev,))


def d1_degenerate() -> None:
    print("\n[D1] Отказы и вырожденные входы")
    se = _se()
    f = dgp(7)
    eq = mass_eq(se, 1)

    def bad(label, expect, fn, *a, **kw):
        """Отказ именно по своей причине: подстрока expect в сообщении (иначе сработал бы другой отказ)."""
        msg = raises(fn, *a, **kw)
        check(msg is not None and expect in msg, f"отказ: {label} ({msg})")

    bad("пустой кадр", "нет ни одного периода", se.fit, f.iloc[:0], eq)
    bad("одна строка", "мало", se.fit, f.iloc[:1], eq)
    bad("8 строк", "мало", se.fit, f.iloc[:8], eq, lb_lags=(1,))
    bad("нет колонки", "нет колонок", se.fit, f.drop(columns="S_gov"), eq)
    bad("не PeriodIndex", "PeriodIndex", se.fit, f.set_axis(f.index.to_timestamp()), eq)
    bad("разрыв календаря", "разрыв", se.fit, f.drop(f.index[50]), eq)
    hole = f.copy(); hole.iloc[50, 0] = np.nan
    bad("пустой день внутри", "внутри окна", se.fit, hole, eq)
    inf = f.copy(); inf.iloc[50, 1] = np.inf
    bad("inf", "inf", se.fit, inf, eq)
    bad("лаг 0", "без лага 0", se.fit, f, se.Equation("S_mass", 1, {"S_gov": (0, 3)}))
    bad("own_lags < 0", "own_lags", se.fit, f, se.Equation("S_mass", -1, {"S_gov": (3,)}))
    bad("повтор лага", "повтор лага", se.fit, f, se.Equation("S_mass", 1, {"S_gov": (3, 3)}))
    bad("пустой список лагов", "пустой список", se.fit, f, se.Equation("S_mass", 1, {"S_gov": ()}))
    bad("собственный ряд в lags", "собственные лаги", se.fit, f, se.Equation("S_mass", 1, {"S_mass": (1,)}))
    bad("повтор имени события", "повтор имени", se.fit, f, eq,
        events=(se.Event("a", "2026-01-05", "2026-01-06"), se.Event("a", "2026-02-05", "2026-02-06")))
    bad("first позже last", "позже", se.fit, f, eq, events=(se.Event("a", "2026-01-06", "2026-01-05"),))
    bad("событие вне выборки", "не попадает", se.fit, f, eq, events=(se.Event("a", "2027-01-01", "2027-01-02"),))
    bad("событие на всю выборку", "линейно зависимы", se.fit, f, eq,
        events=(se.Event("a", "2025-01-01", "2027-01-01"),))
    weekly = f.groupby(f.index.asfreq("W-SUN")).mean()
    bad("недели + дни недели", "только для суточного", se.fit, weekly, se.Equation("S_mass", 1, {"S_gov": (1,)}),
        dow=True)
    bad("постоянный регрессор", "линейно зависимы", se.fit, f.assign(S_gov=0.1), eq)
    bad("hac_maxlags < 0", "hac_maxlags", se.fit, f, eq, hac_maxlags=-1)
    bad("max_order 0", "max_order", se.select_orders, f, "S_mass", ("S_gov",), max_order=0)
    bad("нет регрессоров для выбора", "нет регрессоров", se.select_orders, f, "S_mass", ())
    bad("VAR p = 0", "порядок VAR", se.granger, f, 0)
    bad("VAR постоянный ряд", "постоянный ряд", se.granger, f.assign(S_gov=0.1), 2)
    bad("VAR событие на всё окно", "на всё окно", se.granger, f, 2, events=(se.Event("a", "2025-01-01", "2027-01-01"),))
    bad("VAR событие вне окна", "не попадает", se.var_orders, f, events=(se.Event("a", "2027-01-01", "2027-01-02"),))
    bad("VAR недели + дни недели", "только для суточного", se.var_orders, weekly, maxlags=2, dow=True)
    bad("Ljung–Box лаг ≥ n", "Ljung–Box", se.ljung_box, np.zeros(5) + np.arange(5), (5,))
    bad("ADF постоянный ряд", "постоянный ряд", se.stationarity, f["S_gov"] * 0 + 0.3)
    bad("ADF 5 периодов", "мало", se.stationarity, f["S_gov"].iloc[:5])
    bad("ADF лаг < 0", "adf_lags", se.stationarity, f["S_gov"], adf_lags=-1)
    head = f.copy(); head.iloc[:3, 0] = np.nan
    r = se.fit(head, eq)
    check(r["sample"]["trimmed_head"] == 3 and r["sample"]["first"] == "2025-12-07" and r["n_obs"] == 200 - 3 - 3,
          f"ведущие пустые S_gov обрезаны: {r['sample']}")
    r = se.fit(weekly, se.Equation("S_mass", 1, {"S_gov": (1,)}))
    check(r["n_obs"] == len(weekly) - 1, f"недельный ряд без дней недели оценивается (n = {r['n_obs']})")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="sentiment_estimate_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        MC.clear()
        print("=" * 78)
        print("Оценивание рядов на процессе статьи")
        print("=" * 78)
        try:
            _se()
        except ImportError as exc:
            check(False, f"sentiment_estimate импортируется ({exc})")
        else:
            e0_no_entry_point()
            e1_independent()
            e2_recovery()
            e3_inference()
            e4_selection()
            e5_var_order()
            e6_granger()
            e7_ljung_box()
            e8_stationarity()
            e9_calendar()
            e10_granger_confounding()
            e11_procedures()
            e12_procedure_parts()
            e13_noise_parts()
            e14_correction_parts()
            e15_estimand_parts()
            e16_dilution_parts()
            e17_blogtest_parts()
            e18_chain_parts()
            d1_degenerate()
            (OUT_DIR / "monte_carlo.json").write_text(json.dumps(MC, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_sentiment_estimate(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
