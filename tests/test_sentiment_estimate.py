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
