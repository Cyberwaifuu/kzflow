# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import test_chain_dummies_mc as tcd  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_placebo_mc.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None
Z = np.random.default_rng(5).standard_normal((2000, 7))


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("placebo_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def noise(T: int = 240, seed: int = 3) -> dict:
    r = np.random.default_rng(seed)
    return {c: r.normal(size=T) for c in sc.SERIES_ORDER}


def p1_design(a) -> None:
    s, T, K = noise(60), 60, 7
    E = np.arange(T, dtype=float)[:, None] ** 2 / 3600
    X, y, names = a.lead_design(s, "S_blog", "S_gov", E)
    check(X.shape[0] == T - 2 * K and len(y) == T - 2 * K, "строк T − 2K")
    check(np.array_equal(y, s["S_blog"][K:T - K]), "зависимая: t = K..T−K−1")
    j3 = names.index("lead_S_gov_3")
    check(np.array_equal(X[:, j3], s["S_gov"][K + 3:T - K + 3]), "столбец опережения 3 = ряд[t + 3]")
    i2 = names.index("S_mass_L2")
    check(np.array_equal(X[:, i2], s["S_mass"][K - 2:T - K - 2]), "столбец лага 2 = ряд[t − 2]: контроли те же")
    check(np.array_equal(X[:, names.index("exog_0")], E[K:T - K, 0]), "exog на тех же строках")
    check(sum(n.startswith("lead_") for n in names) == 7, "семь опережений")


def p2_planted(a) -> None:
    s = noise()
    s["S_blog"] = s["S_blog"] * 0.3
    s["S_blog"][:-3] += 0.9 * s["S_gov"][3:]
    E = np.empty((240, 0))
    got = a.lead_tests(s, Z, E)
    check(got["lead_P1"] and got["lead_P1_maxt"] > 5, f"S_blog зависит от будущего S_gov: опережение P1 найдено ({got['lead_P1_maxt']:.1f})")
    check(not got["lead_P2"], "на другом пути его нет")
    s3 = noise(seed=6)
    s3["S_mass"] = s3["S_mass"] * 0.3
    s3["S_mass"][:-3] += 0.9 * s3["S_gov"][3:]
    got3 = a.lead_tests(s3, Z, E)
    check(got3["lead_D"] and not got3["lead_P2"], "S_mass зависит от будущего S_gov: опережение D, не P2")
    s2 = noise(seed=4)
    s2["S_mass"] = s2["S_mass"] * 0.3
    s2["S_mass"][:-2] += 0.9 * s2["S_blog"][2:]
    got2 = a.lead_tests(s2, Z, E)
    check(got2["lead_P2"] and not got2["lead_P1"], "S_mass зависит от будущего S_blog: опережение P2, не P1")
    clean = np.mean([a.lead_tests(noise(seed=100 + i), Z, E)["lead_P1"] for i in range(120)])
    check(clean <= 0.12, f"белый шум: доля отвержений {clean:.3f}, не выше .12")
    try:
        a.lead_tests(noise(30), Z, E)
        check(False, "короткий ряд — отказ")
    except ValueError:
        check(True, "короткий ряд — отказ")


def p3_cv(a) -> None:
    s, E = noise(), np.empty((240, 0))
    got = a.lead_tests(s, Z, E)
    X, y, names = a.lead_design(s, "S_blog", "S_gov", E)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    V = sc.cov_ols(X, y - X @ b, "HC3")
    idx = [names.index(f"lead_S_gov_{j}") for j in range(1, 8)]
    rej, p, tm = sc._gmax(b, V, idx, Z, sc.ALPHA)
    check(got["lead_P1"] == rej and got["lead_P1_p"] == p and got["lead_P1_maxt"] == tm, "свой уровень: _gmax на блоке опережений")
    Xl, nl = sc.lagged(s, 7)
    yl = s["S_blog"][7:]
    bl = np.linalg.lstsq(Xl, yl, rcond=None)[0]
    Vl = sc.cov_ols(Xl, yl - Xl @ bl, "HC3")
    il = [nl.index(f"S_gov_L{j}") for j in range(1, 8)]
    cv = sc.maxt_cv(Vl[np.ix_(il, il)], Z, sc.ALPHA)
    check(abs(got["lag_cv_P1"] - cv) < 1e-12 and got["lead_P1_lagcv"] == bool(tm > cv), "уровень лагов: блок лагов основной регрессии, сравнение с t опережений")
    sc2 = a.lead_tests({**s, "S_gov": s["S_gov"] * 7.0}, Z, E)
    check(abs(sc2["lead_P1_maxt"] / tm - 1) < 1e-10 and sc2["lead_P1_p"] == got["lead_P1_p"], "умножение ряда на константу t и p не меняет")


def p4_cells(a) -> None:
    cs = a.cells()
    grid = {c["key"]: c for c in cd.cells()}
    at274 = [c for c in cs if c["T"] == 274]
    check(len(at274) == 60 and all(c == grid[c["key"]] for c in at274), f"60 ячеек при T = 274, те же, что в сетке ({len(at274)})")
    extra = [c for c in cs if c["T"] != 274]
    check(len(extra) == 12 and all(c["T"] == 396 and c["config"] == "M" and c["key"] not in grid for c in extra), f"12 ячеек M при T = 396, их нет в сетке ({len(extra)})")
    check({c["scenario"] for c in cs} == {"base", "model_cv", "model_check"} and {c["config"] for c in cs} == {"N0", "N1", "N2", "M", "P"}, "база, две нижние границы; N0, N1, N2, M, P")
    check(all(c["F"] == 0 and c["mapping"] == "A" for c in cs) and all(c["A1"] == 0.35 and c["B2"] == 0.20 and c["G"] == 0 for c in extra), "без обратной связи, основное отображение; эффекты M")
    want = {"N0": ("size", "size", "false_downgrade"), "N1": ("size", "false_downgrade", "false_downgrade"), "N2": ("false_downgrade", "size_flagged", "false_downgrade"),
            "M": ("false_downgrade", "false_downgrade", "size_flagged"), "P": ("false_downgrade", "false_downgrade", "false_downgrade")}
    by = {c["config"]: c for c in cs}
    check(all(tuple(a.lead_role(by[k], w) for w in ("P1", "P2", "D")) == v for k, v in want.items()), "роли опережений = принятой таблице")
    check(a.REPS == 1000 and a.SEED0 == cd.SEED0, "1000 повторений, сиды сетки")


def p5_replicate(a) -> None:
    inp = tcd._inp(T=120)
    bk = am.bank(113, draws=200)
    same = True
    for sname in ("base", "model_cv", "model_check"):
        c = tcd._cell(cd, sname, 120)
        for s in (9000, 9001):
            r = a.replicate(inp, c, s)
            g = cd.replicate(inp, c, s, None, bk)["main"]["HC3"]
            same = same and all(r[k] == g[k] for k in ("P1", "P2", "D", "chain", "holm_chain", "holm_direct", "p_chain"))
    check(same, "решения основного теста = cd.replicate на том же сиде")
    check({"lead_P1", "lead_P2", "lead_D", "lead_P1_lagcv", "lead_P2_lagcv", "lead_D_lagcv", "holm4_chain", "holm4_P1", "holm4_P2", "holm4_direct", "n_lead_rows"} <= set(r) and r["n_lead_rows"] == 120 - 14, "повторение отдаёт опережения и семью")


def p6_summary(a) -> None:
    row = {"P1": True, "P2": True, "D": False, "chain": True, "holm_chain": True, "holm_direct": False, "holm4_chain": False, "holm4_P1": False, "holm4_P2": False, "holm4_direct": False,
           "lead_P1": True, "lead_P2": False, "lead_D": False, "lead_P1_lagcv": True, "lead_P2_lagcv": True, "lead_D_lagcv": False, "n_lead_rows": 260}
    rows = [{**row, "holm4_P1": True}, {**row, "lead_P1": False, "lead_P1_lagcv": False, "holm4_P2": True}, {**row, "P1": False, "chain": False, "holm_chain": False, "lead_P1": False, "lead_P2": True, "D": True, "lead_D": True},
            {**row, "P1": False, "P2": False, "chain": False, "holm_chain": False, "holm4_chain": True, "lead_P1": False, "lead_P2": False, "D": True, "holm4_direct": True}]
    s = a.summarize(rows)
    check(s["rates"]["lead_P1"] == 0.25 and s["rates"]["lead_P2"] == 0.25 and s["rates"]["lead_any"] == 0.5 and s["rates"]["P1"] == 0.5, "доли, в том числе «любое опережение»")
    check(s["downgrade"]["P1"] == {"n": 2, "rate": 0.5} and s["downgrade"]["P2"] == {"n": 3, "rate": 1 / 3}, "понижение пути: среди отвержений пути, своё опережение")
    check(s["downgrade"]["holm4_P1"] == {"n": 1, "rate": 1.0} and s["downgrade"]["holm4_P2"] == {"n": 1, "rate": 0.0}, "понижение пути после Holm-4, своё опережение, рядом без поправки")
    check(s["downgrade"]["D"] == {"n": 2, "rate": 0.5} and s["downgrade"]["holm4_direct"] == {"n": 1, "rate": 0.0}, "понижение D: опережение D среди отвержений D, без поправки и после Holm-4")
    check(s["rates"]["D"] == 0.5 and s["rates"]["holm4_direct"] == 0.25 and s["rates"]["lead_D"] == 0.25 and s["rates"]["holm_direct"] == 0.0, "доли D и опережения D")
    check(s["downgrade"]["chain"] == {"n": 2, "rate": 0.5} and s["downgrade"]["holm4_chain"] == {"n": 1, "rate": 0.0}, "понижение цепочки: любое опережение среди отвержений цепочки и семьи")
    check(a.summarize([{**row, "P1": False, "chain": False, "holm_chain": False}])["downgrade"]["P1"] == {"n": 0, "rate": None}, "нет отвержений — доли нет")
    rr = {"P1": 0.1, "P2": 0.2, "D": 0.1, "chain": 0.1, "holm_chain": 0.1, "holm_direct": 0.1}
    got = {"k": {"T": 274, "rates": rr}, "T396_M_L1_base": {"T": 396, "rates": {**rr, "P1": 0.9}}}
    ref = {"k": {"rates": {"main/HC3": rr}}}
    check(a.guard_mismatches(got, ref) == [], "страж: равные доли")
    bad = {"k": {"rates": {"main/HC3": {**rr, "holm_direct": 0.2}}}}
    check(len(a.guard_mismatches(got, bad)) == 1, "страж находит расхождение, ячейка без сетки ему не мешает")
    try:
        a.guard_mismatches({"k": {"T": 274, "rates": rr}}, {})
        check(False, "ячейки T = 274 нет в сетке — отказ")
    except KeyError:
        check(True, "ячейки T = 274 нет в сетке — отказ")
    table = a.table({"N0_L1_base": {"scenario": "base", "config": "N0", "T": 274, "rates": {**s["rates"], "lead_P1": 0.01}, "downgrade": s["downgrade"]}, "N0_L5_base": {"scenario": "base", "config": "N0", "T": 274, "rates": {**s["rates"], "lead_P1": 0.09}, "downgrade": s["downgrade"]}})
    check(table["base|N0|T274"]["lead_P1"]["max"] == 0.09 and table["base|N0|T274"]["lead_P1"]["above"] == 1 and table["base|N0|T274"]["lead_P1"]["cells"] == 2, "таблица: максимум и число выше .075 по ячейкам")


def p7_d_rate(a) -> None:
    def cell(sc_, T_, h4, d, cfg="M", n=1000):
        return {"scenario": sc_, "config": cfg, "T": T_, "shape": "L1", "replications": n, "rates": {"holm4_direct": h4, "D": d}}
    cs = {"a": cell("base", 274, 0.2, 0.3), "b": cell("model_cv", 274, 0.03, 0.05), "c": cell("model_check", 274, 0.076, 0.09), "d": cell("model_cv", 396, 0.02, 0.04), "e": cell("model_cv", 274, 0.9, 0.9, cfg="P")}
    t_ = a.d_rate_table(cs)
    check(t_["274"]["rows"]["model_cv|L1"]["holm4_direct"] == 0.03 and t_["274"]["rows"]["model_cv|L1"]["D"] == 0.05 and t_["274"]["rows"]["model_cv|L1"]["n"] == 1000, "доля, без поправки и n по T, только ячейки M")
    check(t_["274"]["lower_bound_max"] == 0.076 and t_["274"]["statement_required"] is True, "правило .075: нижняя граница выше — заявление нужно")
    check(t_["396"]["lower_bound_max"] == 0.02 and t_["396"]["statement_required"] is False, "ниже — не нужно")
    check(a.d_rate_table({"a": cell("base", 396, 0.5, 0.5)})["396"]["statement_required"] is False, "база в правило не входит")


GROUPS = (("P1 строки", p1_design), ("P2 заложенное опережение", p2_planted), ("P3 уровни", p3_cv), ("P4 ячейки", p4_cells), ("P5 повторение", p5_replicate), ("P6 сводка", p6_summary), ("P7 доля D", p7_d_rate))
MUTANTS = [("опережение на один раньше", "np.asarray(series[lead])[K + j:T - K + j]", "np.asarray(series[lead])[K + j - 1:T - K + j - 1]", p1_design),
           ("exog с лагового начала", "E[K:T - K]", "E[:T - 2 * K]", p1_design),
           ("опережение не того ряда", '("P1", "S_blog", "S_gov"), ("P2", "S_mass", "S_blog")', '("P1", "S_blog", "S_mass"), ("P2", "S_mass", "S_gov")', p2_planted),
           ("уровень лагов из блока опережений", "cv = sc.maxt_cv(Vl[np.ix_(il, il)], Z, alpha)", "cv = sc.maxt_cv(V[np.ix_(idx, idx)], Z, alpha)", p3_cv),
           ("ячейки с обратной связью", 'CONFIGS = ("N0", "N1", "N2", "M", "P")', 'CONFIGS = ("N0", "N1", "N2", "M", "Pf")', p4_cells),
           ("сдвиг сидов", "SEED0 = cd.SEED0", "SEED0 = cd.SEED0 + 1", p4_cells),
           ("другие Z", "np.random.default_rng(s).standard_normal", "np.random.default_rng(s + 1).standard_normal", p5_replicate),
           ("основной тест без дамми", "m = sc.chain_tests(series, Z, exog=E)", "m = sc.chain_tests(series, Z)", p5_replicate),
           ("понижение пути чужим опережением", 'lead = np.array([r["lead_" + path] for r in hit])', 'lead = np.array([r["lead_D"] for r in hit])', p6_summary),
           ("понижение цепочки: оба, а не любое", 'anyl = lambda r: r["lead_P1"] or r["lead_P2"]', 'anyl = lambda r: r["lead_P1"] and r["lead_P2"]', p6_summary),
           ("страж молчит", "if a != b:", "if False:", p6_summary),
           ("опережение D из ряда блогеров", '("D", "S_mass", "S_gov")', '("D", "S_mass", "S_blog")', p2_planted),
           ("понижение Holm-4 пути по чужому решению", '"holm4_P1": _path(rows, "P1", "holm4_P1")', '"holm4_P1": _path(rows, "P1", "P1")', p6_summary),
           ("понижение D по опережению пути", 'lead_d = lambda r: r["lead_D"]', 'lead_d = lambda r: r["lead_P1"]', p6_summary),
           ("без ячеек M при T = 396", 'for T_ in (396,) for sc_ in SCENARIOS', 'for T_ in () for sc_ in SCENARIOS', p4_cells),
           ("N2 без пометки у опережения P2", 'return "size_flagged" if cell["A1"] != 0 else "size"', 'return "size"', p4_cells),
           ("правило .075 с базой", 'if c["scenario"] in LOWER]', 'if c["scenario"] in LOWER or True]', p7_d_rate),
           ("правило .075: не строго", '"statement_required": bool(lo and max(lo) > SIZE_MAX', '"statement_required": bool(lo and max(lo) > 0.5', p7_d_rate)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Калибровка плацебо опережений")
    for name, g in GROUPS:
        print(f"\n[{name}]")
        g(a)
    print("\n[N мутанты]")
    for name, anchor, repl, g in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз")
            continue
        m = load(src.replace(anchor, repl))
        SINK = []
        try:
            g(m)
            caught = not all(SINK)
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


def test_placebo_mc() -> None:
    main()


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main()
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
