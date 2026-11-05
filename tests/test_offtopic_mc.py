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
import _placebo_mc as pm  # noqa: E402
import sentiment_series as ss  # noqa: E402
import test_chain_dummies_mc as tcd  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_offtopic_mc.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("offtopic_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def o1_series(a) -> None:
    r = np.random.default_rng(2)
    T, n = 30, 900
    day, layer = np.repeat(np.arange(T), n // T), np.tile(np.arange(3), n // 3)
    p = r.uniform(0, 0.2, n)
    p[::7] = 0.05                     # граница: не входит
    S = r.normal(size=n)
    got = a.off_series(day, layer, p, S, T)
    ok = True
    for lay in range(3):
        for d in range(T):
            m = (layer == lay) & (day == d) & (p < ss.P_OFF)
            want = S[m].mean() if m.any() else np.nan
            ok = ok and (np.isnan(got[lay, d]) and np.isnan(want) or abs(got[lay, d] - want) < 1e-12)
    check(a.P_OFF == ss.P_OFF and ok, "простое среднее S при p < P_OFF; P_OFF производства")
    p2 = p.copy()
    p2[(layer == 0) & (day == 3)] = 0.5
    g2 = a.off_series(day, layer, p2, S, T)
    check(g2[0, 3] == g2[0, 2], "пустой день S_gov — перенос")


def low_p(inp: dict) -> dict:
    """Каждый третий документ с p = 0.01: в каждом слой-дне есть документы с p < P_OFF."""
    p = inp["p"].copy()
    p[::3] = 0.01
    return {**inp, "p": p}


def o2_replicate(a) -> None:
    inp = low_p(tcd._inp(T=120))
    bk = am.bank(113, draws=200)
    same = True
    for sname in ("base", "model_cv", "model_check"):
        c = tcd._cell(cd, sname, 120)
        for s in (9000, 9001):
            r = a.replicate(inp, c, s)
            g = cd.replicate(inp, c, s, None, bk)["main"]["HC3"]
            same = same and all(r[k] == g[k] for k in ("P1", "P2", "chain", "holm_chain", "p_chain"))
    check(same, "решения основного теста = сетке на том же сиде")
    check({"off_P1", "off_P2", "off_P1_p", "holm4_P1", "holm4_P2", "adds", "off_defined"} <= set(r) and r["off_defined"], "повторение отдаёт тест off-topic и добавки")
    same_lead = True
    for sname in ("base", "model_check"):
        c = tcd._cell(cd, sname, 120)
        for s in (9000, 9001):
            r = a.replicate(inp, c, s)
            g = pm.replicate(inp, c, s)
            want = a.chain_downs(g, g, r["adds"])
            same_lead = same_lead and all(r[k] == g[k] for k in ("lead_P1", "lead_P2", "lead_D", "holm4_chain")) and (r["lead_down"], r["off_down"]) == want and r["seed"] == s
    check(same_lead, "плацебо на том же повторении = повторению калибровки плацебо; понижения цепочки из chain_downs; сид повторения")
    r0 = a.replicate(tcd._inp(T=120), tcd._cell(cd, "base", 120), 9000)
    check(not r0["off_defined"] and not r0["off_P1"] and r0["adds"] == [], "пустой день blogger или mass в ряду off-topic: не определён, не отвергает")
    captured = {}
    real = a.sc.chain_tests
    a.sc.chain_tests = lambda series, Z, **k: captured.setdefault("calls", []).append(k) or real(series, Z, **k)
    try:
        a.replicate(inp, tcd._cell(cd, "base", 120), 9000)
    finally:
        a.sc.chain_tests = real
    check(len(captured["calls"]) == 2 and all(np.array_equal(k["exog"], cd.primary_exog(120)) for k in captured["calls"]), "оба теста — с дамми основного")


def o2b_downs(a) -> None:
    fam = {"holm4_chain": True, "holm4_P1": True, "holm4_P2": True, "holm4_direct": False}
    no = {"lead_P1": False, "lead_P2": False, "lead_D": False}
    check(a.chain_downs(fam, no, []) == (False, False) and a.chain_downs(fam, {**no, "lead_P2": True}, []) == (True, False)
          and a.chain_downs(fam, no, ["P1"]) == (False, True), "цепочка понижена плацебо или off-topic")
    check(a.chain_downs({**fam, "holm4_chain": False, "holm4_P2": False}, {**no, "lead_P1": True}, ["P1"]) == (False, False),
          "без обнаруженной цепочки понижения цепочки нет")


def o3_cells(a) -> None:
    cs = a.cells()
    grid = {c["key"]: c for c in cd.cells()}
    check(len(cs) == 60 and all(c == grid[c["key"]] for c in cs) and all(c["T"] == 274 for c in cs), "60 ячеек сетки при T = 274")
    check(a.role({"A1": 0, "B2": 0.2}, "P1") == "null" and a.role({"A1": 0.35, "B2": 0.2}, "P1") == "true" and a.role({"A1": 0.35, "B2": 0}, "P2") == "null", "роль пути по истинному эффекту")
    check(a.REPS == 1000 and a.SEED0 == cd.SEED0, "1000 повторений, сиды сетки")


def o4_summary(a) -> None:
    row = {"off_defined": True, "P1": True, "P2": False, "chain": False, "holm_chain": False, "holm4_P1": True, "holm4_P2": False, "off_P1": True, "off_P2": False, "adds": ["P1"],
           "holm4_chain": False, "lead_P1": False, "lead_P2": False, "lead_D": False, "lead_down": False, "off_down": False}
    rows = [row, {**row, "off_P1": False, "holm4_P1": False, "adds": []}, {**row, "P1": False, "holm4_P1": False, "off_P1": False, "off_P2": True, "adds": []}]
    s = a.summarize(rows)
    check(s["off_undefined"] == 0 and a.summarize([*rows, {**row, "off_defined": False, "off_P1": False}])["off_undefined"] == 1 and abs(s["rates"]["off_P1"] - 1 / 3) < 1e-12 and abs(s["rates"]["off_P2"] - 1 / 3) < 1e-12 and abs(s["rates"]["adds_any"] - 1 / 3) < 1e-12, "доли")
    check(s["given"]["P1"] == {"n": 2, "rate": 0.5} and s["given"]["holm4_P1"] == {"n": 1, "rate": 1.0} and s["given"]["P2"] == {"n": 0, "rate": None}, "условные доли с n")
    check(a.adds_of({"holm4_P1": True, "holm4_P2": False}, {"P1": True, "P2": True}) == ["P1"] and a.adds_of({"holm4_P1": False, "holm4_P2": False}, {"P1": True, "P2": True}) == [],
          "добавка только на пути с положительным основным (Holm-4)")
    check(a.adds_of is not None and "adds_of(fam, off)" in MODULE.read_text(encoding="utf-8"), "повторение берёт добавки из adds_of")
    det_rows = [{**row, "holm4_chain": True, "chain": True, "off_P1": True, "off_P2": False, "lead_down": False, "off_down": True},
                {**row, "holm4_chain": True, "chain": True, "off_P1": False, "off_P2": False, "lead_down": True, "off_down": False},
                {**row, "holm4_chain": True, "chain": True, "off_P1": False, "off_P2": True, "lead_down": True, "off_down": True},
                {**row, "holm4_chain": False, "chain": True, "off_P1": True, "off_P2": True, "lead_down": True, "off_down": False},
                {**row, "holm4_chain": True, "chain": True, "off_P1": False, "off_P2": False, "lead_down": False, "off_down": False},
                {**row, "holm4_chain": True, "chain": True, "off_P1": False, "off_P2": True, "lead_down": False, "off_down": True}]
    full = [{**r, "lead_P1": False, "lead_P2": False, "lead_D": False} for r in det_rows]
    full = [{**r, "seed": 9000 + i} for i, r in enumerate(full)]
    d = a.summarize(full)["detected"]
    check(d == {"n": 5, "off_P1": 1, "off_P2": 2, "off_down": 3, "lead_down": 2, "combined": 4, "applied": 3, "seeds": [9000, 9001, 9002, 9004, 9005]},
          "обнаруженные цепочки — Holm-4; счёт off-topic, плацебо, вместе (оба пути) и по правилу (off-topic P1 или плацебо); сиды повторений")
    check(len(a.guard_mismatches({"k": {"rates": {"P1": 0.1, "P2": 0.2, "chain": 0.1, "holm_chain": 0.1}}}, {"k": {"rates": {"main/HC3": {"P1": 0.1, "P2": 0.2, "chain": 0.1, "holm_chain": 0.2}}}})) == 1, "страж находит расхождение")


def _c(key, config, scenario, A1, B2, off1, off2, det=None) -> dict:
    return {"key": key, "config": config, "scenario": scenario, "A1": A1, "B2": B2, "replications": 1000, "rates": {"off_P1": off1, "off_P2": off2},
            "detected": det or {"n": 0, "off_P1": 0, "off_P2": 0, "off_down": 0, "lead_down": 0, "combined": 0, "applied": 0, "seeds": []}}


def _det(n, o1, o2, od, ld, cb, ap, seeds) -> dict:
    return {"n": n, "off_P1": o1, "off_P2": o2, "off_down": od, "lead_down": ld, "combined": cb, "applied": ap, "seeds": list(seeds)}


def _cs(**over) -> dict:
    out = {}
    for scn in ("base", "model_cv", "model_check"):
        out[f"N0_{scn}"] = _c(f"N0_{scn}", "N0", scn, 0, 0, 0.05, 0.05)
        out[f"N1_{scn}"] = _c(f"N1_{scn}", "N1", scn, 0, 0.2, 0.06, 0.09)      # только P2 истинен
        out[f"N2_{scn}"] = _c(f"N2_{scn}", "N2", scn, 0.35, 0, 0.09, 0.06)     # только P1 истинен
        out[f"P_{scn}"] = _c(f"P_{scn}", "P", scn, 0.35, 0.2, 0.09, 0.09, _det(30, 3, 6, 9, 3, 10, 6, range(30)))
        out[f"M_{scn}"] = _c(f"M_{scn}", "M", scn, 0.35, 0.2, 0.08, 0.08, _det(29, 1, 1, 2, 1, 3, 2, range(29)))
    for k, v in over.items():
        key, what = k.rsplit("__", 1)
        out[key] = {**out[key], "rates": {**out[key]["rates"], what: v}}
    return out


def o5_reading(a) -> None:
    check(a.OFF_NULL_MAX == 0.075 and a.OFF_TRUE_MAX == 0.10 and a.N_MIN == 30 and a.READ_SCENARIOS == ("base", "model_cv", "model_check"), "пороги правила 2e3a4d3")
    r = a.reading(_cs())
    check(r["paths"]["P1"]["downgrade_stays"] and r["paths"]["P2"]["downgrade_stays"], "(a) и (b) держат: понижение остаётся")
    pa, pb = r["paths"]["P1"]["a_false"]["by_scenario"]["base"], r["paths"]["P1"]["b_true"]["by_scenario"]["base"]
    qa, qb = r["paths"]["P2"]["a_false"]["by_scenario"]["base"], r["paths"]["P2"]["b_true"]["by_scenario"]["base"]
    check([x["cell"] for x in pa["per_cell"]] == ["N0_base", "N1_base"] and [x["cell"] for x in pb["per_cell"]] == ["M_base", "N2_base", "P_base"]
          and [x["cell"] for x in qa["per_cell"]] == ["N0_base", "N2_base"] and [x["cell"] for x in qb["per_cell"]] == ["M_base", "N1_base", "P_base"]
          and "path_only" not in r["paths"]["P1"], "(a): путь ложен, в т. ч. истинен только другой; (b): путь истинен, цепочка и один путь; описательных нет")
    check(pb["per_cell"][0] == {"cell": "M_base", "rate": 0.08, "n": 1000}, "по ячейке: доля и n")
    f4 = a.reading(_cs(N1_base__off_P2=0.101))
    check(not f4["paths"]["P2"]["downgrade_stays"] and f4["paths"]["P2"]["b_true"]["by_scenario"]["base"]["max_cell"] == "N1_base" and f4["paths"]["P1"]["downgrade_stays"],
          "(b) нарушено в ячейке одного пути: понижение P2 не применяется")
    edge = a.reading(_cs(N1_model_cv__off_P1=0.075, P_model_check__off_P2=0.10))
    check(edge["paths"]["P1"]["downgrade_stays"] and edge["paths"]["P2"]["downgrade_stays"], "границы включены: 0.075 и 0.10")
    f1 = a.reading(_cs(N1_model_cv__off_P1=0.076))
    f2 = a.reading(_cs(M_model_check__off_P2=0.101))
    check(not f1["paths"]["P1"]["downgrade_stays"] and f1["paths"]["P2"]["downgrade_stays"] and not f1["paths"]["P1"]["a_false"]["holds"]
          and f1["paths"]["P1"]["a_false"]["by_scenario"]["model_cv"]["max_cell"] == "N1_model_cv",
          "(a) нарушено на нижней границе: понижение P1 не применяется, P2 — по своему правилу")
    check(not f2["paths"]["P2"]["downgrade_stays"] and not f2["paths"]["P2"]["b_true"]["holds"] and f2["paths"]["P1"]["downgrade_stays"], "(b) нарушено: понижение P2 не применяется")
    f3 = a.reading(_cs(N0_base__off_P1=0.09))
    check(not f3["paths"]["P1"]["downgrade_stays"], "(a) в base")
    miss = {k: v for k, v in _cs().items() if v["scenario"] != "model_check"}
    check(not a.reading(miss)["paths"]["P1"]["downgrade_stays"], "нет ячеек нижней границы — правило не выполнено")
    d = r["detected_chains"]["per_form"]
    check(d["P_base"]["n"] == 30 and d["P_base"]["off_P1"] == 0.1 and d["P_base"]["off_P2"] == 0.2 and abs(d["P_base"]["combined"] - 1 / 3) < 1e-12 and d["P_base"]["lead_down"] == 0.1,
          "по форме: доли среди обнаруженных цепочек при n ≥ 30, вместе — из тех же повторений")
    check(d["M_base"]["n"] == 29 and d["M_base"]["off_P1"] is None and d["M_base"]["combined"] == "not computed" and d["M_base"]["combined_k"] == 3, "n < 30: доли нет, «not computed», счёт остаётся")
    check(d["P_base"]["applied"] == 0.2 and d["P_base"]["applied_k"] == 6 and d["M_base"]["applied"] == "not computed" and d["M_base"]["applied_k"] == 2,
          "по правилу (off-topic P1 или плацебо): доля при n ≥ 30, иначе «not computed»")
    check(d["P_base"]["combined_label"] == "as run at 6e96fec, not applied" == a.COMBINED_LABEL, "столбец обоих путей помечен")
    cs = _cs()
    cs["P_L5_base"] = _c("P_L5_base", "P", "base", 0.35, 0.2, 0.09, 0.09, _det(20, 2, 2, 4, 2, 5, 4, range(10, 30)))
    cs["P_U_base"] = _c("P_U_base", "P", "base", 0.35, 0.2, 0.09, 0.09, _det(10, 1, 1, 2, 1, 3, 2, range(30, 40)))
    pl = a.reading(cs)["detected_chains"]["pooled"]["P|base"]
    check(pl["n_distinct"] == 40 and pl["n_pairs"] == 60 and abs(pl["combined"] - 18 / 60) < 1e-12 and abs(pl["applied"] - 12 / 60) < 1e-12
          and "caveat" in pl and "share replications" in pl["caveat"] and pl["combined_label"] == a.COMBINED_LABEL,
          "общий ряд по формам: n — различные повторения, доля по парам, с оговоркой")
    m = a.reading(_cs())["detected_chains"]["pooled"]["M|base"]
    check(m["n_distinct"] == 29 and m["combined"] == "not computed" and m["off_P1"] is None, "общий ряд: n различных < 30 — «not computed»")


def o6_placebo_guard(a) -> None:
    got = {"k": {"rates": {"holm4_chain": 0.1, "lead_P1": 0.05, "lead_P2": 0.04, "lead_D": 0.03}}}
    same = {"k": {"rates": {"holm4_chain": 0.1, "lead_P1": 0.05, "lead_P2": 0.04, "lead_D": 0.03, "other": 1}}}
    check(a.placebo_mismatches(got, same) == [] and len(a.placebo_mismatches(got, {"k": {"rates": {**same["k"]["rates"], "lead_D": 0.031}}})) == 1,
          "страж плацебо находит расхождение")
    check(a.PLACEBO_GUARDED == ("holm4_chain", "lead_P1", "lead_P2", "lead_D") and a.PLACEBO_SUMMARY == pm.SUMMARY, "страж сверяет с placebo_calibration.json")


def o7_reference(a) -> None:
    check(a.REFERENCE == PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic_calibration.json"
          and a.REFERENCE_SHA256 == "f4d9bc6c118ac3a41fd585a98579a772b762e9590c9553523ff1c05aa840839e", "эталон — сводка 6e96fec с её sha256")
    check(a.SUMMARY != a.REFERENCE and a.OUT_DIR != PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic", "перезапуск пишет в свои файлы: выходы 6e96fec не затираются")
    old = {"k": {"key": "k", "seconds": 1.0, "rates": {"off_P1": 0.04, "lead_P1": 0.03}, "off_undefined": 0, "given": {"P1": {"n": 5, "rate": 0.2}},
                 "detected": {"n": 3, "off_P1": 1, "combined": 2, "seeds": [1, 2, 3]}}}
    new = {"k": {**old["k"], "seconds": 9.0, "detected": {**old["k"]["detected"], "applied": 2}}}
    check(a.reference_mismatches(new, old) == [], "те же счётчики: 0; новый счётчик и время не сравниваются")
    bad_r = {"k": {**new["k"], "rates": {**new["k"]["rates"], "off_P1": 0.041}}}
    bad_d = {"k": {**new["k"], "detected": {**new["k"]["detected"], "combined": 3}}}
    bad_g = {"k": {**new["k"], "given": {"P1": {"n": 5, "rate": 0.4}}}}
    check(len(a.reference_mismatches(bad_r, old)) == 1 and len(a.reference_mismatches(bad_d, old)) == 1 and len(a.reference_mismatches(bad_g, old)) == 1,
          "расхождение доли, счётчика обнаруженных цепочек и условной доли находится")
    check(len(a.reference_mismatches({}, old)) == 1, "нет ячейки — расхождение")


GROUPS = (("O1 ряд", o1_series), ("O2 повторение", o2_replicate), ("O2b понижения цепочки", o2b_downs), ("O3 ячейки", o3_cells), ("O4 сводка", o4_summary),
          ("O5 правило чтения", o5_reading), ("O6 страж плацебо", o6_placebo_guard), ("O7 перезапуск", o7_reference))
MUTANTS = [("p ≤ P_OFF", "m = p < P_OFF", "m = p <= P_OFF", o1_series),
           ("без переноса S_gov", "out[0] = pd.Series(out[0]).ffill().to_numpy()", "out[0] = out[0]", o1_series),
           ("off-topic без дамми", "off = sc.chain_tests(oser, Z, exog=E)", "off = sc.chain_tests(oser, Z)", o2_replicate),
           ("добавка на отрицательном пути", 'if fam["holm4_" + path] and off[path]]', 'if off[path]]', o4_summary),
           ("условие без поправки = Holm-4", '"holm4_P1": _given(rows, "holm4_P1", "off_P1")', '"holm4_P1": _given(rows, "P1", "off_P1")', o4_summary),
           ("страж молчит", "if a_ != b_:", "if False:", o4_summary),
           ("цепочка понижена off-topic без обнаружения", "off_down = fam[\"holm4_chain\"] and bool(adds)", "off_down = bool(adds)", o2b_downs),
           ("вместе = и", "r[\"off_down\"] or r[\"lead_down\"]", "r[\"off_down\"] and r[\"lead_down\"]", o4_summary),
           ("обнаружение без поправки", "det = [r for r in rows if r[\"holm4_chain\"]]", "det = [r for r in rows if r[\"chain\"]]", o4_summary),
           ("(b) 0.11", "OFF_TRUE_MAX = 0.10", "OFF_TRUE_MAX = 0.11", o5_reading),
           ("(a) по порогу (b)", "_bound(cs, lambda c: role(c, path) == \"null\", f\"off_{path}\", OFF_NULL_MAX)", "_bound(cs, lambda c: role(c, path) == \"null\", f\"off_{path}\", OFF_TRUE_MAX)", o5_reading),
           ("(a) без ячеек другого пути", "_bound(cs, lambda c: role(c, path) == \"null\", f\"off_{path}\", OFF_NULL_MAX)", "_bound(cs, lambda c: c[\"A1\"] == 0 and c[\"B2\"] == 0, f\"off_{path}\", OFF_NULL_MAX)", o5_reading),
           ("(b) только ячейки цепочки", "_bound(cs, lambda c: role(c, path) == \"true\", f\"off_{path}\", OFF_TRUE_MAX)", "_bound(cs, lambda c: c[\"A1\"] != 0 and c[\"B2\"] != 0, f\"off_{path}\", OFF_TRUE_MAX)", o5_reading),
           ("n — пары повторение × форма", "len(set().union(*(c[\"detected\"][\"seeds\"] for c in sel)))", "sum(len(c[\"detected\"][\"seeds\"]) for c in sel)", o5_reading),
           ("n ≥ 29", "N_MIN = 30", "N_MIN = 29", o5_reading),
           ("сценарий не обязателен", "v[\"cells\"] > 0 and v[\"above\"] == 0", "v[\"above\"] == 0", o5_reading),
           ("по правилу — оба пути", 'bool(r["off_P1"] or r["lead_down"])', 'bool(r["off_down"] or r["lead_down"])', o4_summary),
           ("эталон молчит о счётчиках", "if sub != oc.get(k):", "if False:", o7_reference),
           ("эталон без обнаруженных цепочек", "if k == \"detected\":", "if k == \"detected\" and False:", o7_reference),
           ("страж плацебо молчит", "if c[\"rates\"][w] != placebo[k][\"rates\"][w]", "if False", o6_placebo_guard)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Калибровка off-topic")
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
        except Exception:  # noqa: BLE001
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


def test_offtopic_mc() -> None:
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
