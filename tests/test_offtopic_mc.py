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


def o3_cells(a) -> None:
    cs = a.cells()
    grid = {c["key"]: c for c in cd.cells()}
    check(len(cs) == 60 and all(c == grid[c["key"]] for c in cs) and all(c["T"] == 274 for c in cs), "60 ячеек сетки при T = 274")
    check(a.role({"A1": 0, "B2": 0.2}, "P1") == "null" and a.role({"A1": 0.35, "B2": 0.2}, "P1") == "true" and a.role({"A1": 0.35, "B2": 0}, "P2") == "null", "роль пути по истинному эффекту")
    check(a.REPS == 1000 and a.SEED0 == cd.SEED0, "1000 повторений, сиды сетки")


def o4_summary(a) -> None:
    row = {"off_defined": True, "P1": True, "P2": False, "chain": False, "holm_chain": False, "holm4_P1": True, "holm4_P2": False, "off_P1": True, "off_P2": False, "adds": ["P1"]}
    rows = [row, {**row, "off_P1": False, "holm4_P1": False, "adds": []}, {**row, "P1": False, "holm4_P1": False, "off_P1": False, "off_P2": True, "adds": []}]
    s = a.summarize(rows)
    check(s["off_undefined"] == 0 and a.summarize([*rows, {**row, "off_defined": False, "off_P1": False}])["off_undefined"] == 1 and abs(s["rates"]["off_P1"] - 1 / 3) < 1e-12 and abs(s["rates"]["off_P2"] - 1 / 3) < 1e-12 and abs(s["rates"]["adds_any"] - 1 / 3) < 1e-12, "доли")
    check(s["given"]["P1"] == {"n": 2, "rate": 0.5} and s["given"]["holm4_P1"] == {"n": 1, "rate": 1.0} and s["given"]["P2"] == {"n": 0, "rate": None}, "условные доли с n")
    check(a.adds_of({"holm4_P1": True, "holm4_P2": False}, {"P1": True, "P2": True}) == ["P1"] and a.adds_of({"holm4_P1": False, "holm4_P2": False}, {"P1": True, "P2": True}) == [],
          "добавка только на пути с положительным основным (Holm-4)")
    check(a.adds_of is not None and "adds_of(fam, off)" in MODULE.read_text(encoding="utf-8"), "повторение берёт добавки из adds_of")
    check(len(a.guard_mismatches({"k": {"rates": {"P1": 0.1, "P2": 0.2, "chain": 0.1, "holm_chain": 0.1}}}, {"k": {"rates": {"main/HC3": {"P1": 0.1, "P2": 0.2, "chain": 0.1, "holm_chain": 0.2}}}})) == 1, "страж находит расхождение")


GROUPS = (("O1 ряд", o1_series), ("O2 повторение", o2_replicate), ("O3 ячейки", o3_cells), ("O4 сводка", o4_summary))
MUTANTS = [("p ≤ P_OFF", "m = p < P_OFF", "m = p <= P_OFF", o1_series),
           ("без переноса S_gov", "out[0] = pd.Series(out[0]).ffill().to_numpy()", "out[0] = out[0]", o1_series),
           ("off-topic без дамми", "off = sc.chain_tests(oser, Z, exog=E)", "off = sc.chain_tests(oser, Z)", o2_replicate),
           ("добавка на отрицательном пути", 'if fam["holm4_" + path] and off[path]]', 'if off[path]]', o4_summary),
           ("условие без поправки = Holm-4", '"holm4_P1": _given(rows, "holm4_P1", "off_P1")', '"holm4_P1": _given(rows, "P1", "off_P1")', o4_summary),
           ("страж молчит", "if a_ != b_:", "if False:", o4_summary)]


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
