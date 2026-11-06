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
from scipy import stats  # noqa: E402

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import chain_comparison as cc  # noqa: E402
import test_chain_dummies_mc as tcd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_comparison_mc.py"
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
    mod = types.ModuleType("comparison_mc_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def q1_replicate(a) -> None:
    inp = tcd._inp(T=120)
    c = {**tcd._cell(cd, "base", 120), "A1": 0.35, "B2": 0.05, "G": 0.25, "F": 0}
    E = cd.primary_exog(120)
    got = a.replicate(inp, c, 9000, E)
    _, ds = cd.scenario_series(inp, c, 9000, None)
    r = cc.comparison({k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}, E)
    check(got["diff"] == r["diff"] and got["se"] == r["se_diff"] and got["reject"] == bool(abs(r["diff"] / r["se_diff"]) > stats.norm.ppf(0.975)),
          "повторение: тест реальных данных на ряде сетки, дамми основного")
    cm = {**tcd._cell(cd, "model_cv", 120), "A1": 0.35, "B2": 0.25, "G": 0.25, "F": 0}
    check(np.isfinite(a.replicate(inp, cm, 9001, E)["se"]), "нижняя граница считается")
    real = a.cc.comparison
    try:
        a.cc.comparison = lambda series, E: {"diff": 1.8, "se_diff": 1.0}
        mid = a.replicate(inp, c, 9000, E)["reject"]
        a.cc.comparison = lambda series, E: {"diff": -2.0, "se_diff": 1.0}
        far = a.replicate(inp, c, 9000, E)["reject"]
    finally:
        a.cc.comparison = real
    check(mid is False and far is True and a.Z == stats.norm.ppf(0.975), "двусторонний 5 %: |z| 1.8 — нет, 2.0 — да")


def q2_cells(a) -> None:
    cs = a.cells()
    check(len(cs) == 96 and {c["B2"] for c in cs} == {0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40}
          and all(c["G"] == 0.25 and c["A1"] == 0.35 and c["F"] == 0 and c["T"] == 274 and c.get("mapping", "A") == "A" for c in cs)
          and {c["scenario"] for c in cs} == {"base", "model_cv", "model_check"} and {c["shape"] for c in cs} == set(am.SHAPES),
          "96 точек записи: G 0.25, B2 из записи, A1 0.35, четыре формы, base и две нижние границы")
    check(a.REPS == 1000 and a.SEED0 == cd.SEED0 == 9000, "1000 повторений, сиды сетки")


def q3_summary(a) -> None:
    rows = [{"diff": 0.1 * i, "se": 0.2 + 0.01 * i, "reject": i % 2 == 0} for i in range(11)]
    s = a.summarize(rows)
    check(abs(s["rate"] - 6 / 11) < 1e-12 and s["median_se"] == 0.25 and abs(s["median_diff"] - 0.5) < 1e-12 and s["n"] == 11, "доля отказов, медианы SE и разности, n")
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    check(abs(a.mdd_observed(0.25) - z * 0.25) < 1e-12 and abs(z - 2.8016) < 1e-4, "наблюдаемая MDD80 = (z0.975 + z0.8) · медиана SE")
    pts = {0.25: {"rate": 0.9}, 0.20: {"rate": 0.7}, 0.15: {"rate": 0.4}, 0.0: {"rate": 0.05}, -0.05: {"rate": 0.1}, -0.15: {"rate": 0.3}}
    m = a.mdd_true(pts)
    check(abs(m["government"]["mdd"] - am.mde({0.25: 0.9, 0.20: 0.7, 0.15: 0.4})) < 1e-12 and m["blogger"]["mdd"] is None
          and m["blogger"]["largest_rate"] == 0.3 and m["blogger"]["at"] == 0.15, "истинная MDD80 по стороне; не достигнута — наибольшая доля")
    check(m["government"]["points"] == [0.15, 0.2, 0.25] and m["blogger"]["points"] == [0.05, 0.15], "стороны не смешиваются; ноль — ни в одной")


GROUPS = (("Q1 повторение", q1_replicate), ("Q2 точки", q2_cells), ("Q3 сводка", q3_summary))
MUTANTS = [("без дамми", "cc.comparison(series, E)", "cc.comparison(series, None)", q1_replicate),
           ("порог 1.645", "abs(r[\"diff\"] / r[\"se_diff\"]) > Z", "abs(r[\"diff\"] / r[\"se_diff\"]) > 1.645", q1_replicate),
           ("G другой", "G_TOTAL = 0.25", "G_TOTAL = 0.20", q2_cells),
           ("MDD без z0.8", "Z_MDD = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)", "Z_MDD = stats.norm.ppf(0.975)", q3_summary),
           ("стороны смешаны", "if d > 0}", "if d != 0}", q3_summary)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "tests/_comparison_mc.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("MDD80 сравнения")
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


def test_comparison_mc() -> None:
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
