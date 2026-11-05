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

import _chain_dummies_mc as cd  # noqa: E402
import chain_ty  # noqa: E402
import test_chain_dummies_mc as tcd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_persistence_mc.py"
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
    mod = types.ModuleType("persistence_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def p1_replicate(a) -> None:
    inp = tcd._inp(T=120)
    E = cd.primary_exog(120)
    ok = True
    for sname in ("base", "ar08", "model_cv"):
        c = tcd._cell(cd, sname, 120)
        got = a.replicate(inp, c, 9000, E)
        _, ds = cd.scenario_series(inp, c, 9000, None)
        series = {k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}
        ok = ok and got == chain_ty.own_lag_sums(series, E)
    check(ok, "сумма собственных лагов наблюдаемого ряда сетки, дамми основного (base, ar08, model_cv)")


def p2_cells(a) -> None:
    keys = [c["key"] for c in a.cells()]
    want = [f"{cfg}_L1_{sc}" for cfg in ("N0", "P") for sc in ("base", "ar02", "ar05", "ar08", "model_cv", "model_check")]
    check(keys == want and all(c["T"] == 274 and c.get("mapping", "A") == "A" for c in a.cells()), "12 ячеек записи, T = 274, отображение A")
    check(a.REPS == 200 and a.SEED0 == cd.SEED0 == 9000, "200 повторений, сиды 9000–9199")


def p3_summary(a) -> None:
    rows = [{"S_gov": float(i), "S_blog": float(2 * i), "S_mass": float(-i)} for i in range(101)]
    s = a.summarize(rows)
    check(s["S_gov"] == {"median": 50.0, "p5": 5.0, "p95": 95.0, "n": 101} and s["S_mass"]["p5"] == -95.0, "медиана, 5-й и 95-й процентили, n")


GROUPS = (("P1 повторение", p1_replicate), ("P2 ячейки", p2_cells), ("P3 сводка", p3_summary))
MUTANTS = [("без дамми", "return chain_ty.own_lag_sums(series, E)", "return chain_ty.own_lag_sums(series, None)", p1_replicate),
           ("процентили 10/90", "np.percentile(v, 5)", "np.percentile(v, 10)", p3_summary),
           ("одна конфигурация", "for cfg in (\"N0\", \"P\")", "for cfg in (\"P\",)", p2_cells),
           ("слои переставлены", "t.as_series(ds[\"main\"])", "t.as_series(ds[\"main\"][::-1])", p1_replicate)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "tests/_persistence_mc.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Наблюдаемая персистентность в ячейках сетки")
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


def test_persistence_mc() -> None:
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
