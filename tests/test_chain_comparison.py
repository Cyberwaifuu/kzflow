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

import sentiment_chain as sc  # noqa: E402
import test_sentiment_chain as tsc  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "chain_comparison.py"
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
    mod = types.ModuleType("comparison_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def _inp(seed=9000):
    fr = tsc.series_frame(seed)
    return {c: fr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}, sc.calendar_exog(sc.frame_periods(fr))


def m1_paths(a) -> None:
    ok = True
    for seed in (9000, 9010):
        s, E = _inp(seed)
        r = a.comparison(s, E)
        d = sc.path_details(s, E)
        ok = ok and r["C7_blog"] == d["C7_P2"] and r["se_blog"] == d["se_C7_P2"]
    check(ok, "C7_blog и SE = path_details C7_P2 точно (два сида)")
    s, E = _inp()
    X, names = sc.lagged(s, 7)
    X = np.column_stack([X, E[7:]])
    b = np.linalg.lstsq(X, s["S_mass"][7:], rcond=None)[0]
    check(abs(a.comparison(s, E)["C7_gov"] - sum(b[names.index(f"S_gov_L{j}")] for j in range(1, 8))) < 1e-10, "C7_gov — сумма лагов S_gov в уравнении S_mass")


def m2_difference(a) -> None:
    s, E = _inp()
    r = a.comparison(s, E)
    X, names = sc.lagged(s, 7)
    X = np.column_stack([X, E[7:]])
    y = s["S_mass"][7:]
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ (X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    u = (y - X @ b) / (1 - h)
    V = XtXi @ ((X * (u ** 2)[:, None]).T @ X) @ XtXi
    v = np.zeros(X.shape[1])
    for j in range(1, 8):
        v[names.index(f"S_gov_L{j}")] += 1
        v[names.index(f"S_blog_L{j}")] -= 1
    se = float(np.sqrt(v @ V @ v))
    check(abs(r["diff"] - (r["C7_gov"] - r["C7_blog"])) < 1e-14 and abs(r["se_diff"] - se) < 1e-12, "разность и её SE по полной ковариации HC3")
    check(abs(r["ci"][0] - (r["diff"] - 1.959963984540054 * r["se_diff"])) < 1e-12 and abs(r["ci"][1] - (r["diff"] + 1.959963984540054 * r["se_diff"])) < 1e-12,
          "95 % нормальный интервал")


GROUPS = (("M1 пути", m1_paths), ("M2 разность", m2_difference))
MUTANTS = [("без ковариации", "float(np.sqrt(v @ V @ v))", "float(np.sqrt(vg @ V @ vg + vb @ V @ vb))", m2_difference),
           ("90 % интервал", "stats.norm.ppf(0.975)", "stats.norm.ppf(0.95)", m2_difference),
           ("без дамми", "X = np.column_stack([X, E[K:]])", "X = X", m1_paths)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/chain_comparison.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Описательное сравнение C7_gov и C7_blog")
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


def test_chain_comparison() -> None:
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
