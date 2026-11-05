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

MODULE = PROJECT_ROOT / "scripts" / "chain_ty.py"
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
    mod = types.ModuleType("chain_ty_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def _inputs(seed: int = 9000):
    fr = tsc.series_frame(seed)
    series = {c: fr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    return series, Z, sc.calendar_exog(sc.frame_periods(fr))


def t1_reproduce(a) -> None:
    ok = True
    for seed in (9000, 9010):
        series, Z, E = _inputs(seed)
        got = a.ty_tests(series, Z, E, K=sc.LAG_RANGE)
        ref = sc.chain_tests(series, Z, exog=E)
        ok = ok and all(got[k] == ref[k] for k in ("P1", "P1_p", "P1_maxt", "P2", "P2_p", "P2_maxt", "D", "D_p", "D_maxt", "p_chain", "n_rows"))
    check(ok, "7 лагов: P1, P2, D, цепочка = chain_tests точно (два сида)")


def t2_design(a) -> None:
    series, Z, E = _inputs()
    r = a.ty_tests(series, Z, E)
    check(a.K_TY == 8 and a.K_TEST == 7 and r["n_rows"] == 266 and r["n_regressors"] == 31 and r["lags"] == 8 and r["tested_lags"] == 7,
          "8 лагов, лаги 1–7 тестируются, 266 строк, 31 регрессор")
    check(r["P1_p"] != sc.chain_tests(series, Z, exog=E)["P1_p"] or r["P1_maxt"] != sc.chain_tests(series, Z, exog=E)["P1_maxt"],
          "восьмой лаг меняет статистику (не тот же тест)")
    X, names = sc.lagged(series, 8)
    check("S_gov_L8" in names and "S_mass_L8" in names and "S_blog_L8" in names, "восьмой лаг у всех трёх рядов, собственные включены")


def t3_decisions(a) -> None:
    series, Z, E = _inputs()
    r = a.ty_tests(series, Z, E)
    fam = sc.family_decisions(r)
    check(r["p_chain"] == max(r["P1_p"], r["P2_p"]) and r["chain"] == (r["P1"] and r["P2"]), "цепочка: IUT, большее p")
    check(all(r[k] == fam[k] for k in fam) and r["item7_statement"] == sc.ITEM7_STATEMENT[fam["item7_outcome"]], "Holm-4 и формулировка п. 7")
    check(a.LABEL.startswith("not size-controlled") and "fragility" in a.LABEL, "метка: не контролирует размер, не входит в хрупкость")


def t4_sums(a) -> None:
    series, Z, E = _inputs()
    s = a.own_lag_sums(series, E)
    ok = True
    for c in sc.SERIES_ORDER:
        X, _ = sc.lagged(series, 7, (c,))
        X = np.column_stack([X, E[7:]])
        b = np.linalg.lstsq(X, series[c][7:], rcond=None)[0]
        ok = ok and abs(s[c] - float(b[1:8].sum())) < 1e-12
    check(ok and set(s) == set(sc.SERIES_ORDER), "сумма коэффициентов лагов 1–7 собственного ряда, константа и дамми в регрессии")


GROUPS = (("T1 воспроизведение", t1_reproduce), ("T2 дизайн", t2_design), ("T3 решения", t3_decisions), ("T4 описательно", t4_sums))
MUTANTS = [("тест на 8 лагах", "for j in range(1, K_test + 1)]\n    ib", "for j in range(1, K + 1)]\n    ib", t2_design),
           ("без дамми", "X = np.column_stack([X, E[K:]])", "X = X", t1_reproduce),
           ("цепочка — меньшее p", "out[\"p_chain\"] = max(out[\"P1_p\"], out[\"P2_p\"])", "out[\"p_chain\"] = min(out[\"P1_p\"], out[\"P2_p\"])", t3_decisions),
           ("сумма без первого лага", "float(b[1:K + 1].sum())", "float(b[2:K + 1].sum())", t4_sums),
           ("D по лагам блогеров", "\"D\": (Bc[:, 1], Vm, ig)", "\"D\": (Bc[:, 1], Vm, ib)", t1_reproduce)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/chain_ty.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Вариант Тоды–Ямамото")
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


def test_chain_ty() -> None:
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
