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

import _chain_mc as cm  # noqa: E402
import _chain_subset_mc as cs  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_subset_dummies_mc.py"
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
    mod = types.ModuleType("subset_dummies_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def inp() -> dict:
    r = np.random.default_rng(11)
    n = 3 * cm.T * 12
    layer = np.tile(np.repeat(np.arange(3), 12), cm.T)
    day = np.repeat(np.arange(cm.T), 36)
    keep = ~((layer == 0) & (day == 5))    # пустой день S_gov: его заполняет перенос
    return {"day": day[keep], "layer": layer[keep], "p": r.uniform(0.2, 0.95, n)[keep], "keyword_pass": (r.random(n) < 0.5)[keep],
            "mu": np.zeros(3), "sigma": np.full(3, 0.5)}


def cell(cfg: str = "N2") -> dict:
    return next(c for c in cs.cells() if c["config"] == cfg and c["shape"] == "L1" and c["calibration"] == "calibrated")


def s1_guard(a) -> None:
    d = inp()
    for s in (9000, 9001):
        got = a.replicate(d, cell(), s, dummies=False)
        ref = cs.replicate(d, cell(), s)["deconv"]
        check(repr(got) == repr(ref), f"сид {s}: без дамми = ряду deconv записанной сетки")


def s2_dummies(a) -> None:
    d = inp()
    got = a.replicate(d, cell(), 9000)
    no = a.replicate(d, cell(), 9000, dummies=False)
    check(got["P2_p"] != no["P2_p"] or got["P1_p"] != no["P1_p"], "дамми меняют p")
    captured = {}
    real = sc.chain_tests
    a.sc.chain_tests = lambda series, Z, **k: captured.update(k) or real(series, Z, **k)
    try:
        a.replicate(d, cell(), 9000)
    finally:
        a.sc.chain_tests = real
    check(np.array_equal(captured["exog"], cd.primary_exog(cm.T)) and captured["exog"].shape == (274, 6), "exog — дамми основного теста, 274 × 6")
    check({"holm4_chain", "holm4_P1", "holm4_P2", "holm4_direct"} <= set(got), "решения семьи из четырёх есть")


def s3_cells(a) -> None:
    c = a.all_cells()
    check(len(c) == 192 and {x["subset"] for x in c} == set(cs.SUBSETS) and "host:government" not in {x["subset"] for x in c}, f"32 × 6 = 192, без host:government ({len(c)})")
    ref = {k["key"] for k in cs.cells()}
    check(all(x["base_key"] in ref for x in c) and all(not x["boot"] for x in c), "ячейки записанных сеток, без CBB")
    check(a.REPS == cm.REPS == 1000 and a.SEED0 == cm.SEED0 == 9000, "1000 повторений, сиды 9000…")
    check(all(":" not in x["key"] for x in c), "ключ годится для имени файла")
    check(a.GUARD_CELL in ref, "ячейка стража — из записанных")


def s4_size(a) -> None:
    def res(p2):
        return {"rates": {"P2": p2, "chain": 0.01, "P1": 0.5}}
    ok = {f"k{i}": res(0.05) for i in range(32)}
    s = a.size_of(ok)
    check(s["holds_size"] and s["P2_max"]["rate"] == 0.05 and s["specification"] == "with dummies", "держит: максимум, спецификация названа")
    bad = {**ok, "k3": res(0.0751)}
    check(not a.size_of(bad)["holds_size"] and a.size_of(bad)["P2_failures"] == [{"rate": 0.0751, "cell": "k3"}], "выше 0.075 в одной ячейке — не держит")
    check(a.size_of({**ok, "k3": res(0.075)})["holds_size"], "ровно 0.075 держит")
    rec = {"cells": {"N2_L1_calibrated": {"series": {"deconv": {"P1": 0.5, "P2": 0.05, "D": 0.1, "chain": 0.02, "holm_chain": 0.02, "holm_direct": 0.1}}}}}
    same = {"P1": 0.5, "P2": 0.05, "D": 0.1, "chain": 0.02, "holm_chain": 0.02, "holm_direct": 0.1}
    check(a.guard_mismatches(same, rec, "N2_L1_calibrated") == [], "страж: те же доли")
    check(len(a.guard_mismatches({**same, "P2": 0.051}, rec, "N2_L1_calibrated")) == 1, "страж находит расхождение")


GROUPS = (("S1 страж", s1_guard), ("S2 дамми", s2_dummies), ("S3 ячейки", s3_cells), ("S4 размер", s4_size))
MUTANTS = [("другие Z", "np.random.default_rng(s).standard_normal", "np.random.default_rng(s + 1).standard_normal", s1_guard),
           ("без переноса S_gov", "cs.carry_gov(cs.deconv_defined(ds))", "cs.deconv_defined(ds)", s1_guard),
           ("дамми всегда", "exog = cd.primary_exog(cm.T) if dummies else None", "exog = cd.primary_exog(cm.T)", s1_guard),
           ("без дамми всегда", "exog = cd.primary_exog(cm.T) if dummies else None", "exog = None", s2_dummies),
           ("пять подмножеств", "for name in cs.SUBSETS for c in cs.cells()]", "for name in cs.SUBSETS[1:] for c in cs.cells()]", s3_cells),
           ("сдвиг сидов", "SEED0 = cm.SEED0", "SEED0 = cm.SEED0 + 1", s3_cells),
           ("порог мягче", "x[\"rate\"] > SIZE_MAX + 1e-12", "x[\"rate\"] > 0.08", s4_size),
           ("страж молчит", "if a_ != b_:", "if False:", s4_size)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Нулевые ячейки подмножеств с дамми")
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


def test_subset_dummies_mc() -> None:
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
