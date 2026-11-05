# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import parquet_io as pio  # noqa: E402
import sentiment_estimate as se  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "stationarity_check.py"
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
    mod = types.ModuleType("stationarity_check_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def frame(walk: bool = True) -> pd.DataFrame:
    r = np.random.default_rng(11)
    n = 274
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.5 * ar[i - 1] + r.standard_normal()
    blog = np.cumsum(r.standard_normal(n)) if walk else r.standard_normal(n)
    idx = pd.period_range("2025-12-01", periods=n, freq="D")
    return pd.DataFrame({"period": idx.astype(str), "S_gov": r.standard_normal(n), "S_blog": blog, "S_mass": ar})


def s1_same(a) -> None:
    fr = frame()
    got = a.check_frame(fr)
    idx = pd.PeriodIndex(fr["period"], freq="D")
    same = all(got["series"][c] == se.stationarity(pd.Series(fr[c].to_numpy(dtype=float), index=idx)) for c in ("S_gov", "S_blog", "S_mass"))
    check(same and list(got["series"]) == ["S_gov", "S_blog", "S_mass"], "по каждому ряду — результат функции 5c8b6fd, три ряда")
    check(got["series"]["S_blog"]["verdict"] != "stationary" and got["series"]["S_gov"]["verdict"] == "stationary", "контроль: случайное блуждание не стационарно, белый шум стационарен")


def s2_reaction(a) -> None:
    check(a.reaction({"S_gov": "stationary", "S_blog": "inconclusive", "S_mass": "stationary"})
          and a.reaction({"S_gov": "unit_root", "S_blog": "stationary", "S_mass": "stationary"})
          and not a.reaction({"S_gov": "stationary", "S_blog": "stationary", "S_mass": "stationary"}), "реакция — любой ряд не stationary")
    got = a.check_frame(frame())
    check(got["reaction_triggered"] == a.reaction({c: v["verdict"] for c, v in got["series"].items()}) and got["reaction_triggered"],
          "реакция на данных с блужданием — да, из вердиктов")


def s3_run(a) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        fr = frame()
        pio.to_parquet(fr, d / "deconvolution.parquet")
        s = a.run(d, d / "out.json")
        saved = json.loads((d / "out.json").read_text(encoding="utf-8"))
        check(saved["input"]["file"] == "deconvolution.parquet" and len(saved["input"]["sha256"]) == 64 and saved["reaction_run"] is False
              and s["reaction_triggered"] == saved["reaction_triggered"], "выход записан: файл, SHA-256, реакция не запущена")
        check(saved["rule"].startswith("a09bfe6 item 3"), "правило в выходе")


GROUPS = (("S1 функция", s1_same), ("S2 реакция", s2_reaction), ("S3 запуск", s3_run))
MUTANTS = [("реакция — все", "return any(v != \"stationary\" for v in verdicts.values())", "return all(v != \"stationary\" for v in verdicts.values())", s2_reaction),
           ("ряд пропущен", "SERIES = (\"S_gov\", \"S_blog\", \"S_mass\")", "SERIES = (\"S_gov\", \"S_mass\")", s1_same),
           ("лаг ADF задан", "se.stationarity(pd.Series(frame[c].to_numpy(dtype=float), index=idx))", "se.stationarity(pd.Series(frame[c].to_numpy(dtype=float), index=idx), adf_lags=1)", s1_same)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/stationarity_check.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("ADF/KPSS по рядам деконволюции")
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


def test_stationarity_check() -> None:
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
