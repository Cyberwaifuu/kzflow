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
import pandas as pd  # noqa: E402

import sentiment_chain as sc  # noqa: E402
import test_sentiment_chain as tsc  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "class2_variants.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None
HOLIDAYS = ["2025-12-16", "2026-01-01", "2026-01-02", "2026-01-07", "2026-03-08", "2026-03-09", "2026-03-21", "2026-03-22", "2026-03-23",
            "2026-03-24", "2026-03-25", "2026-05-01", "2026-05-07", "2026-05-09", "2026-05-11", "2026-05-27", "2026-07-06"]


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("class2_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def v1_dates(a) -> None:
    ev = a.event_dates()
    check(ev["holiday"] == HOLIDAYS, "17 нерабочих дней записи, 2026-08-30 нет")
    check(ev["base_rate"] == ["2026-01-23", "2026-03-06", "2026-04-24", "2026-06-05", "2026-07-24"], "решения по ставке по дате объявления, только окно")
    check(len(ev["inflation"]) == 9 and ev["inflation"][0] == "2025-12-01" and ev["inflation"][-1] == "2026-08-03", "9 релизов инфляции в окне")


def v2_columns(a) -> None:
    days = pd.period_range("2025-12-01", periods=274, freq="D")
    col = a.day_column(days, ["2026-01-23"], *a.EVENT_WINDOW)
    i = list(days).index(pd.Period("2026-01-23", "D"))
    check(a.EVENT_WINDOW == (0, 1) and col[i] == 1 and col[i + 1] == 1 and col[i + 2] == 0 and col[i - 1] == 0 and col.sum() == 2, "событие: день и следующий")
    cols, dropped = a.item4_exog(days, a.event_dates())
    hi = [list(days).index(pd.Period(d, "D")) for d in HOLIDAYS]
    check(cols["holiday"].sum() == 17 and all(cols["holiday"][j] == 1 for j in hi), "праздник: сам день, 17 единиц")
    check(dropped == ["inflation 2025-12-01"] and cols["inflation"][:2].sum() == 0 and cols["inflation"].sum() == 16
          and cols["base_rate"].sum() == 10, "релиз 2025-12-01 без строки регрессии — выброшен и назван; столбцы 16 и 10 единиц")
    check(all(cols[k][sc.LAG_RANGE:].sum() > 0 for k in cols), "у каждого столбца есть строки регрессии")


def v3_variants(a) -> None:
    fr = tsc.series_frame()
    r = a.item4_variants(fr, a.event_dates())
    check(r["4a"]["n_regressors"] == 29 and r["4b"]["n_regressors"] == 31 and r["4a"]["columns"] == ["holiday"]
          and r["4b"]["columns"] == ["holiday", "base_rate", "inflation"], "4a: праздники (29 регрессоров); 4b: и события (31)")
    check(set(r["4a"]) >= {"item7_outcome", "P1_p", "sign_C7_P1"} and r["4a"]["P1_p"] != sc.run_chain(fr, boot=False)["P1_p"], "тест основного; праздники меняют p")


def v4_loo(a) -> None:
    docs = pd.DataFrame({"actor_type": ["mass", "mass", "blogger", "mass"], "channel_or_portal": ["@zakonkz", "@qumash_kz", "@zakonkz", "@zakonkz"]})
    check(list(a.loo_mask(docs, "@zakonkz")) == [False, True, True, False], "убраны только mass-документы канала")
    check(a.LOO == {"@zakonkz": 67880, "@qumash_kz": 56966}, "ожидаемые числа документов")


GROUPS = (("V1 даты", v1_dates), ("V2 столбцы", v2_columns), ("V3 варианты", v3_variants), ("V4 leave-one-out", v4_loo))
MUTANTS = [("окно — один день", "EVENT_WINDOW = (0, 1)", "EVENT_WINDOW = (0, 0)", v2_columns),
           ("без переносов", "if d.get(\"day_off\"):", "if False:", v1_dates),
           ("без выброса", "if (idx + last) < K:", "if False:", v2_columns),
           ("убраны и посты", "(docs[\"actor_type\"] == \"mass\") & (docs[\"channel_or_portal\"] == channel)", "(docs[\"channel_or_portal\"] == channel)", v4_loo),
           ("ставка по дате вступления", "x[\"announced\"]", "x[\"effective\"]", v1_dates)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/class2_variants.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Пункты аудита 4 и 8")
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


def test_class2_variants() -> None:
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
