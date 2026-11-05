# -*- coding: utf-8 -*-
from __future__ import annotations

import itertools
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

MODULE = PROJECT_ROOT / "scripts" / "channel_entry.py"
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
    mod = types.ModuleType("channel_entry_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def c1_mask(a) -> None:
    docs = pd.DataFrame({"actor_type": ["mass", "mass", "blogger", "government", "mass"],
                         "channel_or_portal": ["@atamekenbusiness", "@zakonkz", "@atamekenbusiness", "@ForbesKaz", "@manualanomics"]})
    check(list(a.fixed_panel_mask(docs)) == [False, True, True, True, False], "убраны только mass-документы семи каналов")
    check(len(a.CHANNELS) == 7 and a.REMOVED_EXPECTED == 17133, "семь каналов записи; ожидается 17 133 убранных документа")


def c2_steps(a) -> None:
    idx = pd.period_range("2026-02-03", periods=5, freq="D")
    E = a.step_exog(idx, ("2026-02-05",))
    check(E[:, 0].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0], "ступень с даты входа включительно")
    check(a.STEP_DATES == ("2026-02-05", "2026-04-28", "2026-07-24"), "три входа, остающиеся до конца окна")
    fr = tsc.series_frame()
    series = {c: fr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    cal = sc.calendar_exog(sc.frame_periods(fr))
    r0 = a.variant_result(series, cal)
    ref = sc.run_chain(fr, boot=False)
    check(all(r0[k] == ref[k] for k in ("P1_p", "P2_p", "D_p", "p_chain", "item7_outcome", "sign_C7_P1", "sign_C7_P2")),
          "без ступеней — тот же результат, что run_chain (p, исход Holm-4, знаки C7)")
    r1 = a.variant_result(series, np.column_stack([cal, a.step_exog(sc.frame_periods(fr), a.STEP_DATES)]))
    check(r1["n_regressors"] == 31 and r1["P1_p"] != r0["P1_p"], "ступени входят в регрессию (31 регрессор), p меняется")


def _brute(y, m, h):
    T = len(y)
    best = (np.inf, None)
    for bs in itertools.combinations(range(h, T - h + 1), m):
        cuts = (0, *bs, T)
        if any(cuts[i + 1] - cuts[i] < h for i in range(m + 1)):
            continue
        ssr = sum(((y[cuts[i]:cuts[i + 1]] - y[cuts[i]:cuts[i + 1]].mean()) ** 2).sum() for i in range(m + 1))
        if ssr < best[0] - 1e-12:
            best = (ssr, bs)
    return best


def c3_bai_perron(a) -> None:
    r = np.random.default_rng(5)
    y = np.r_[np.zeros(30), np.ones(25), np.zeros(25)] + 0.3 * r.standard_normal(80)
    got = a.bai_perron(y, trim=0.15, m_max=3)
    h = int(np.floor(0.15 * 80))
    bssr, bbs = _brute(y, 2, h)
    check(got["min_segment"] == h and abs(got["by_m"][2]["ssr"] - bssr) < 1e-9 and tuple(got["by_m"][2]["starts"]) == bbs, "m = 2: ДП = полный перебор (SSR и разрывы)")
    check(got["m"] == 2 and tuple(got["starts"]) == (30, 55), "BIC выбирает два настоящих разрыва (начала режимов 30 и 55)")
    w = a.bai_perron(r.standard_normal(200), trim=0.15, m_max=5)
    check(w["m"] == 0 and all(len(v["starts"]) == k for k, v in w["by_m"].items()), "белый шум: 0 разрывов")
    bic = got["by_m"][1]
    check(abs(bic["bic"] - (np.log(bic["ssr"] / 80) + 3 * np.log(80) / 80)) < 1e-12, "BIC: ln(SSR/T) + (2m + 1)·ln T / T")


def c4_near(a) -> None:
    days = pd.period_range("2025-12-01", periods=274, freq="D")
    i = list(days).index(pd.Period("2026-02-10", "D"))
    j = list(days).index(pd.Period("2026-03-20", "D"))
    near = a.near_entries([i, j], days)
    check(near[0]["near_entry"] == ["2026-02-05"] and near[1]["near_entry"] == [] and near[0]["date"] == "2026-02-10", "±7 дней от даты входа; дата — первый день режима")
    k = list(days).index(pd.Period("2026-02-13", "D"))
    check(a.near_entries([k], days)[0]["near_entry"] == [] and a.NEAR_DAYS == 7, "8 дней — не совпадение")


GROUPS = (("C1 маска", c1_mask), ("C2 ступени", c2_steps), ("C3 Бай–Перрон", c3_bai_perron), ("C4 совпадение", c4_near))
MUTANTS = [("убраны и посты", "(docs[\"actor_type\"] == \"mass\") & docs[\"channel_or_portal\"].isin(CHANNELS)", "docs[\"channel_or_portal\"].isin(CHANNELS)", c1_mask),
           ("ступень со следующего дня", "(days >= pd.Period(d, \"D\"))", "(days > pd.Period(d, \"D\"))", c2_steps),
           ("без обрезки", "h = int(np.floor(trim * T))", "h = 1", c3_bai_perron),
           ("штраф LWZ-подобный", "(2 * m + 1) * np.log(T) / T", "(2 * m + 1) * 0.299 * np.log(T) ** 2.1 / T", c3_bai_perron),
           ("окно 8 дней", "NEAR_DAYS = 7", "NEAR_DAYS = 8", c4_near)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/channel_entry.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Пункт аудита 6")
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


def test_channel_entry() -> None:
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
