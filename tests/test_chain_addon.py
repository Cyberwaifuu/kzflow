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
from scipy import stats  # noqa: E402
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox  # noqa: E402

import parquet_io as pio  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import test_sentiment_chain as tsc  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "chain_addon.py"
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
    mod = types.ModuleType("chain_addon_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def _series_dir(d: Path) -> Path:
    fr = tsc.series_frame()
    for name, frame in (("deconvolution", fr), ("main", tsc.series_frame(9010)), ("off_topic", tsc.series_frame(9020))):
        pio.to_parquet(frame.assign(period=frame.index.astype(str)).reset_index(drop=True), d / f"{name}.parquet")
    return d


def a0_reproduce(a) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = _series_dir(Path(tmp))
        sc.run(d, d / "chain_test.json")
        out = d / "chain_addon.json"
        s = a.run(d, d / "chain_test.json", out)
        check(out.is_file() and s["reproduction"]["mismatches"] == [], "воспроизведение: 0 расхождений, выход записан")
        stored = json.loads((d / "chain_test.json").read_text(encoding="utf-8"))
        check(s["reproduction"]["checked"] == list(a.STORED) + ["breusch_godfrey"] and stored["deconvolution"]["P1_p"] == s["reproduction"]["values"]["P1_p"],
              "сверены C7, SE, p четырёх тестов и BG")
        bad = json.loads((d / "chain_test.json").read_text(encoding="utf-8"))
        bad["deconvolution"]["se_C7_P2"] += 1e-12
        (d / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
        out2 = d / "bad_addon.json"
        try:
            a.run(d, d / "bad.json", out2)
            stopped = False
        except SystemExit:
            stopped = True
        check(stopped and not out2.exists(), "расхождение SE в последнем знаке — остановка, выход не создан")
        bg = json.loads((d / "chain_test.json").read_text(encoding="utf-8"))
        bg["deconvolution"]["breusch_godfrey"]["P2"][3]["p"] += 1e-9
        (d / "bg.json").write_text(json.dumps(bg), encoding="utf-8")
        try:
            a.run(d, d / "bg.json", d / "bg_addon.json")
            stopped = False
        except SystemExit:
            stopped = True
        check(stopped, "расхождение p Бройша–Годфри — остановка")
    fr = tsc.series_frame()
    series = {c: fr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    E = sc.calendar_exog(sc.frame_periods(fr))
    fits = a.equation_fits(series, E)
    ref = sc.breusch_godfrey(series, E)
    same = all(float(acorr_breusch_godfrey(fits[p], nlags=k)[1]) == ref[p][k - 1]["p"] for p in ("P1", "P2") for k in range(1, 8))
    check(same and fits["P1"].nobs == 267, "свои регрессии = регрессиям BG производства (267 строк)")


def a1_ljung_box(a) -> None:
    check(a.LB_SPECS == ((7, 0), (14, 0), (14, 7)) and a.LB_LEVEL == 0.05, "лаги и model_df: (7, 0), (14, 0), (14, 7); уровень 0.05")
    r = np.random.default_rng(3)
    e = r.standard_normal(267)
    ar = np.zeros(267)
    for i in range(1, 267):
        ar[i] = 0.6 * ar[i - 1] + r.standard_normal()
    fake = {"P1": types.SimpleNamespace(resid=e), "P2": types.SimpleNamespace(resid=ar)}
    lb = a.ljung_box(fake)
    want = acorr_ljungbox(e, lags=[14], model_df=7)
    row = [x for x in lb["P1"]["rows"] if x["lag"] == 14 and x["model_df"] == 7][0]
    check(abs(row["stat"] - float(want["lb_stat"].iloc[0])) < 1e-12 and abs(row["p"] - float(want["lb_pvalue"].iloc[0])) < 1e-12, "статистика и p = statsmodels (лаг 14, model_df 7)")
    check(len(lb["P1"]["rows"]) == 3 and not lb["P1"]["flag"] and lb["P2"]["flag"] and lb["flag"], "флаг: белый шум — нет, AR(1) 0.6 — да; общий флаг")
    p7 = float(acorr_ljungbox(e, lags=[7], model_df=0)["lb_pvalue"].iloc[0])
    p14 = float(acorr_ljungbox(e, lags=[14], model_df=0)["lb_pvalue"].iloc[0])
    p14d = float(acorr_ljungbox(e, lags=[14], model_df=7)["lb_pvalue"].iloc[0])
    check(abs(p14d - p14) > 1e-6 and [x["p"] for x in lb["P1"]["rows"]] == [p7, p14, p14d], "model_df 7 меняет p на лаге 14; порядок строк")
    check(a.lb_flag([{"reject": False}, {"reject": True}, {"reject": False}]) and not a.lb_flag([{"reject": False}] * 3), "флаг — любой отказ")


def a2_c7(a) -> None:
    res = {"C7_P1": 0.17397559741895305, "se_C7_P1": 0.08633436568655765, "C7_P2": -0.18112516718623828, "se_C7_P2": 0.5582434755982789}
    c = a.c7_tests(res)
    t1 = res["C7_P1"] / res["se_C7_P1"]
    check(c["P1"]["t"] == t1 and abs(c["P1"]["p"] - 2 * stats.norm.sf(abs(t1))) < 1e-15, "t = C7 / SE, p двусторонний нормальный")
    check(c["chain"]["p"] == max(c["P1"]["p"], c["P2"]["p"]), "цепочка: большее p (IUT)")
    check(abs(c["P1"]["p"] - 0.0439) < 5e-4 and abs(c["P2"]["t"] + 0.3245) < 5e-4 and abs(c["P1"]["holm_p"] - 3 * c["P1"]["p"]) < 1e-15
          and not any(c[k]["holm"] for k in ("P1", "P2", "chain")), "числа владельца: P1 t ≈ 2.02, p ≈ .044, P2 t ≈ −0.32; Holm по трём — P1 ≈ .13, отказов нет")
    strong = a.c7_tests({"C7_P1": 0.5, "se_C7_P1": 0.1, "C7_P2": 0.4, "se_C7_P2": 0.1})
    check(strong["P1"]["holm"] and strong["P2"]["holm"] and strong["chain"]["holm"], "сильные эффекты: Holm отвергает все три")


def a3_holm4(a) -> None:
    adj = a.holm_adjusted({"chain": 0.6162, "D": 0.2444, "P1": 0.1704, "P2": 0.6162})
    check(abs(adj["P1"] - 0.6816) < 1e-12 and abs(adj["D"] - 0.7332) < 1e-12 and adj["P2"] == 1.0 and adj["chain"] == 1.0,
          "числа владельца: P1 .682, D .733, P2 1, цепочка 1")
    m = a.holm_adjusted({"a": 0.01, "b": 0.011, "c": 0.04, "d": 0.5})
    check(m["a"] == 0.04 and m["b"] == max(0.04, 3 * 0.011) and m["c"] == max(m["b"], 0.08) and m["d"] == 0.5, "монотонность: максимум с предыдущим")


def a4_descriptive(a) -> None:
    fr = tsc.series_frame()
    series = {c: fr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    fits = a.equation_fits(series, sc.calendar_exog(sc.frame_periods(fr)))
    d = a.descriptive(series, fits)
    check(d["series_sd"]["S_mass"] == float(np.std(series["S_mass"], ddof=1)) and d["residual_sd"]["P2"] == float(np.sqrt(fits["P2"].scale)),
          "SD ряда (ddof = 1) и остаточная SD = √(SSR / df)")


GROUPS = (("A0 воспроизведение", a0_reproduce), ("A1 Льюнг–Бокс", a1_ljung_box), ("A2 C7-тесты", a2_c7), ("A3 Holm-4", a3_holm4),
          ("A4 описательно", a4_descriptive))
MUTANTS = [("model_df 7 потерян", "LB_SPECS = ((7, 0), (14, 0), (14, 7))", "LB_SPECS = ((7, 0), (14, 0))", a1_ljung_box),
           ("флаг — все", "return any(r[\"reject\"] for r in rows)", "return all(r[\"reject\"] for r in rows)", a1_ljung_box),
           ("цепочка — меньшее p", "\"chain\": max(p1, p2)", "\"chain\": min(p1, p2)", a2_c7),
           ("p по t(239)", "2 * stats.norm.sf(abs(t))", "2 * stats.t.sf(abs(t), 239)", a2_c7),
           ("Holm без монотонности", "run = max(run, min(1.0, (m - i) * p))", "run = min(1.0, (m - i) * p)", a3_holm4),
           ("воспроизведение молчит", "if stored.get(k) != res.get(k):", "if False:", a0_reproduce),
           ("BG не сверяется", "if stored_bg != res[\"breusch_godfrey\"][p]:", "if False:", a0_reproduce),
           ("остаточная SD без df", "float(np.sqrt(fits[p].scale))", "float(np.std(fits[p].resid))", a4_descriptive)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8") if MODULE.exists() else ""
    if not src:
        check(False, "scripts/chain_addon.py есть")
        raise AssertionError("нет модуля")
    a = load(src)
    print("Дополнение к основному отчёту")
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


def test_chain_addon() -> None:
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
