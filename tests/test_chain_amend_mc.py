# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import test_sentiment_estimate as t  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def raises(fn, *a, **k) -> str | None:
    try:
        fn(*a, **k)
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def _inp(T: int = 120, per_day: int = 40, seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    n = 3 * T * per_day
    day = np.repeat(np.arange(T), 3 * per_day)
    layer = np.tile(np.repeat(np.arange(3), per_day), T)
    p = rng.uniform(0.05, 0.95, n)
    channel = rng.integers(0, 6, n) + 10 * layer
    language = rng.choice(["ru", "kz"], n)
    return {"day": day, "layer": layer, "p": p, "keyword_pass": np.ones(n, dtype=bool), "channel": channel,
            "language": language, "mu": np.array([0.2, -0.1, -0.3]), "sigma": np.array([0.5, 0.4, 0.6])}


def _series(T: int = 300, seed: int = 2) -> dict:
    w = t.lag_shape("L1")
    d = t.dgp_chain(seed, T, 0.35 * w, 0 * w, 0.25 * w, 0.2 * w)
    return {c: d[c].to_numpy() for c in ("S_gov", "S_blog", "S_mass")}


def _acf1(x: np.ndarray) -> float:
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def g1_base(a) -> None:
    w = t.lag_shape("L5")
    x, y = t.dgp_chain(5, 100, 0.35 * w, 0 * w, 0.25 * w, 0.2 * w), a.dgp_ar(5, 100, 0.35 * w, 0 * w, 0.25 * w, 0.2 * w, 0.0)
    check(all((x[c].to_numpy() == y[c].to_numpy()).all() for c in x.columns), "G1 AR при ρ = 0 = t.dgp_chain, побитно")
    inp = _inp()
    tr = t.dgp_chain(5, 120, 0.35 * w, 0 * w, 0.25 * w, 0.2 * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(120, 0.8, np.random.default_rng([5, 5]))
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], inp["p"], signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([5, 2]), 1.0)
    mine = a.doc_series(inp, signal, mood, np.random.default_rng([5, 2]))["main"]
    check(np.array_equal(ds["deconv"], mine), "G1 ряд деконволюции = t.doc_series_mood, побитно")
    s = _series()
    Z = np.random.default_rng(9).standard_normal((5000, 7))
    ref = t.chain_tests(s, Z)
    got = a.inference(s, Z, a.bank(293))
    hc3 = got["HC3"]
    check(all(hc3[k] == ref[k] for k in ("P1", "P2", "D", "P1_p", "P2_p", "D_p", "chain", "holm_chain")),
          "G1 HC3 = t.chain_tests: решения и p")
    check(got["C7_P1"] == ref["C7_P1"] and got["C7_P2"] == ref["C7_P2"], "G1 C7 = t.chain_tests")


def g2_ar(a) -> None:
    w = np.zeros(7)
    for rho in (0.5, 0.8):
        rs = [a.ar_errors(20000, 0.15, rho, np.random.default_rng(i)) for i in range(2)]
        check(abs(float(np.std(rs[0])) - 0.15) < 0.01, f"G2 ρ = {rho}: стационарная SD 0.15 ({np.std(rs[0]):.3f})")
        check(abs(_acf1(rs[1]) - rho) < 0.03, f"G2 ρ = {rho}: автокорреляция ({_acf1(rs[1]):.3f})")
    check(abs(_acf1(a.ar_errors(20000, 0.15, 0.0, np.random.default_rng(3)))) < 0.03, "G2 контроль: ρ = 0 без автокорреляции")
    d0, d8 = a.dgp_ar(7, 3000, w, w, w, w, 0.0), a.dgp_ar(7, 3000, w, w, w, w, 0.8)
    check(abs(_acf1(d8["S_mass"].to_numpy())) > 0.6 > abs(_acf1(d0["S_mass"].to_numpy())), "G2 ρ попадает в S_mass")


def g3_inference(a) -> None:
    check(a.ewc_nu(267) == 17 and a.nw_bandwidth(267) == 21, "G3 ν = 17 и полоса 21 при n = 267")
    rng = np.random.default_rng(1)
    v = rng.standard_normal((267, 2))
    om = a.nw_omega(v, 2)
    g0, g1, g2 = v.T @ v / 267, v[1:].T @ v[:-1] / 267, v[2:].T @ v[:-2] / 267
    want = g0 + (2 / 3) * (g1 + g1.T) + (1 / 3) * (g2 + g2.T)
    check(np.allclose(om, want), "G3 Newey–West: веса Бартлетта руками")
    phi = np.sqrt(2 / 267) * np.cos(np.pi * np.outer(np.arange(1, 4), np.arange(267) + 0.5) / 267)
    lam = phi @ v
    check(np.allclose(a.ewc_omega(v, 3), lam.T @ lam / 3), "G3 EWC: косинусный базис руками")
    b = a.bank(267, draws=1500)
    R = np.eye(7)
    cv = {k: a.bank_cv(b[k], R) for k in ("EWC", "NW")}
    normal = float(np.quantile(np.abs(np.random.default_rng(2).standard_normal((20000, 7))).max(axis=1), 0.95))
    check(cv["EWC"] > normal and cv["NW"] > normal, f"G3 критические значения шире нормальных ({cv}, {normal:.2f})")
    s = _series()
    got = a.inference(s, np.random.default_rng(9).standard_normal((5000, 7)), a.bank(293, draws=800))
    check(all(k in got[i] for i in ("EWC", "NW") for k in ("P1", "P2", "D", "chain")), "G3 решения всех трёх выводов")


def g4_docs(a) -> None:
    inp = _inp(T=70)
    prof = a.weekday_shift(inp)
    check(prof.shape == (3, 7) and abs(np.abs(prof).max() - a.WEEKDAY_AMP) < 1e-12 or np.abs(prof).max() == 0,
          "G4 профиль: 3 × 7, максимум не больше амплитуды")
    skew = _inp(T=70)
    keep = ~((skew["day"] % 7 >= 5) & (np.arange(len(skew["day"])) % 2 == 0))
    skew = {k: (v[keep] if k not in ("mu", "sigma") else v) for k, v in skew.items()}
    prof = a.weekday_shift(skew)
    check(abs(np.abs(prof[0]).max() - a.WEEKDAY_AMP) < 1e-12 and prof[0, 6] < 0 < prof[0, 1],
          f"G4 мало документов в выходные → отрицательный сдвиг ({prof[0, 6]:.3f})")
    signal, mood = np.zeros((3, 70)), np.zeros(70)
    r0 = a.doc_series(inp, signal, mood, np.random.default_rng(1))["main"]
    r4 = a.doc_series(inp, signal, mood, np.random.default_rng(1), sigma_mult=np.array([4.0, 1.0, 1.0]))["main"]
    check(np.var(r4[0]) > 2 * np.var(r0[0]) and np.array_equal(r4[1], r0[1]), "G4 шум S_gov: только S_gov, остальные побитно")
    wk = a.doc_series(inp, signal, mood, np.random.default_rng(1), weekday=np.full((3, 7), 0.3))["main"]
    check(abs(float(np.mean(wk[0] - r0[0])) - 0.3) < 0.05, f"G4 сдвиг дня недели входит в on-topic среднее ({np.mean(wk[0] - r0[0]):.3f})")
    check(np.array_equal(a.doc_series(inp, signal, mood, np.random.default_rng(1), weekday=np.zeros((3, 7)))["main"], r0),
          "G4 нулевой сдвиг: ряд побитно тот же")
    ch = a.channel_offsets(inp, np.random.default_rng(3), 0.5)
    check(len(set(np.round(ch, 9))) == len(set(inp["channel"])), "G4 смещение на канал")
    out = a.doc_series(inp, signal, mood, np.random.default_rng(1), offset=ch, channel_variants=True)
    check(np.var(out["main"][2]) > np.var(r0[2]) * 1.0001, "G4 смещения каналов добавляют вариацию основного ряда")
    # смещение постоянно: FE должен снять его до шума без смещений
    base = a.doc_series(inp, signal, mood, np.random.default_rng(1), channel_variants=True)
    dfe, dmain = out["fe"] - base["fe"], out["main"] - base["main"]
    check(np.max(np.abs(dfe - dfe.mean(axis=1, keepdims=True))) < 1e-9, "G4 FE снимает смещения: разность постоянна по дням")
    check(np.max(np.abs(dmain - dmain.mean(axis=1, keepdims=True))) > 0.08, "G4 отрицательный контроль: без FE смещения остаются")
    check(np.isfinite(out["equal"]).all(), "G4 равные веса: ряд определён")


def g5_model(a) -> None:
    rng = np.random.default_rng(1)
    e = np.array([0.5, -0.7, 0.0, 1.5])
    y = a.draw_labels(np.repeat(e, 40000), np.full(160000, 0.6), rng).reshape(4, -1)
    check(all(abs(float(y[i].mean()) - np.clip(e[i], -1, 1)) < 0.015 for i in range(4)), "G5 среднее метки = E[y]")
    check(abs(float((y[2] == 0).mean()) - 0.6) < 0.01, "G5 доля нейтральных при e = 0")
    check(float((y[1] == 0).mean()) <= 0.31, "G5 нейтральные ограничены, когда e близко к краю")
    layer = np.array([0] * 25 + [1] * 25 + [0] * 25 + [2] * 3)
    lang = np.array(["ru"] * 25 + ["ru"] * 25 + ["kz"] * 25 + ["kz"] * 3)
    y0 = np.array([0] * 25 + [0] * 25 + [1] * 25 + [-1] * 3)
    s = np.arange(78) / 100
    pools = a.build_pools(layer, lang, y0, s, min_count=20)
    check(pools.resolve(0, "ru", 0)[0] == "cell", "G5 порог выполнен: своя ячейка")
    check(pools.resolve(0, "mixed", 1)[0] == "layer", "G5 мало в ячейке: по языку внутри слоя")
    check(pools.resolve(2, "kz", -1)[0] == "all", "G5 мало в слое: по слоям")
    check(len(pools.resolve(0, "ru", 0)[1]) == 25, "G5 размер ячейки")
    check(any(r["level"] == "all" for r in pools.report()), "G5 объединённые ячейки записаны")
    check(raises(a.build_pools, layer, lang, np.full(78, 7), s) is not None, "G5 метка вне −1, 0, +1 → отказ")
    d = Path(tempfile.mkdtemp(prefix="amend_pools_"))
    lang_obj = np.array(lang.tolist(), dtype=object)
    a.save_pools(d / "p.npz", {sc: (layer, lang_obj, y0, s) for sc in a.MODEL_SCENARIOS}, np.full(3, 0.5))
    got, neu = a.load_pools(d / "p.npz")
    check(len(got["model_cv"].resolve(0, "ru", 0)[1]) == 25 and neu.tolist() == [0.5, 0.5, 0.5],
          "G5 пулы сохраняются без pickle и читаются, язык из object-массива")
    inp = _inp(T=30)
    inp["pools"] = a.build_pools(inp["layer"][:300], inp["language"][:300], rng.choice([-1, 0, 1], 300), rng.uniform(-1, 1, 300))
    inp["neutral"] = np.array([0.5, 0.5, 0.5])
    out = a.doc_series(inp, np.zeros((3, 30)), np.zeros(30), np.random.default_rng(2), model_rng=np.random.default_rng(3))["main"]
    check(np.isfinite(out).all(), "G5 ряд с ошибкой модели определён")


def g6_exog(a) -> None:
    D = a.weekday_dummies(70)
    check(D.shape == (70, 6) and D[0, 0] == 1 and D[6].sum() == 0, "G6 шесть дамми, воскресенье — база")
    st = a.step_dummy(396)
    check(st.shape == (396, 1) and st[273, 0] == 0 and st[274, 0] == 1, "G6 ступень с дня 2026-09-01")
    check(a.step_dummy(274) is None and a.step_dummy(122) is None, "G6 без ступени в одном окне")
    s = _series(T=300)
    Z = np.random.default_rng(9).standard_normal((5000, 7))
    b = a.bank(293, draws=500)
    plain, ex = a.inference(s, Z, b), a.inference(s, Z, b, exog=a.weekday_dummies(300))
    check(plain["C7_P2"] != ex["C7_P2"] and ex["n_regressors"] == plain["n_regressors"] + 6, "G6 дамми в регрессии")


def g7_tests(a) -> None:
    check(a.tost_pass(0.05, 0.05, 0.2, 1.645) and not a.tost_pass(0.05, 0.12, 0.2, 1.645), "G7 TOST руками")
    h = a.holm3(0.01, 0.04, 0.04)
    check(h == (True, False, False), f"G7 Холм по трём ({h})")
    check(a.holm3(0.01, 0.02, 0.03) == (True, True, True), "G7 Холм: все")
    reps = [{"HC3": {"P2": True}, "C7_P2": 0.4}, {"HC3": {"P2": True}, "C7_P2": -0.2}, {"HC3": {"P2": False}, "C7_P2": 0.0}]
    r = a.type_sm(reps, "HC3", "P2", "C7_P2", 0.2)
    check(r["type_s"] == 0.5 and r["type_m"] == 1.5 and r["rejections"] == 2, f"G7 Type S/M руками ({r})")
    check(a.type_sm(reps, "HC3", "P2", "C7_P2", 0.0)["type_s"] is None, "G7 истина 0: Type S не определён")
    check(a.first_T({335: 0.2, 396: 0.55, 456: 0.82, 547: 0.9}, 0.5) == 396, "G7 первое T")
    check(a.first_T({335: 0.2}, 0.5) is None, "G7 T не достигнут")
    check(abs(a.mde({0.1: 0.3, 0.2: 0.7, 0.3: 0.9}, 0.8) - 0.25) < 1e-12, "G7 MDE: интерполяция")
    check(a.mde({0.1: 0.3}, 0.8) is None, "G7 MDE не достигнут")


def _cells(a, hc3=0.05, ewc=0.05, nw=0.05, power=(0.5, 0.4), weekday=None, channel=None) -> dict:
    out = {}
    for sc in a.SCENARIOS:
        for cfg in a.CONFIG_NAMES:
            for s in ("L1",):
                null = cfg not in ("P", "Pf")
                rate = {"HC3": hc3, "EWC": ewc, "NW": nw}
                row = {}
                for inf in ("HC3", "EWC", "NW"):
                    v = rate[inf] if null else {"HC3": 0.6, "EWC": power[0], "NW": power[1]}[inf]
                    row[f"main/{inf}"] = {"P1": v, "P2": v, "D": v, "chain": v if not null else v}
                if sc == "weekday":
                    w = weekday or {}
                    row["main/HC3"] = {k: w.get("without", 0.05) if null else 0.6 for k in ("P1", "P2", "D", "chain")}
                    row["dow/HC3"] = {k: w.get("with", 0.05) if null else 0.6 for k in ("P1", "P2", "D", "chain")}
                if sc == "channel":
                    c = channel or {}
                    row["main/HC3"] = {k: c.get("main", 0.05) if null else 0.6 for k in ("P1", "P2", "D", "chain")}
                    row["equal/HC3"] = {k: c.get("equal", 0.05) if null else 0.5 for k in ("P1", "P2", "D", "chain")}
                    row["fe/HC3"] = {k: c.get("fe", 0.05) if null else 0.55 for k in ("P1", "P2", "D", "chain")}
                out[f"{cfg}_{s}_{sc}"] = {"config": cfg, "shape": s, "scenario": sc, "T": 274, "rates": row}
    return out


def g8_rules(a) -> None:
    d = a.decide(_cells(a))
    check(d["inference"]["chosen"] == "HC3" and d["inference"]["rule"] == "HC3 holds", "G8 a: HC3 держит → остаётся")
    d = a.decide(_cells(a, hc3=0.09))
    check(d["inference"]["chosen"] == "EWC", f"G8 a: HC3 не держит, оба держат → выше мощность ({d['inference']['chosen']})")
    d = a.decide(_cells(a, hc3=0.09, ewc=0.08))
    check(d["inference"]["chosen"] == "NW", "G8 a: держит только NW")
    d = a.decide(_cells(a, hc3=0.12, ewc=0.09, nw=0.08))
    check(d["inference"]["chosen"] == "NW" and d["inference"]["rule"] == "fallback" and d["inference"]["limitation"] == 0.08,
          "G8 d: никто не держит → наименьший максимум и ограничение")
    d = a.decide(_cells(a))
    check(d["weekday"]["dummies_enter_primary"] is False and d["channel"]["chosen"] == "main", "G8 b, c: держат → варианты")
    d = a.decide(_cells(a, weekday={"without": 0.09}))
    check(d["weekday"]["dummies_enter_primary"] is True, "G8 b: не держит без дамми → дамми в основном")
    d = a.decide(_cells(a, channel={"main": 0.09}))
    check(d["channel"]["chosen"] == "fe", "G8 c: основной не держит, оба держат → выше мощность")
    d = a.decide(_cells(a, channel={"main": 0.09, "fe": 0.08}))
    check(d["channel"]["chosen"] == "equal", "G8 c: держит только равные веса")
    d = a.decide(_cells(a, channel={"main": 0.12, "fe": 0.09, "equal": 0.10}))
    check(d["channel"]["chosen"] == "fe" and d["channel"]["limitation"] == 0.09, "G8 d для каналов")
    check(raises(a.decide, {}) is not None, "G8 нет ячеек → отказ")
    d = a.decide(_cells(a))
    check(all(k in d["measurement"] for k in ("model_cv", "model_check", "gov_m4", "gov_m16")), "G8 ошибка модели и шум S_gov: максимумы")
    with_floor = _cells(a)
    with_floor["N0_L1_base"]["rates"]["floor/HC3"] = {"P1": 0.07, "P2": 0.05, "chain": 0.0, "D": 0.5}
    check(a.decide(with_floor)["floor_variant"]["max_size"] == 0.07, "G8 размер варианта с порогом a − b записан")


def g9_cells(a) -> None:
    cs = a.cells()
    keys = [c["key"] for c in cs]
    check(len(cs) == 492 and len(set(keys)) == 492, f"G9 ячеек 492 ({len(cs)})")
    parts = [a.part_of(cs, k, 4) for k in range(4)]
    got = sorted(c["key"] for p in parts for c in p)
    check(got == sorted(keys) and all(abs(len(p) - 123) <= 1 for p in parts), "G9 части покрывают всё без повторов")
    check(raises(a.part_of, cs, 4, 4) is not None, "G9 часть вне диапазона → отказ")
    ref = {"N0_L1_calibrated": {"series": {"deconv": {"P1": 0.05, "P2": 0.05, "D": 0.5, "chain": 0.01}}}}
    got = {"N0_L1_base": {"rates": {"main/HC3": {"P1": 0.05, "P2": 0.05, "D": 0.5, "chain": 0.01}}}}
    check(a.guard_mismatches(got, ref) == [], "G9 страж: совпадение")
    got["N0_L1_base"]["rates"]["main/HC3"]["P2"] = 0.051
    check(len(a.guard_mismatches(got, ref)) == 1, "G9 страж: расхождение поймано")
    inp = _inp(T=20, per_day=20)
    inp["info"] = {}
    z = a.subset_days(inp, 10)
    check(z["day"].max() == 9 and len(z["p"]) == len(z["day"]), "G9 окно T = 122: первые дни")
    d = Path(tempfile.mkdtemp(prefix="amend_"))
    cell = next(c for c in cs if c["key"] == "N2_L1_base")
    a.write_part(d, cell, {"ok": 1}, {"git_commit": "x", "code_clean": True}, 1000)
    check(a.read_part(d, cell, {"git_commit": "x", "code_clean": True}, 1000) == {"ok": 1}, "G9 часть читается")
    check(a.read_part(d, cell, {"git_commit": "y", "code_clean": True}, 1000) is None, "G9 другой коммит → заново")
    check(a.read_part(d, cell, {"git_commit": "x", "code_clean": True}, 5) is None, "G9 другое R → заново")


def g10_floor(a) -> None:
    check(a.GAP_FLOOR == 0.15, "G10 порог 0.15")
    inp = _inp(T=30, per_day=20)
    gap = a.gap_matrix(inp)
    i = (inp["layer"] == 1) & (inp["day"] == 4)
    p = inp["p"][i]
    want = (p * p).sum() / p.sum() - (p * (1 - p)).sum() / (1 - p).sum()
    check(abs(gap[1, 4] - want) < 1e-12, "G10 a − b руками")
    arr = np.arange(30.0).reshape(3, 10)
    mask = np.zeros((3, 10), dtype=bool)
    mask[0, 3] = mask[0, 4] = mask[2, 9] = True
    got = a.apply_floor(arr, mask)
    check(got[0, 3] == arr[0, 2] and got[0, 4] == arr[0, 2] and got[2, 9] == arr[2, 8], "G10 перенос последнего значения, и подряд")
    check(np.array_equal(got[1], arr[1]) and got.shape == arr.shape, "G10 другие дни и слои те же, строк столько же")
    check(arr[0, 3] == 3.0, "G10 отрицательный контроль: копия, а не правка на месте")
    inp = _inp(T=274, per_day=4)
    inp["floor_mask"] = a.gap_matrix(inp) < a.GAP_FLOOR
    wk = a.weekday_shift(inp)
    bk = a.bank(267, draws=300)
    cs = {c["key"]: c for c in a.cells()}
    r = a.replicate(inp, cs["N0_L1_base"], 9000, wk, bk)
    check(set(r) == {"main", "floor"} and r["main"]["n_rows"] == r["floor"]["n_rows"] == 267, "G10 вариант в базовой ячейке, те же 267 строк")
    check(set(a.replicate(inp, cs["N0_L1_ar05"], 9000, wk, bk)) == {"main"}, "G10 вне базы варианта нет")


def g11_reference(a) -> None:
    b = a.bank(267, draws=4000)
    check(abs(b["c1"]["EWC"]["95"] - float(t.stats.t.ppf(0.975, 17))) < 0.08,
          f"G11 EWC: один коэффициент ≈ t с ν = 17 ({b['c1']['EWC']['95']:.3f})")
    check(b["c1"]["NW"]["95"] > float(t.stats.norm.ppf(0.975)), f"G11 fixed-b шире нормального ({b['c1']['NW']['95']:.3f})")
    R = np.eye(7)
    cv = {k: a.bank_cv(b[k], R) for k in ("EWC", "NW")}
    rng = np.random.default_rng(77)
    hits = {"EWC": 0, "NW": 0}
    normal_hits = 0
    normal_cv = float(np.quantile(np.abs(rng.standard_normal((20000, 7))).max(axis=1), 0.95))
    R_N = 1500
    for _ in range(R_N):
        e = rng.standard_normal((267, 7))
        m = np.sqrt(267) * e.mean(axis=0)
        d = e - e.mean(axis=0)
        te = np.abs(m / np.sqrt(np.diag(a.ewc_omega(d, b["nu"], b["phi"])))).max()
        tn = np.abs(m / np.sqrt(np.diag(a.nw_omega(d, b["L"])))).max()
        hits["EWC"] += te > cv["EWC"]
        hits["NW"] += tn > cv["NW"]
        normal_hits += tn > normal_cv
    rates = {k: v / R_N for k, v in hits.items()}
    check(all(abs(v - 0.05) < 0.02 for v in rates.values()), f"G11 размер на iid, своё критическое значение ({rates})")
    check(normal_hits / R_N > 0.08, f"G11 отрицательный контроль: нормальное значение завышает ({normal_hits / R_N:.3f})")
    C = np.linalg.cholesky(0.5 * np.eye(7) + 0.5)
    check(abs(a.bank_cv(b["NW"], C @ C.T) - cv["NW"]) > 1e-3, "G11 значение зависит от корреляции лагов")
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(100), rng.standard_normal((100, 3))])
    u = rng.standard_normal(100)
    XtXi = np.linalg.inv(X.T @ X)
    v = X * u[:, None]
    want = XtXi @ (100 * a.nw_omega(v, 5)) @ XtXi * (100 / 96)
    check(np.allclose(a.alt_cov(X, u, XtXi, "NW", {"L": 5, "nu": 4, "phi": a._phi(100, 4)}), want), "G11 поправка n/(n − k): Newey–West")
    want = XtXi @ (100 * a.ewc_omega(v, 4)) @ XtXi * (100 / 96)
    check(np.allclose(a.alt_cov(X, u, XtXi, "EWC", {"L": 5, "nu": 4, "phi": a._phi(100, 4)}), want), "G11 поправка n/(n − k): EWC")
    check(a.BANK_DRAWS == 5000, "G11 банк 5000, как Z у HC3")


def g12_sesoi(a) -> None:
    check(a.SESOI == {"P1": 0.20, "P2": 0.20}, "G12 SESOI 0.20 на обоих путях")
    got = a.inference(_series(), np.random.default_rng(9).standard_normal((5000, 7)), a.bank(293, draws=300))["HC3"]
    check("tost_P1" in got and "tost_P2" in got and not any("0.35" in k for k in got), "G12 TOST только при 0.20, 0.35 нет")
    tt = a.tost_table({"N0_L1_base": {"config": "N0", "shape": "L1", "scenario": "base", "T": 274, "rates": {"main/HC3": {"tost_P1": 0.3, "tost_P2": 0.1}}}})
    check(set(tt) == {f"{p}_{s}" for p in ("P1", "P2") for s in a.SHAPES} and tt["P1_L1"]["rates"] == {"274": 0.3}, "G12 таблица по T без 0.35")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("Сетка поправки перед рядами")
    print("=" * 78)
    try:
        import _chain_amend_mc as a
    except ImportError as exc:
        check(False, f"_chain_amend_mc импортируется ({exc})")
    else:
        for fn in (g1_base, g2_ar, g3_inference, g4_docs, g5_model, g6_exog, g7_tests, g8_rules, g9_cells, g10_floor, g11_reference, g12_sesoi):
            fn(a)
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_chain_amend_mc(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
