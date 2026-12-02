# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import ast
import subprocess
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _chain_amend_mc as am  # noqa: E402
import sentiment_chain as sc  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_chain_dummies_mc.py"
FAILURES: list[str] = []
SINK: list | None = None


def check(condition: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(condition))
        return
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("chain_dummies_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def _inp(T: int = 60, per_day: int = 30, seed: int = 101, neutral=(0.3, 0.3, 0.3)) -> dict:
    rng = np.random.default_rng(seed)
    n = 3 * T * per_day
    layer = np.tile(np.repeat(np.arange(3), per_day), T)
    lay, lang, y, s = [], [], [], []
    for a in range(3):
        for b in ("ru", "kz"):
            for c, m in ((-1, -0.5), (0, 0.0), (1, 0.5)):
                lay += [a] * 40
                lang += [b] * 40
                y += [c] * 40
                s += list(m + 0.05 * rng.standard_normal(40))
    pools = am.build_pools(lay, lang, y, s)
    return {"day": np.repeat(np.arange(T), 3 * per_day), "layer": layer, "p": rng.uniform(0.05, 0.95, n), "keyword_pass": np.ones(n, dtype=bool),
            "channel": rng.integers(0, 6, n) + 10 * layer, "language": np.asarray(rng.choice(["ru", "kz"], n), dtype="U16"),
            "mu": np.zeros(3), "sigma": np.array([0.5, 0.4, 0.6]), "neutral": np.array(neutral), "pools_by": {"model_cv": pools, "model_check": pools}}


def _sig(T: int, seed: int = 5) -> tuple:
    rng = np.random.default_rng(seed)
    return 0.2 * rng.standard_normal((3, T)), 0.1 * rng.standard_normal(T)


def _cell(a, sc_name: str, T: int, cfg: str = "P", shape: str = "L1", mapping: str = "A") -> dict:
    return a._cell("x", "scenario", sc_name, cfg, shape, T, mapping)


def d1_exog(a) -> None:
    for T_ in (274, 396):
        days = pd.period_range("2025-12-01", periods=T_, freq="D").astype(str).tolist()
        check(np.array_equal(a.primary_exog(T_), sc.calendar_exog(days)), f"T = {T_}: дамми и ступень сетки = sentiment_chain.calendar_exog")
    check(a.primary_exog(122).shape == (122, 6) and a.primary_exog(396).shape == (396, 7), "T ≤ 274 без ступени, T > 274 со ступенью")


def d2_same(a) -> None:
    inp = _inp()
    sig, mood = _sig(60)
    x = a.doc_series(inp, sig, mood, np.random.default_rng(3))["main"]
    y = am.doc_series(inp, sig, mood, np.random.default_rng(3))["main"]
    check(np.array_equal(x, y), "без режима = am.doc_series побитно")
    x = a.doc_series(inp, sig, mood, np.random.default_rng(3), mode=("model_cv", "draw"), model_rng=np.random.default_rng(8))["main"]
    y = am.doc_series({**inp, "pools": inp["pools_by"]["model_cv"]}, sig, mood, np.random.default_rng(3), model_rng=np.random.default_rng(8))["main"]
    check(np.array_equal(x, y), "draw = am.doc_series с ошибкой модели побитно")


def _pair(a, how: str, rank_seed: int = 9):
    inp = _inp()
    sig, mood = _sig(60)
    col: dict = {}
    a.doc_series(inp, sig, mood, np.random.default_rng(3), mode=("model_cv", how), model_rng=np.random.default_rng(8),
                 rank_rng=np.random.default_rng(rank_seed), collect=col)
    return inp, col


def d3_labels(a) -> None:
    inp, lab = _pair(a, "labels")
    _, dr = _pair(a, "draw")
    on = lab["on"]
    check(np.array_equal(lab["S"][on], lab["y"].astype(float)), "labels: on-topic S = метка")
    check(np.array_equal(lab["y"], dr["y"]) and np.array_equal(lab["S"][~on], dr["S"][~on]), "те же метки, off-topic не меняется (mood + σ·z)")
    check(set(np.unique(lab["S"][on])) <= {-1.0, 0.0, 1.0}, "только −1, 0, +1")


def d4_rank(a) -> None:
    inp, up = _pair(a, "rank")
    _, dr = _pair(a, "draw")
    on = up["on"]
    check(np.array_equal(up["y"], dr["y"]), "те же метки, что нижняя граница")
    idx = np.flatnonzero(on)
    same, mono, moved = True, True, False
    for lay in range(3):
        for lang in ("ru", "kz"):
            for lab in (-1, 0, 1):
                m = (inp["layer"][idx] == lay) & (inp["language"][idx] == lang) & (up["y"] == lab)
                u, d, e = up["S"][idx][m], dr["S"][idx][m], up["on_mean"][idx][m]
                same &= np.array_equal(np.sort(u), np.sort(d))
                moved |= not np.array_equal(u, d)
                ord_ = np.argsort(e, kind="stable")
                gaps = np.diff(e[ord_]) > 0
                mono &= bool(np.all(np.diff(u[ord_])[gaps] >= -1e-12))
    check(same and moved, "внутри ячейки тот же набор значений, назначение другое")
    check(mono, "S не убывает по e внутри ячейки")
    _, up2 = _pair(a, "rank", rank_seed=10)
    check(not np.array_equal(up["S"], up2["S"]) and np.array_equal(np.sort(up["S"][on]), np.sort(up2["S"][on])), "ничьи внутри дня — случайно, набор тот же")
    check(np.array_equal(up["S"][~on], dr["S"][~on]), "off-topic не меняется")


def d5_calib(a) -> None:
    inp = _inp(neutral=(0.3, 0.3, 0.3))
    b = a.calib_one(inp, "base", "A", reps=30)
    check(all(abs(x - 1) < 0.1 for x in b["lambda"]), f"base: λ ≈ 1 ({np.round(b['lambda'], 3)})")
    lab = a.calib_one(inp, "labels", "A", reps=30)
    check(all(abs(x - 1) < 0.1 for x in lab["lambda"]), f"labels: λ ≈ 1 ({np.round(lab['lambda'], 3)})")
    lo = a.calib_one(inp, "model_cv", "A", reps=30)
    check(all(abs(x - 0.5) < 0.05 for x in lo["lambda"]), f"пул ±0.5: λ ≈ 0.5 ({np.round(lo['lambda'], 3)})")
    check(all(abs(lo["E_S_given_label"]["1"][i] - 0.5) < 0.02 and abs(lo["E_S_given_label"]["-1"][i] + 0.5) < 0.02 for i in range(3)), "E[S | метка] = ±0.5")
    check(all(0 <= x <= 1 for x in lo["r2_series_on_e"]), "R² в [0, 1]")
    up = a.calib_one(inp, "model_cv_up", "A", reps=30)
    check(all(u > v for u, v in zip(up["lambda"], lo["lambda"])), f"верхняя граница: λ выше ({np.round(up['lambda'], 3)})")
    thin = _inp(neutral=(0.3, 0.3, 0.3))
    thin["p"][(thin["layer"] == 0) & (thin["day"] == 3)] = 1e-9
    th = a.calib_one(thin, "base", "A", reps=10)
    check(all(abs(x - 1) < 0.15 for x in th["lambda"]), f"день без on-topic документов не портит λ ({np.round(th['lambda'], 3)})")
    hit = a.dgp_clip_share(5.0, 5.0, 0.25, "L1", reps=3, seed0=8000)
    calm = a.dgp_clip_share(0.0, 0.0, 0.0, "L1", reps=3, seed0=8000)
    check(hit[1] > 0.1 and calm[2] < hit[2], f"упоры в ±1 считаются (контроль: большой эффект {np.round(hit, 3)})")


def d6_mapping(a) -> None:
    check(np.allclose(a.MAP_W_MU, [0.180, -0.040, -0.272], atol=5e-4) and np.allclose(a.MAP_W_NEUTRAL, [0.791, 0.805, 0.271], atol=5e-4), "значения W = записанным")
    inp = _inp()
    ca, cw = {}, {}
    i_a, _ = a.scenario_series(inp, _cell(a, "labels", 60), 9000, None, collect=ca)
    i_w, _ = a.scenario_series(inp, _cell(a, "labels", 60, mapping="W"), 9000, None, collect=cw)
    check(np.array_equal(i_w["mu"], a.MAP_W_MU) and np.array_equal(i_w["neutral"], a.MAP_W_NEUTRAL) and np.array_equal(i_a["mu"], inp["mu"]), "W идёт в μ и долю нейтральных, основное не меняется")
    m0 = inp["layer"][ca["on"]] == 0
    s_w = float((cw["y"][inp["layer"][cw["on"]] == 0] == 0).mean())
    s_a = float((ca["y"][m0] == 0).mean())
    check(s_a < 0.4 and 0.55 < s_w <= 0.8, f"доля нейтральных в метках следует отображению; ограничение 1 − |e| её снижает ({s_w:.3f}, {s_a:.3f})")


CAL = {"scenarios": {k: {"lambda": [0.5, 0.25, 0.4]} for k in ("model_cv", "model_cv_up", "model_check", "model_check_up", "model_cv_W")}}


def d7_cells(a) -> None:
    all_c = a.cells(CAL)
    keys = [c["key"] for c in all_c]
    n = {g: sum(c["group"] == g for c in all_c) for g in ("scenario", "sweep", "T", "bracket", "mapping", "star")}
    check(n == {"scenario": 360, "sweep": 48, "T": 48, "bracket": 120 + 80 + 128, "mapping": 168, "star": 84}, f"состав {n}")
    check(len(keys) == len(set(keys)), f"ключи различны: {len(keys)}")
    check(len(a.cells()) == len(keys) - 84, "без калибровки нет ячеек star")
    check(not any(c["scenario"] == "weekday" or c["T"] in (335, 456) for c in all_c), "нет weekday, 335 и 456")
    nulls_up = [k for k in keys if k.endswith("_model_cv_up") and k.startswith(("N0_", "N1_", "N2_", "N1f_", "N2f_", "N1f6_", "N2f6_", "M_"))]
    check(len(nulls_up) == 32, f"нулевые ячейки верхней границы при T = 274: {len(nulls_up)}")
    w = [c for c in all_c if c["mapping"] == "W"]
    check({c["scenario"] for c in w} == {"labels", "model_cv", "model_cv_up"} and {c["T"] for c in w} == {274, 396}, "W: labels и обе границы OOF, T = 274 и 396")
    parts = [c["key"] for k in range(4) for c in am.part_of(all_c, k, 4)]
    check(sorted(parts) == sorted(keys), "части покрывают всё")
    second = [c for c in all_c if a.stage_of(c) == 2]
    check(len(second) == 208 and {c["group"] for c in second} == {"sweep", "T", "bracket"} and all(c["group"] == "sweep" or c["T"] in (122, 547) for c in second),
          f"второй прогон: развёртка и T = 122, 547 ({len(second)})")
    check(len(a.cells_of_stage(all_c, 1)) == 824 and len(a.cells_of_stage(all_c, 2)) == 208, "первый прогон: 824 ячейки")
    st = a.star_effects([0.5, 0.25, 0.4])
    check(abs(st["A1"] - 0.7) < 1e-12 and abs(st["B2"] - 0.125) < 1e-12 and abs(st["G"] - 0.3125) < 1e-12, "A1* = A1·λg/λb, B2* = B2·λb/λm, G* = G·λg/λm")
    by = {c["key"]: c for c in all_c}
    r = by["Rstar_L1_model_cv"]
    f1, f2 = by["FP1star_T396_U_model_check_up"], by["FP2star_T274_G_model_cv"]
    check(abs(r["A1"] - 0.7) < 1e-12 and f1["T"] == 396 and abs(f1["A1"] - 0.4) < 1e-12 and f1["B2"] == 0 and f2["A1"] == 0 and abs(f2["B2"] - 0.125) < 1e-12, "ячейки Rstar и FP")


def d8_replicate(a) -> None:
    inp = _inp(T=120)
    bk = am.bank(113, draws=200)
    c = _cell(a, "base", 120)
    r = a.replicate(inp, c, 9000, None, bk)
    check(r["main"]["n_regressors"] == 28, "с дамми 28 регрессоров")
    old = am.replicate(inp, {**c}, 9000, None, bk)
    new = a.replicate(inp, c, 9000, None, bk, dummies=False)
    check(new["main"]["C7_P1"] == old["main"]["C7_P1"] and new["main"]["HC3"]["P2_p"] == old["main"]["HC3"]["P2_p"], "dummies=False = am.replicate побитно")
    check(r["main"]["C7_P1"] != old["main"]["C7_P1"], "дамми меняют оценку")
    m = _cell(a, "model_cv", 120)
    old = am.replicate({**inp}, m, 9000, None, bk)
    new = a.replicate(inp, m, 9000, None, bk, dummies=False)
    check(new["main"]["C7_P2"] == old["main"]["C7_P2"], "ошибка модели, dummies=False = am.replicate побитно")


def d9_type(a) -> None:
    def rep(c1, c2, rej):
        return {"C7_P1": c1, "C7_P2": c2, "HC3": {"chain": rej}}
    reps = [rep(0.4, 0.2, True), rep(-0.2, 0.2, True), rep(0.1, 0.1, False)]
    ty = a.type_chain(reps, "HC3", 0.35, 0.20)
    check(ty["rejections"] == 2 and ty["type_s"] == 0.5 and abs(ty["type_m"] - np.median([0.08 / 0.07, 0.04 / 0.07])) < 1e-12, "Type S, M цепочки руками")
    check(a.type_chain(reps, "HC3", 0.0, 0.20)["type_s"] is None, "при нулевой истине не определены")


def _null_cells(a, hc3=0.05, ewc=0.05, nw=0.05) -> dict:
    out = {}
    for sc_name in ("base", "ar02", "ar05", "ar08"):
        for cfg in list(am.NULL_RATES) + ["P"]:
            for s in am.SHAPES:
                row = {inf: {r: v for r in ("P1", "P2", "D", "chain")} for inf, v in (("main/HC3", hc3), ("main/EWC", ewc), ("main/NW", nw))}
                if cfg == "P":
                    row["main/EWC"]["chain"], row["main/NW"]["chain"] = 0.3, 0.4
                out[f"{cfg}_{s}_{sc_name}"] = {"group": "scenario", "scenario": sc_name, "config": cfg, "shape": s, "T": 274, "rates": row}
    return out


def d10_rule1(a) -> None:
    r = a.rule1(_null_cells(a))
    check(r["chosen"] == "HC3" and r["limitation"] is None, "HC3 держит → остаётся")
    cs = _null_cells(a)
    cs["N2_L1_ar08"]["rates"]["main/HC3"]["P2"] = 0.09
    r = a.rule1(cs)
    check(r["chosen"] == "NW" and r["HC3_max"] == 0.09, "HC3 не держит в ячейке AR → по размеру, затем по мощности")
    r = a.rule1({k: v for k, v in _null_cells(a, hc3=0.09, ewc=0.08, nw=0.10).items()})
    check(r["chosen"] == "EWC" and r["limitation"] == 0.08, "никто не держит → наименьший максимум и ограничение")
    try:
        a.rule1({})
        check(False, "нет ячеек → отказ")
    except ValueError:
        check(True, "нет ячеек → отказ")


def _gate_cells(a) -> dict:
    out = {}

    def add(key, chain, p1=0.9, p2=0.9, hc=None):
        out[key] = {"rates": {"main/HC3": {"P1": p1, "P2": p2, "chain": chain, "holm_chain": chain if hc is None else hc}}}
    for s, low in (("L1", 0.85), ("L5", 0.5), ("U", 0.85), ("G", 0.85)):
        add(f"P_{s}_model_cv", low)
        add(f"P_{s}_model_cv_up", 0.99)
        add(f"P_{s}_model_cv_W", low)
        add(f"P_{s}_model_cv_up_W", 0.99)
        add(f"P_{s}_model_check", 0.9)
        add(f"P_{s}_model_check_up", 0.99)
    add("P_U_model_cv_W", 0.6)
    add("P_G_model_check", 0.7)
    add("P_L1_model_check", 0.95, hc=0.82)
    add("T122_P_L1_model_cv", 0.9)
    return out


def d11_gate(a) -> None:
    g = a.gate_table(_gate_cells(a))
    check(g["chain|L1|T274"]["gate"] == 0.82 and g["chain|L1|T274"]["reading"] == "likely detected", "L1: не ниже 0.80 → likely detected; цепочка после Holm")
    check(g["chain|L5|T274"]["reading"] == "not informative", "L5: нижняя 0.5 при верхней 0.99 → not informative: верхняя не решает")
    check(g["chain|U|T274"]["gate"] == 0.6 and g["chain|U|T274"]["model_cv"]["gate"] == 0.6, "U: хуже второе отображение → решает оно")
    check(g["chain|G|T274"]["gate"] == 0.7 and g["chain|G|T274"]["model_check"]["lower"] == {"A": 0.7}, "G: check только основное; источник хуже → решает он")
    check(all(f"chain|{s}|T274" in g for s in am.SHAPES), "все четыре формы всегда в таблице")
    check(g["chain|L1|T122"]["gate"] == 0.9 and "W" not in g["chain|L1|T122"]["model_cv"]["lower"], "T = 122: только основное отображение")


def d12_tables(a) -> None:
    cs = {"N2_L1_model_cv_up": {"group": "bracket", "scenario": "model_cv_up", "config": "N2", "shape": "L1", "T": 274, "rates": {"main/HC3": {"P2": 0.09, "chain": 0.01}}},
          "N2_L1_x": {"group": "star", "scenario": "model_cv_up", "config": "N2", "shape": "L1", "T": 274, "rates": {"main/HC3": {"P2": 0.5, "chain": 0.5}}},
          "s": {"group": "sweep", "scenario": "base", "config": "sweep", "shape": "L1", "T": 274, "rates": {"main/HC3": {"P2": 0.5}}}}
    nt = a.null_table(cs)
    check(list(nt) == ["model_cv_up|A|T274"] and nt["model_cv_up|A|T274"]["main/HC3"]["max"] == 0.09 and nt["model_cv_up|A|T274"]["main/HC3"]["above"] == 1
          and nt["model_cv_up|A|T274"]["main/HC3"]["rates"] == 2, "таблица нулевых долей: верхняя граница есть, развёртка и star не входят")
    r = {"P1": 0.5, "P2": 0.5, "chain": 0.3}
    u = {"P_L1_model_cv": {"config": "P", "scenario": "model_cv", "group": "scenario", "rates": {"main/HC3": r}},
         "P_L1_model_cv_up": {"config": "P", "scenario": "model_cv_up", "group": "bracket", "rates": {"main/HC3": {**r, "chain": 0.2}}}}
    b = a.upper_below_lower(u)
    check(len(b) == 1 and b[0]["test"] == "chain" and b[0]["cell"] == "P_L1_model_cv_up", "верхняя ниже нижней показывается")
    ref = {"k": {"rates": {"main/HC3": {"P1": 0.1, "P2": 0.1, "D": 0.1, "chain": 0.1}, "dow/HC3": {"P1": 0.1, "P2": 0.1, "D": 0.1, "chain": 0.1}}}}
    got = {"k": {"rates": {"main/HC3": {"P1": 0.1, "P2": 0.1, "D": 0.1, "chain": 0.1}, "dow/HC3": {"P1": 0.2, "P2": 0.1, "D": 0.1, "chain": 0.1}}}}
    check(a.guard_mismatches(ref, ref) == [] and len(a.guard_mismatches(got, ref)) == 1, "страж ловит расхождение, в том числе в ряду dow")


FROZEN_COMMIT = "fa6b223"
DEPENDENCIES = ("tests/_chain_amend_mc.py", "tests/_chain_mc.py", "tests/test_sentiment_estimate.py", "scripts/parquet_io.py", "scripts/config.py")
SERIES_INSERTIONS = ('"off_topic": off_topic_series(docs), ',    # добавлено в build_all после заморозки (запись 2026-11-03): сверка без неё
                     '    out.update({f"{DECONV_PREFIX}floor": floor_variant(deconvolution_series(docs)), '        # варианты сетки с дамми (запись 2026-11-05)
                     'f"{DECONV_PREFIX}equal_weights": carry_forward(deconvolution_series_weighted(docs, channel_weights(docs))), '
                     'f"{DECONV_PREFIX}channel_fe": carry_forward(deconvolution_series(docs.assign(S=within_channel_S(docs))))})\n')
# Сетка sentiment_chain не импортирует; проверка D1 берёт calendar_exog. Семья Holm добавлена в тот же файл (запись 2026-11-01), поэтому здесь - по частям.
CHAIN_FROZEN = ("lagged", "cov_ols", "maxt_cv", "pw_block_length", "cbb_index", "_gmax", "holm2", "chain_tests", "calendar_exog", "frame_periods", "read_series", "run_chain")
CHAIN_INSERTIONS = ("**family_decisions(res), ", "**report_details(res, series, Z, exog), ")   # добавлены в run_chain после заморозки: сверка без них


def frozen_parts_problems(old: str, new: str, functions, insertions) -> list[str]:
    def parts(src: str) -> dict:
        out = {}
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef) and (functions is None or n.name in functions):
                seg = ast.get_source_segment(src, n)
                for ins in insertions:
                    seg = seg.replace(ins, "")
                out[n.name] = seg
            elif isinstance(n, ast.Assign):
                out[n.targets[0].id] = ast.get_source_segment(src, n)
            elif isinstance(n, ast.AnnAssign):
                out[n.target.id] = ast.get_source_segment(src, n)
        return out
    a, b = parts(old), parts(new)
    return [k for k in a if a[k] != b.get(k)]


def chain_frozen_problems(old: str, new: str) -> list[str]:
    return frozen_parts_problems(old, new, CHAIN_FROZEN, CHAIN_INSERTIONS)


def series_frozen_problems(old: str, new: str) -> list[str]:
    return frozen_parts_problems(old, new, None, SERIES_INSERTIONS)


def _frozen_module() -> types.ModuleType:
    src = subprocess.run(["git", "show", f"{FROZEN_COMMIT}:tests/_chain_dummies_mc.py"], cwd=PROJECT_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    return load(src)


def d13_stage3(a) -> None:
    cal = {"scenarios": {**CAL["scenarios"], "model_cv_W": {"lambda": [0.262, 0.170, 0.252]}}}
    all_c = a.cells(cal)
    third = a.cells_of_stage(all_c, 3)
    check(sorted(c["key"] for c in third) == sorted(f"Rstar_{s}_model_cv_W" for s in am.SHAPES), f"третий прогон: четыре ячейки Rstar W ({len(third)})")
    check(all(c["scenario"] == "model_cv" and c["mapping"] == "W" and c["T"] == 274 and c["config"] == "P" for c in third), "W, нижняя граница OOF, T = 274")
    st = a.star_effects([0.262, 0.170, 0.252])
    check(all(c["A1"] == st["A1"] and c["B2"] == st["B2"] and c["G"] == st["G"] for c in third), "A1*, B2*, G* из λ отображения W")
    other = {c["key"] for st_ in (1, 2) for c in a.cells_of_stage(all_c, st_)}
    check(not other & {c["key"] for c in third} and len(other) == 1032, "в первых двух прогонах этих ячеек нет: 1032")
    cs = {c["key"]: {**c, "rates": {"main/HC3": {"P1": 0.5, "P2": 0.5, "chain": 0.5, "holm_chain": 0.5}}} for c in third}
    check(a.null_table(cs) == {} and a.gate_table(cs) == {} and a.upper_below_lower(cs) == [], "ячейки ничего не решают: нет в таблицах нулевых долей и пункта 14")


def d14_frozen(a) -> None:
    old = _frozen_module()
    for name, cal in (("проба", CAL), *((("calib.json", __import__("json").loads(old.CALIB.read_text(encoding="utf-8"))),) if old.CALIB.is_file() else ())):
        was, now = old.cells(cal), a.cells(cal)
        for st in (1, 2):
            w, n = old.cells_of_stage(was, st), a.cells_of_stage(now, st)
            check(w == n, f"{name}: прогон {st}, определения и порядок = {FROZEN_COMMIT} ({len(w)})")
            check(all([c["key"] for c in am.part_of(w, k, 4)] == [c["key"] for c in am.part_of(n, k, 4)] for k in range(4)), f"{name}: прогон {st}, части те же")
    check((a.SEED0, a.REPS, a.BASE_T, a.CAL_SEED0, a.CAL_REPS) == (old.SEED0, old.REPS, old.BASE_T, old.CAL_SEED0, old.CAL_REPS), "сиды и число повторений те же")
    check(a.MODES == old.MODES and (a.MAP_W_MU == old.MAP_W_MU).all() and (a.MAP_W_NEUTRAL == old.MAP_W_NEUTRAL).all(), "режимы и отображение W те же")
    inp = _inp(T=120)
    bk = am.bank(113, draws=200)
    same = True
    for sc_name, mapping in (("base", "A"), ("model_cv", "W"), ("model_check_up", "A")):
        c = _cell(a, sc_name, 120, mapping=mapping)
        same = same and repr(a.replicate(inp, c, 9000, None, bk)) == repr(old.replicate(inp, c, 9000, None, bk))
    check(same, "replicate побитно на ячейках base, OOF W, check верхняя")
    diff = subprocess.run(["git", "diff", "--quiet", FROZEN_COMMIT, "--", *DEPENDENCIES], cwd=PROJECT_ROOT).returncode
    check(diff == 0, "модули-зависимости сетки не менялись с " + FROZEN_COMMIT)
    was = subprocess.run(["git", "show", f"{FROZEN_COMMIT}:scripts/sentiment_chain.py"], cwd=PROJECT_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    now = (PROJECT_ROOT / "scripts" / "sentiment_chain.py").read_text(encoding="utf-8")
    check(chain_frozen_problems(was, now) == [], f"sentiment_chain: функции теста и константы те же, что в {FROZEN_COMMIT}")
    check(chain_frozen_problems(was, now.replace("if p_lo <= alpha / 2:", "if p_lo <= alpha:")) == ["holm2"] and chain_frozen_problems(was, now.replace("ALPHA = 0.05", "ALPHA = 0.10")) == ["ALPHA"]
          and chain_frozen_problems(was, now.replace("Z = np.random.default_rng(Z_SEED).standard_normal((N_Z, LAG_RANGE))", "Z = np.random.default_rng(1).standard_normal((N_Z, LAG_RANGE))")) == ["run_chain"]
          and chain_frozen_problems(was, now.replace('periods = fr["period"]', 'periods = fr["period2"]')) == ["read_series"],
          "контроль: изменённая функция и константа находятся")
    was_s = subprocess.run(["git", "show", f"{FROZEN_COMMIT}:scripts/sentiment_series.py"], cwd=PROJECT_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    now_s = (PROJECT_ROOT / "scripts" / "sentiment_series.py").read_text(encoding="utf-8")
    check(series_frozen_problems(was_s, now_s) == [], f"sentiment_series: все функции и константы те же, что в {FROZEN_COMMIT}, build_all — без вставок off_topic и вариантов")
    check(all(now_s.count(ins) == 1 for ins in SERIES_INSERTIONS) and len(SERIES_INSERTIONS) == 2, "каждая записанная вставка — ровно один раз (записи 2026-11-03, 2026-11-05)")
    check(series_frozen_problems(was_s, now_s.replace("GAP_MIN: float = ", "GAP_MIN: float = 2 * ")) == ["GAP_MIN"]
          and series_frozen_problems(was_s, now_s.replace('"deconvolution": carry_forward(deconvolution_series(docs))}', '"deconvolution": deconvolution_series(docs)}')) == ["build_all"],
          "контроль: изменённая константа и build_all находятся")


def d15_attenuated(a) -> None:
    rec = {"lambda": [0.5, 0.25, 0.4], "r2_series_on_e": [0.2, 0.6, 0.9]}
    got = a.implied_attenuated(rec)
    check(abs(got["A1_observed"] - 0.175) < 1e-12 and abs(got["B2_observed"] - 0.32) < 1e-12, "наблюдаемый эффект: A1·λb/λg, B2·λm/λb")
    check(abs(got["A1_attenuated"] - 0.035) < 1e-12 and abs(got["B2_attenuated"] - 0.192) < 1e-12, "ослабленный: умножен на R² запаздывающего регрессора своего пути")
    base = a.implied_attenuated({"lambda": [1.0, 1.0, 1.0], "r2_series_on_e": [0.579, 0.856, 0.663]})
    check(abs(base["A1_attenuated"] - 0.35 * 0.579) < 1e-12 and abs(base["B2_attenuated"] - 0.20 * 0.856) < 1e-12, "base тоже ослаблен: R² < 1")
    table = a.attenuated_table({"scenarios": {"base": rec, "model_cv": rec}})
    check(set(table) == {"base", "model_cv"}, "таблица по всем калиброванным сценариям, base включён")


def d16_chain_iut(a) -> None:
    g = a.gate_table(_gate_cells(a))
    check(g["chain|L1|T274"]["gate"] == 0.82, "решает цепочка после Holm")
    check(g["P1|L1|T274"]["gate"] == 0.9 and g["P1|L1|T274"]["reading"] == "not stated without family power", "путь не ниже 0.80: без мощности семьи не объявляется информативным")
    low = _gate_cells(a)
    low["P_L5_model_cv"]["rates"]["main/HC3"]["P2"] = 0.7
    check(a.gate_table(low)["P2|L5|T274"]["reading"] == "not informative", "путь ниже 0.80: not informative")
    check(g["chain_iut|L1|T274"]["gate"] == 0.85 and g["chain_iut|L1|T274"]["reading"] == "reported, does not gate", "цепочка без поправки рядом и не решает")


def d17_pools(a) -> None:
    lay = np.array([2] * 13 + [0] * 10 + [2] * 25)
    lang = np.array(["ru"] * 48)
    y = np.array([1] * 23 + [-1] * 25)
    s = np.array([0.5] * 13 + [0.1] * 10 + [-0.5] * 25)
    rows = a.pool_table(lay, lang, y, s)
    r = next(x for x in rows if (x["layer"], x["language"], x["label"]) == (2, "ru", 1))
    check(r["level"] == "all" and r["n_cell"] == 13 and r["n_pool"] == 23 and abs(r["mean_pool"] - (13 * 0.5 + 1.0) / 23) < 1e-12, "13 документов: пул всех слоёв, n и среднее пула видны")
    u = a.unpooled(s, lay == 2, y == 1, seed=1)
    check(u["n"] == 13 and u["mean"] == 0.5 and u["ci"] == [0.5, 0.5], "несведённая цифра: только свой слой")
    x = np.arange(40, dtype=float)
    u1, u2 = a.unpooled(x, np.ones(40, bool), np.ones(40, bool), seed=1), a.unpooled(x, np.ones(40, bool), np.ones(40, bool), seed=1)
    check(u1 == u2 and u1["ci"][0] < 19.5 < u1["ci"][1], "CI воспроизводится и содержит среднее")
    w = np.where(x < 20, 3.0, 1.0)
    uw = a.unpooled(x, np.ones(40, bool), np.ones(40, bool), seed=1, w=w)
    check(abs(uw["mean"] - (x * w).sum() / w.sum()) < 1e-12 and uw["mean"] < 19.5, "веса входят в среднее")
    tiny = a.unpooled(np.array([0.7, 0.2]), np.ones(2, bool), np.ones(2, bool), seed=1)
    check(tiny == {"n": 2, "mean": None, "ci": None}, "меньше трёх документов: среднее не показывается")
    check(abs(a.slope_from_labels(0.5, -0.7) - 0.6) < 1e-12, "приближённый наклон (m₊ − m₋)/2")


GROUPS = (("D1", d1_exog), ("D2", d2_same), ("D3", d3_labels), ("D4", d4_rank), ("D5", d5_calib), ("D6", d6_mapping), ("D7", d7_cells),
          ("D8", d8_replicate), ("D9", d9_type), ("D10", d10_rule1), ("D11", d11_gate), ("D12", d12_tables),
          ("D13", d13_stage3), ("D14", d14_frozen), ("D15", d15_attenuated), ("D16", d16_chain_iut), ("D17", d17_pools))
MUTANTS = [("ранг в обратную сторону", "np.sort(vals[pos])", "np.sort(vals[pos])[::-1]", d4_rank),
           ("ничьи без случайности", "np.lexsort((rng.random(len(pos)), e[pos]))", "np.argsort(e[pos], kind=\"stable\")", d4_rank),
           ("labels не метка", "            S[idx] = y\n", "            S[idx] = 0.5 * y\n", d3_labels),
           ("W без доли нейтральных", '"mu": MAP_W_MU, "neutral": MAP_W_NEUTRAL}', '"mu": MAP_W_MU}', d6_mapping),
           ("без дамми в сетке", "exog = primary_exog(T) if dummies else am.step_dummy(T)", "exog = am.step_dummy(T)", d8_replicate),
           ("решает верхняя граница", "lows[mp] = _rate(lo, inf, what)", "lows[mp] = _rate(up if up is not None else lo, inf, what)", d11_gate),
           ("цепочка без Holm", '("chain", "holm_chain")', '("chain", "chain")', d11_gate),
           ("лучшее отображение", '"gate": min(lows.values())', '"gate": max(lows.values())', d11_gate),
           ("лучший источник", "g = min(v[\"gate\"] for v in row.values())", "g = max(v[\"gate\"] for v in row.values())", d11_gate),
           ("A1* перевёрнут", '"A1": 0.35 * g / b, "B2"', '"A1": 0.35 * b / g, "B2"', d7_cells),
           ("нет нулевых ячеек верхней границы", '("labels", "model_cv_up", "model_check_up"):\n        out += [_cell(f"{cfg}_{s}_{sc}", "bracket", sc, cfg, s, BASE_T) for cfg in am.CONFIG_NAMES',
            '("labels", "model_cv_up", "model_check_up"):\n        out += [_cell(f"{cfg}_{s}_{sc}", "bracket", sc, cfg, s, BASE_T) for cfg in ("P",)', d7_cells),
           ("Rstar W в первом прогоне", 'if c["group"] == "star" and c.get("mapping") == "W":\n        return 3', 'if c["group"] == "star" and c.get("mapping") == "W":\n        return 1', d13_stage3),
           ("Rstar W с λ основного отображения", 'st = star_effects(calib["scenarios"]["model_cv_W"]["lambda"])\n        for s', 'st = star_effects(calib["scenarios"]["model_cv"]["lambda"])\n        for s', d13_stage3),
           ("сдвиг сидов", "SEED0 = am.SEED0", "SEED0 = am.SEED0 + 1", d14_frozen),
           ("изменён эффект FP", '"FP1": 0.20 * g / b', '"FP1": 0.25 * g / b', d14_frozen),
           ("порядок ячеек изменён", "    return out\n\n\ndef stage_of", "    return out[1:] + out[:1]\n\n\ndef stage_of", d14_frozen),
           ("R² не того слоя", '0.35 * b / g * r2[0]', '0.35 * b / g * r2[1]', d15_attenuated),
           ("ослабление не применено", '0.20 * m / b * r2[1]', '0.20 * m / b', d15_attenuated),
           ("цепочка без поправки решает", '"reading": ("reported, does not gate" if test == "chain_iut" else', '"reading": (', d16_chain_iut),
           ("путь объявляется информативным", 'PATH_ABOVE = "not stated without family power"', 'PATH_ABOVE = "likely detected"', d16_chain_iut),
           ("несведённая цифра из всех слоёв", "x, w_ = s[lay_mask & lab_mask], None if w is None else w[lay_mask & lab_mask]", "x, w_ = s[lab_mask], None if w is None else w[lab_mask]", d17_pools),
           ("среднее одного документа показано", "if len(x) < MIN_SHOW:", "if len(x) < 1:", d17_pools)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Сетка основного теста с дамми")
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
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_chain_dummies_mc() -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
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
