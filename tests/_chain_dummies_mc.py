# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_amend_mc as am  # noqa: E402
import _chain_mc as cm  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "dummies"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "chain_dummies.json"
SUMMARY_3 = PROJECT_ROOT / "logs" / "estimation_mc" / "chain_dummies_stage3.json"
ITEM7 = OUT_DIR / "item7.json"
FINAL_SCORES = PROJECT_ROOT.parent / "cv_pinned" / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet"
FINAL_JSON = PROJECT_ROOT.parent / "cv_pinned" / "models" / "sentiment_v1" / "final" / "xlmr_ft" / "final.json"
OOF_JSON = PROJECT_ROOT.parent / "cv_pinned" / "logs" / "sentiment_v1" / "oof_xlmr_ft.json"
MIN_SHOW = 3                # среднее по меньшему числу документов не показывается
BOOT_B = 10000
CALIB = OUT_DIR / "calib.json"
REF = PROJECT_ROOT / "logs" / "estimation_mc" / "chain_amend.json"
REPS = am.REPS
SEED0 = am.SEED0
BASE_T = am.BASE_T
SHAPES = am.SHAPES
SIZE_MAX = am.SIZE_MAX
REF_POWER = 0.80
PATH_ABOVE = "not stated without family power"   # доли P1, P2 - верхние границы мощности в семье Holm: решают только вниз
CAL_SEED0 = 8000
CAL_REPS = 200
# Взвешенные on-topic метки W, 455 документов (government 102, blogger 117, mass 236); порядок t.LAYER_ORDER; запись 2026-11-01.
MAP_W_MU = np.array([0.18003454476882214, -0.040008142688286986, -0.2721166896322642])
MAP_W_NEUTRAL = np.array([0.7909249362466622, 0.8051950941930566, 0.27138514294992444])
MODES = {"labels": (None, "labels"), "model_cv": ("model_cv", "draw"), "model_cv_up": ("model_cv", "rank"),
         "model_check": ("model_check", "draw"), "model_check_up": ("model_check", "rank")}
BOUNDS = ("model_cv", "model_cv_up", "model_check", "model_check_up")
T_CONFIGS = ("N0", "N1", "N2", "P")
GRID_SCENARIOS = ("base", "ar02", "ar05", "ar08", "model_cv", "model_check", "gov_m4", "gov_m16", "channel")
T_KEPT = (122, 396, 547)
GUARD_CELLS = ("N2_L1_base", "P_L1_model_cv", "P_L1_model_check", "T396_P_L1", "N0_L1_gov_m4", "N0_L1_weekday")


# 1. Основная спецификация
def primary_exog(T: int) -> np.ndarray:
    """Шесть дамми дня недели; при T > 274 ещё ступень 2026-09-01. День 0 - понедельник 2025-12-01."""
    wk = am.weekday_dummies(T)
    step = am.step_dummy(T)
    return wk if step is None else np.column_stack([wk, step])


# 2. Документы
def assign_by_rank(inp: dict, idx: np.ndarray, y: np.ndarray, vals: np.ndarray, e: np.ndarray, rng) -> np.ndarray:
    """Внутри слой x язык x метка те же значения: наибольшее S - документу с наибольшим e; ничьи случайно."""
    out = vals.copy()
    key_l, key_lang = inp["layer"][idx], inp["language"][idx]
    for lay in np.unique(key_l):
        for lang in np.unique(key_lang[key_l == lay]):
            for lab in am.t_labels():
                pos = np.flatnonzero((key_l == lay) & (key_lang == lang) & (y == lab))
                if len(pos):
                    order = np.lexsort((rng.random(len(pos)), e[pos]))
                    out[pos[order]] = np.sort(vals[pos])
    return out


def doc_series(inp: dict, signal: np.ndarray, mood: np.ndarray, rng, *, sigma_mult: np.ndarray | None = None,
               weekday: np.ndarray | None = None, offset: np.ndarray | None = None, mode: tuple | None = None, model_rng=None,
               rank_rng=None, channel_variants: bool = False, collect: dict | None = None) -> dict:
    """am.doc_series: те же числа и порядок; mode = (источник пулов, labels | draw | rank) на on-topic документах."""
    day, layer, p = inp["day"], inp["layer"], inp["p"]
    T = signal.shape[1]
    n = len(p)
    on = rng.random(n) < p
    on_mean = inp["mu"][layer] + signal[layer, day]
    if weekday is not None:
        on_mean = on_mean + weekday[layer, day % 7]
    sigma = inp["sigma"] if sigma_mult is None else inp["sigma"] * np.sqrt(sigma_mult)
    S = np.where(on, on_mean, mood[day]) + sigma[layer] * rng.standard_normal(n)
    y = None
    if mode is not None:
        source, how = mode
        idx = np.flatnonzero(on)
        y = am.draw_labels(on_mean[idx], inp["neutral"][layer[idx]], model_rng)
        if how == "labels":
            S[idx] = y
        else:
            vals = am.draw_scores({**inp, "pools": inp["pools_by"][source]}, idx, y, model_rng)
            S[idx] = assign_by_rank(inp, idx, y, vals, on_mean[idx], rank_rng) if how == "rank" else vals
    if offset is not None:
        S = S + offset
    key = layer * T + day
    size = 3 * T
    out = {"main": am.deconv(key, p, S, size).reshape(3, T)}
    if channel_variants:
        out["equal"] = am.deconv(key, p, S, size, am.channel_weights(inp, key, size)).reshape(3, T)
        out["fe"] = am.deconv(key, p, am.within_channel(inp, S), size).reshape(3, T)
    if collect is not None:
        collect.update(on=on, on_mean=on_mean, S=S, y=y)
    return out


def scenario_series(inp: dict, cell: dict, s: int, wk: np.ndarray | None, collect: dict | None = None) -> tuple[dict, dict]:
    """Вход с отображением ячейки и ряды одного повторения: потоки как am.replicate; [s, 9] - только ничьи ранга."""
    sc, T = cell["scenario"], cell["T"]
    if cell.get("mapping", "A") == "W":
        inp = {**inp, "mu": MAP_W_MU, "neutral": MAP_W_NEUTRAL}
    w = t.lag_shape(cell["shape"])
    tr = am.dgp_ar(s, T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w, am.AR_RHOS.get(sc, 0.0))
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, cm.RHO, np.random.default_rng([s, 5]))
    kw: dict = {}
    if sc in am.GOV_M:
        kw["sigma_mult"] = np.array([am.GOV_M[sc], 1.0, 1.0])
    elif sc == "weekday":
        kw["weekday"] = wk
    elif sc == "channel":
        kw["offset"] = am.channel_offsets(inp, np.random.default_rng([s, 7]))
        kw["channel_variants"] = True
    elif sc in MODES:
        kw["mode"] = MODES[sc]
        kw["model_rng"] = np.random.default_rng([s, 8])
        kw["rank_rng"] = np.random.default_rng([s, 9])
    ds = doc_series(inp, signal, mood, np.random.default_rng([s, 2]), collect=collect, **kw)
    if collect is not None:
        collect["signal"] = signal
    return inp, ds


def replicate(inp: dict, cell: dict, s: int, wk: np.ndarray | None = None, bk: dict | None = None, *, dummies: bool = True) -> dict:
    """Одно повторение; dummies=False - как сетка 4824bca (только страж)."""
    sc, T = cell["scenario"], cell["T"]
    inp2, ds = scenario_series(inp, cell, s, wk)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, am.K))
    exog = primary_exog(T) if dummies else am.step_dummy(T)
    out = {name: am.inference(t.as_series(arr), Z, bk, exog=exog) for name, arr in ds.items()}
    if sc == "base" and T == BASE_T and "floor_mask" in inp2 and cell.get("group") == "scenario":
        out["floor"] = am.inference(t.as_series(am.apply_floor(ds["main"], inp2["floor_mask"])), Z, bk, exog=exog)
    if sc == "weekday":
        out["dow"] = am.inference(t.as_series(ds["main"]), Z, bk, exog=am.weekday_dummies(T))
    return out


# 3. Ячейки
def _cell(key: str, group: str, sc: str, cfg: str, s: str, T: int, mapping: str = "A") -> dict:
    a1, b2, g, f = cm.CONFIGS[cfg]
    return {"key": key, "group": group, "scenario": sc, "config": cfg, "shape": s, "T": T, "mapping": mapping,
            "A1": a1, "B2": b2, "G": g, "F": f}


def star_effects(lam) -> dict:
    """Эффекты в DGP, при которых наблюдаемый эффект равен base."""
    g, b, m = (float(x) for x in lam)
    return {"A1": 0.35 * g / b, "B2": 0.20 * b / m, "G": 0.25 * g / m, "FP1": 0.20 * g / b, "FP2": 0.20 * b / m}


def cells(calib: dict | None = None) -> list[dict]:
    keep_T = {c["key"] for c in am.cells() if c["group"] == "T" and c["T"] in T_KEPT}
    out = []
    for c in am.cells():
        if (c["group"] == "scenario" and c["scenario"] in GRID_SCENARIOS) or c["group"] == "sweep" or c["key"] in keep_T:
            out.append({**c, "mapping": "A"})
    for s in SHAPES:
        out += [_cell(f"T547_{cfg}_{s}", "T", "base", cfg, s, 547) for cfg in ("P", "N1", "N2")]
    for sc in ("labels", "model_cv_up", "model_check_up"):
        out += [_cell(f"{cfg}_{s}_{sc}", "bracket", sc, cfg, s, BASE_T) for cfg in am.CONFIG_NAMES for s in SHAPES]
    for sc in ("labels", *BOUNDS):
        out += [_cell(f"T396_{cfg}_{s}_{sc}", "bracket", sc, cfg, s, am.T_POOLED) for cfg in T_CONFIGS for s in SHAPES]
    for T_ in (am.T_NEW, 547):
        out += [_cell(f"T{T_}_{cfg}_{s}_{sc}", "bracket", sc, cfg, s, T_) for sc in BOUNDS for cfg in T_CONFIGS for s in SHAPES]
    for sc in ("labels", "model_cv", "model_cv_up"):
        out += [_cell(f"{cfg}_{s}_{sc}_W", "mapping", sc, cfg, s, BASE_T, "W") for cfg in am.CONFIG_NAMES for s in SHAPES]
        out += [_cell(f"T396_{cfg}_{s}_{sc}_W", "mapping", sc, cfg, s, am.T_POOLED, "W") for cfg in T_CONFIGS for s in SHAPES]
    if calib is not None:
        for sc in BOUNDS:
            st = star_effects(calib["scenarios"][sc]["lambda"])
            for s in SHAPES:
                out.append({**_cell(f"Rstar_{s}_{sc}", "star", sc, "P", s, BASE_T), "A1": st["A1"], "B2": st["B2"], "G": st["G"]})
                for T_ in (BASE_T, am.T_POOLED):
                    out.append({**_cell(f"FP1star_T{T_}_{s}_{sc}", "star", sc, "N2", s, T_), "A1": st["FP1"], "B2": 0, "G": st["G"]})
                    out.append({**_cell(f"FP2star_T{T_}_{s}_{sc}", "star", sc, "N1", s, T_), "A1": 0, "B2": st["FP2"], "G": st["G"]})
        st = star_effects(calib["scenarios"]["model_cv_W"]["lambda"])
        for s in SHAPES:
            out.append({**_cell(f"Rstar_{s}_model_cv_W", "star", "model_cv", "P", s, BASE_T, "W"), "A1": st["A1"], "B2": st["B2"], "G": st["G"]})
    return out


def stage_of(c: dict) -> int:
    """Правило времени: развёртка и T = 122, 547 - второй прогон; Rstar отображения W - третий, после всех."""
    if c["group"] == "star" and c.get("mapping") == "W":
        return 3
    return 2 if c["group"] == "sweep" or c["T"] in (am.T_NEW, 547) else 1


def cells_of_stage(all_cells: list[dict], stage: int) -> list[dict]:
    return [c for c in all_cells if stage_of(c) == stage]


# 4. Сводка ячейки
def type_chain(reps: list[dict], inf: str, a1: float, b2: float) -> dict:
    """Среди отвержений цепочки: Type S - неверный знак C7_P1*C7_P2, Type M - медиана |C7_P1*C7_P2| / |A1*B2|."""
    x = [r["C7_P1"] * r["C7_P2"] for r in reps if r[inf]["chain"]]
    truth = a1 * b2
    if truth == 0 or not x:
        return {"rejections": len(x), "type_s": None, "type_m": None}
    x = np.asarray(x, dtype=float)
    return {"rejections": int(len(x)), "type_s": float(np.mean(np.sign(x) != np.sign(truth))),
            "type_m": float(np.median(np.abs(x) / abs(truth)))}


def summarize(rs: list[dict], cell: dict) -> dict:
    out = am.summarize(rs, cell)
    for name in rs[0]:
        reps = [r[name] for r in rs]
        for inf in am.INFERENCES:
            out["extras"][name]["type"][inf]["chain"] = type_chain(reps, inf, cell["A1"], cell["B2"])
    return out


# 5. Калибровка: пункт 4 / Калибрлеу
def calib_one(inp: dict, sc: str, mapping: str, reps: int = CAL_REPS, seed0: int = CAL_SEED0) -> dict:
    day, layer = inp["day"], inp["layer"]
    T = int(day.max()) + 1
    size = 3 * T
    cell = _cell("c", "calib", sc, "P", "L1", T, mapping)
    key = layer * T + day
    cxy, cxx = np.zeros(3), np.zeros(3)
    r2 = np.zeros((reps, 3))
    sum_s, cnt_s = np.zeros((3, 3)), np.zeros((3, 3))
    clip_e, bind = np.zeros(3), np.zeros(3)
    for i in range(reps):
        col: dict = {}
        inp2, ds = scenario_series(inp, cell, seed0 + i, None, collect=col)
        on, S = col["on"], col["S"]
        e = inp2["mu"][:, None] + col["signal"]
        n_on = np.bincount(key[on], minlength=size).reshape(3, T)
        sum_on = np.bincount(key[on], S[on], size).reshape(3, T)
        for lay in range(3):
            ok = n_on[lay] > 0                       # слой-день без on-topic документов в наклон не входит
            xo = e[lay][ok] - e[lay][ok].mean()
            yo = sum_on[lay][ok] / n_on[lay][ok]
            cxy[lay] += float(xo @ (yo - yo.mean()))
            cxx[lay] += float(xo @ xo)
            x = e[lay] - e[lay].mean()
            d = ds["main"][lay] - ds["main"][lay].mean()
            r2[i, lay] = float((x @ d) ** 2 / ((x @ x) * (d @ d)))
            clip_e[lay] += float((np.abs(e[lay]) >= 1).mean())
            if "neutral" in inp2:
                bind[lay] += float((np.abs(e[lay]) > 1 - inp2["neutral"][lay]).mean())
        if col["y"] is not None:
            idx = np.flatnonzero(on)
            for j, lab in enumerate(am.t_labels()):
                m = col["y"] == lab
                sum_s[j] += np.bincount(layer[idx[m]], S[idx[m]], 3)
                cnt_s[j] += np.bincount(layer[idx[m]], minlength=3)
    with np.errstate(invalid="ignore", divide="ignore"):
        es = sum_s / cnt_s
    return {"lambda": (cxy / cxx).tolist(), "r2_series_on_e": r2.mean(axis=0).tolist(),
            "E_S_given_label": {str(lab): [None if np.isnan(v) else float(v) for v in es[j]] for j, lab in enumerate(am.t_labels())},
            "doc_share_by_label": {str(lab): (cnt_s[j] / np.maximum(cnt_s.sum(axis=0), 1)).tolist() for j, lab in enumerate(am.t_labels())},
            "share_days_e_at_limit": (clip_e / reps).tolist(), "share_days_neutral_binds": (bind / reps).tolist()}


def dgp_clip_share(a1: float, b2: float, g: float, shape: str, reps: int = CAL_REPS, seed0: int = CAL_SEED0) -> list[float]:
    """Доля дней сигнала слоя на границе ±1 в DGP."""
    w = t.lag_shape(shape)
    F0 = 0 * t.lag_shape(cm.F_SHAPE)
    hit = np.zeros(3)
    for i in range(reps):
        d = am.dgp_ar(seed0 + i, BASE_T, a1 * w, F0, g * w, b2 * w, 0.0)
        hit += [float((np.abs(d[c].to_numpy()) >= 1).mean()) for c in ("S_gov", "S_blog", "S_mass")]
    return (hit / reps).tolist()


def calibrate(inp: dict, reps: int = CAL_REPS) -> dict:
    combos = [(sc, "A") for sc in ("base", "labels", *BOUNDS, "gov_m4", "gov_m16")] + [(sc, "W") for sc in ("labels", "model_cv", "model_cv_up")]
    scen = {(sc if m == "A" else f"{sc}_W"): calib_one(inp, sc, m, reps) for sc, m in combos}
    for rec in scen.values():
        g, b, ms = rec["lambda"]
        rec["implied_observed"] = {"A1": 0.35 * b / g, "B2": 0.20 * ms / b, "G": 0.25 * ms / g}
    star = {sc: star_effects(scen[sc]["lambda"]) for sc in BOUNDS}
    clips = {"nominal": {s: dgp_clip_share(0.35, 0.20, 0.25, s, reps) for s in SHAPES}}
    for sc, st in star.items():
        clips[sc] = {s: dgp_clip_share(st["A1"], st["B2"], st["G"], s, reps) for s in SHAPES}
    return {"seeds": [CAL_SEED0, CAL_SEED0 + reps - 1], "config": "P", "shape": "L1", "scenarios": scen, "star": star, "dgp_clip_share": clips}


# 6. Решения и таблицы
def _rate(c: dict, inf: str, what: str) -> float:
    return c["rates"][f"main/{inf}"][what]


def rule1(cs: dict) -> dict:
    """Правило 1 для спецификации с дамми: HC3 или, если не держит в нулевых ячейках base и AR, EWC/fixed-b."""
    scen = {k: c for k, c in cs.items() if c.get("group") == "scenario"}
    if not scen:
        raise ValueError("нет ячеек")
    ar = ("base", *am.AR_RHOS)
    m, w = am._null_max(scen, "main/HC3", ar)
    if m <= SIZE_MAX + 1e-12:
        return {"chosen": "HC3", "rule": "HC3 holds", "limitation": None, "max_size": m, "cell": w}
    return {**am._choose(scen, {"EWC": "main/EWC", "NW": "main/NW"}, ar), "HC3_max": m, "HC3_cell": w}


def null_table(cs: dict) -> dict:
    """Наибольшая нулевая доля по группе ячеек: сценарий, отображение, T; число выше SIZE_MAX; все ряды и выводы."""
    groups: dict = {}
    for key, c in cs.items():
        if c.get("group") in ("sweep", "star") or c["config"] not in am.NULL_RATES:
            continue
        g = groups.setdefault(f"{c['scenario']}|{c.get('mapping', 'A')}|T{c['T']}", {})
        for series_inf, row in c["rates"].items():
            for r in am.NULL_RATES[c["config"]]:
                cur = g.setdefault(series_inf, {"max": -1.0, "cell": "", "above": 0, "rates": 0})
                cur["rates"] += 1
                cur["above"] += int(row[r] > SIZE_MAX + 1e-12)
                if row[r] > cur["max"]:
                    cur["max"], cur["cell"] = row[r], f"{key}/{r}"
    return groups


def _key(s: str, sc: str, T: int, mapping: str = "A") -> str:
    head = f"P_{s}_{sc}" if T == BASE_T else f"T{T}_P_{s}_{sc}"
    return head + ("_W" if mapping == "W" else "")


def gate_table(cs: dict, inf: str = "HC3") -> dict:
    """Пункт 14: по тесту, форме и T. Источник OOF: нижняя граница, меньшая мощность двух отображений, где есть оба;"""
    out: dict = {}
    for T_ in (am.T_NEW, BASE_T, am.T_POOLED, 547):
        for s in SHAPES:
            for test, what in (("P1", "P1"), ("P2", "P2"), ("chain", "holm_chain"), ("chain_iut", "chain")):
                row: dict = {}
                for src in ("model_cv", "model_check"):
                    lows, ups = {}, {}
                    for mp in ("A", "W"):
                        lo, up = cs.get(_key(s, src, T_, mp)), cs.get(_key(s, f"{src}_up", T_, mp))
                        if lo is not None:
                            lows[mp] = _rate(lo, inf, what)
                        if up is not None:
                            ups[mp] = _rate(up, inf, what)
                    if lows:
                        row[src] = {"lower": lows, "upper": ups, "gate": min(lows.values())}
                if row:
                    g = min(v["gate"] for v in row.values())
                    out[f"{test}|{s}|T{T_}"] = {**row, "gate": g, "reading": ("reported, does not gate" if test == "chain_iut" else
                                                                              "not informative" if g < REF_POWER else
                                                                              PATH_ABOVE if test in ("P1", "P2") else "likely detected")}
    return out


def upper_below_lower(cs: dict, inf: str = "HC3") -> list[dict]:
    """Ячейки P, где верхняя граница ниже нижней."""
    out = []
    for key, c in cs.items():
        if c["config"] != "P" or c.get("group") == "star" or not c["scenario"].endswith("_up"):
            continue
        lo = cs.get(key.replace("_up", ""))
        if lo is None:
            continue
        for what in ("P1", "P2", "chain"):
            if _rate(c, inf, what) < _rate(lo, inf, what):
                out.append({"cell": key, "test": what, "upper": _rate(c, inf, what), "lower": _rate(lo, inf, what)})
    return out


def tost_measured(cs: dict, inf: str = "HC3") -> dict:
    """TOST при измеренной ошибке: истинный ноль (N0); наблюдаемый эффект 0.20 (FP); номинальные N1, N2."""
    out: dict = {}
    for key, c in cs.items():
        if c["scenario"] not in MODES or c["config"] not in ("N0", "N1", "N2"):
            continue
        out[key] = {"T": c["T"], "mapping": c.get("mapping", "A"), "tost_P1": _rate(c, inf, "tost_P1"), "tost_P2": _rate(c, inf, "tost_P2")}
    return out


def type_table(cs: dict, calib: dict, inf: str = "HC3") -> dict:
    """Type S и M ячеек P при ошибке: к номинальной истине и к наблюдаемой (M x номинал / наблюдаемый)."""
    out: dict = {}
    for key, c in cs.items():
        if c["config"] != "P" or c["scenario"] not in BOUNDS or c["T"] not in (BASE_T, am.T_POOLED) or c.get("group") == "star":
            continue
        name = c["scenario"] + ("_W" if c.get("mapping") == "W" else "")
        obs = calib["scenarios"][name]["implied_observed"]
        ty = c["extras"]["main"]["type"][inf]
        ratio = {"P1": 0.35 / obs["A1"], "P2": 0.20 / obs["B2"], "chain": 0.35 * 0.20 / (obs["A1"] * obs["B2"])}
        out[key] = {test: {**ty[test], "type_m_observed": None if ty[test]["type_m"] is None else ty[test]["type_m"] * ratio[test]}
                    for test in ("P1", "P2", "chain")}
    return out


def implied_attenuated(rec: dict) -> dict:
    g, b, m = rec["lambda"]
    r2 = rec["r2_series_on_e"]
    return {"A1_observed": 0.35 * b / g, "A1_attenuated": 0.35 * b / g * r2[0], "B2_observed": 0.20 * m / b, "B2_attenuated": 0.20 * m / b * r2[1]}


def attenuated_table(calib: dict) -> dict:
    return {name: implied_attenuated(rec) for name, rec in calib["scenarios"].items()}


def pool_table(layer, language, y, s) -> list[dict]:
    """Пункт 7: ячейка слой x язык x метка, n в ней, до какого уровня сведена, n и среднее использованного пула."""
    pools = am.build_pools(layer, language, y, s)
    out = []
    for r in pools.report():
        level, v = pools.resolve(r["layer"], r["language"], r["label"])
        out.append({**r, "language": str(r["language"]), "level": level, "n_pool": int(len(v)), "mean_pool": float(v.mean())})
    return out


def unpooled(s, lay_mask, lab_mask, *, seed: int, w=None, B: int = BOOT_B) -> dict:
    """Среднее S только своего слоя и метки с перцентильным CI; документы ресэмплируются, веса - вместе с ними."""
    x, w_ = s[lay_mask & lab_mask], None if w is None else w[lay_mask & lab_mask]
    if len(x) < MIN_SHOW:
        return {"n": int(len(x)), "mean": None, "ci": None}
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    if w_ is None:
        mean, boot = float(x.mean()), x[idx].mean(axis=1)
    else:
        mean, boot = float((x * w_).sum() / w_.sum()), (x[idx] * w_[idx]).sum(axis=1) / w_[idx].sum(axis=1)
    return {"n": int(len(x)), "mean": mean, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def slope_from_labels(m_plus: float, m_minus: float) -> float:
    """Наклон E[S | e], пока ограничение на долю нейтральных не действует: P(±1) = (1 - P(0) ± e)/2."""
    return (m_plus - m_minus) / 2


def guard_mismatches(got: dict, ref: dict) -> list[dict]:
    """Без дамми ячейки равны chain_amend.json: все три вывода, P1, P2, D, chain; weekday - и ряд dow."""
    out = []
    for key, c in got.items():
        for series_inf in c["rates"]:
            if series_inf.split("/")[0] in ("main", "dow"):
                for w in ("P1", "P2", "D", "chain"):
                    a, b = c["rates"][series_inf][w], ref[key]["rates"][series_inf][w]
                    if a != b:
                        out.append({"cell": key, "what": f"{series_inf}/{w}", "got": a, "ref": b})
    return out


def mapping_w_mismatches() -> list[str]:
    """Значения в коде = взвешенным on-topic меткам W из файлов разметки."""
    import sentiment_run as sr
    _, docs, _, _, _ = sr.build_data()
    w = docs[docs["label_source"] == "wave2"]
    bad = []
    for i, lay in enumerate(t.LAYER_ORDER):
        g = w[w["actor_type"] == lay]
        wt, y = g["design_weight"].astype(float).to_numpy(), g["y"].to_numpy()
        if len(g) < am.MIN_COUNT:
            bad.append(f"{lay}: меньше {am.MIN_COUNT} документов W")
        if abs(np.sum(wt * y) / wt.sum() - MAP_W_MU[i]) > 1e-12 or abs(np.sum(wt * (y == 0)) / wt.sum() - MAP_W_NEUTRAL[i]) > 1e-12:
            bad.append(f"{lay}: значения W ≠ меткам")
    return bad


# 7. Запуск
def run_cells(inp: dict, todo: list[dict], reps: int, identity: dict, d: Path | None, *, dummies: bool = True) -> dict:
    wk = am.weekday_shift(inp)
    inp = {**inp, "floor_mask": am.gap_matrix(inp) < am.GAP_FLOOR}
    done = {}
    for cell in todo:
        if d is not None and (got := am.read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        inp_t = am.inputs_for_T(inp, cell["T"])
        bk = am.bank(cell["T"] - am.K)
        rs = [replicate(inp_t, cell, s, wk, bk, dummies=dummies) for s in range(SEED0, SEED0 + reps)]
        res = {**summarize(rs, cell), "seconds": round(time.time() - c0, 1)}
        if d is not None:
            am.write_part(d, cell, res, identity, reps)
        done[cell["key"]] = res
        print(f"{cell['key']}: {res['seconds']} с", flush=True)
    return done


def load_calib() -> dict:
    if not CALIB.is_file():
        raise SystemExit(f"нет {CALIB}: сначала этап calib")
    return json.loads(CALIB.read_text(encoding="utf-8"))


def cmd_guard() -> int:
    import relevance_v0 as rv
    ref = json.loads(REF.read_text(encoding="utf-8"))["cells"]
    by = {c["key"]: c for c in am.cells()}
    got = run_cells(am.real_inputs(), [{**by[k], "mapping": "A"} for k in GUARD_CELLS], REPS, rv.run_identity(), None, dummies=False)
    bad = guard_mismatches(got, ref)
    w_bad = mapping_w_mismatches()
    print(json.dumps({"guard": GUARD_CELLS, "mismatches": bad, "mapping_w": w_bad}))
    sd.verified("dummies guard", [f"расхождение {b}" for b in bad] + w_bad)
    return 1 if bad or w_bad else 0


def cmd_calib() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = calibrate(am.real_inputs())
    tmp = CALIB.with_name("calib_tmp.json")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    tmp.replace(CALIB)
    sd.verified("dummies calib", [] if CALIB.is_file() else [f"нет {CALIB}"])
    return 0


def cmd_run(part: str, stage: int) -> int:
    import relevance_v0 as rv
    k, n = (int(x) for x in part.split("/"))
    identity = rv.run_identity()
    if not identity.get("code_clean"):
        raise SystemExit("код не закоммичен — сетка запускается чистым коммитом")
    run_cells(am.real_inputs(), am.part_of(cells_of_stage(cells(load_calib()), stage), k, n), REPS, identity, OUT_DIR)
    sd.verified(f"dummies stage {stage} part {part}", [])
    return 0


def cmd_merge(stage: int) -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    calib = load_calib()
    if stage == 3:
        return cmd_merge3(identity, calib)
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in cells(calib) if stage_of(c) <= stage}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    r1 = rule1(res)
    inf = r1["chosen"]
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "stages_merged": stage, "cells_total": len(res),
           "calib": calib, "rule1": r1, "null_table": null_table(res), "gate": gate_table(res, inf), "upper_below_lower": upper_below_lower(res, inf),
           "tost": am.tost_table(res), "tost_measured": tost_measured(res, inf), "mde_80": am.mde_table(res), "type": type_table(res, calib, inf),
           "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res}
    rv.write_summary(out, SUMMARY)
    print(json.dumps({"rule1": r1["chosen"], "max_size": r1.get("max_size"), "cells": len(res)}))
    sd.verified(f"dummies merge stage {stage}", [])
    return 0


def cmd_merge3(identity: dict, calib: dict) -> int:
    """Rstar отображения W: своя сводка; коммит другой, поэтому ячейки первых двух прогонов здесь не читаются."""
    import relevance_v0 as rv
    todo = cells_of_stage(cells(calib), 3)
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in todo}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {miss}")
    st = star_effects(calib["scenarios"]["model_cv_W"]["lambda"])
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res), "gates": "nothing",
           "effects": st, "attenuated": attenuated_table(calib), "dgp_clip_share": {s: dgp_clip_share(st["A1"], st["B2"], st["G"], s) for s in SHAPES},
           "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res}
    rv.write_summary(out, SUMMARY_3)
    print(json.dumps({"cells": len(res), "chain_L1": res["Rstar_L1_model_cv_W"]["rates"]["main/HC3"]["chain"]}))
    sd.verified("dummies merge stage 3", [])
    return 0


def cmd_item7() -> int:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "dev"))
    import agreement_model_check as amc
    import parquet_io as pio
    import sentiment_run as sr
    z = np.load(am.POOLS)
    cv = tuple(z[f"model_cv_{k}"] for k in ("layer", "lang", "y", "s"))
    ch = tuple(z[f"model_check_{k}"] for k in ("layer", "lang", "y", "s"))
    pv = pio.read_parquet(PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet", columns=["doc_id", "p_on_topic"]).set_index("doc_id")["p_on_topic"]
    _, docs, _, _, _ = sr.build_data()
    ids = docs["doc_id_v3"].astype(str).tolist()
    src, wt = docs["label_source"].astype(str).to_numpy(), docs["design_weight"].astype(float).to_numpy()
    f, cids, _ = amc.population()
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    b_ids = [d for d, k in zip(cids, both) if k]
    if len(b_ids) != len(ch[0]) or len(ids) != len(cv[0]):
        raise SystemExit("документы не совпадают с пулами")
    rows = {"model_cv": pool_table(*cv), "model_check": pool_table(*ch)}
    ul = {}
    for i, lay_name in enumerate(t.LAYER_ORDER):
        for lab in am.t_labels():
            ul[f"{lay_name}|{lab}"] = {"model_cv": unpooled(cv[3], cv[0] == i, cv[2] == lab, seed=7), "model_check": unpooled(ch[3], ch[0] == i, ch[2] == lab, seed=7)}
    slopes = {lay_name: {sc: slope_from_labels(ul[f"{lay_name}|1"][sc]["mean"] or 0.0, ul[f"{lay_name}|-1"][sc]["mean"] or 0.0) if ul[f"{lay_name}|-1"][sc]["mean"] is not None else None
                         for sc in ("model_cv", "model_check")} for lay_name in t.LAYER_ORDER}
    m_cv, m_ch = cv[0] == 2, ch[0] == 2
    p_cv, p_ch = pv.loc[ids].to_numpy(dtype=float), pv.loc[b_ids].to_numpy(dtype=float)
    plus_cv, plus_ch = cv[2] == 1, ch[2] == 1
    rng = np.random.default_rng(11)
    a, b = cv[3][m_cv & plus_cv], ch[3][m_ch & plus_ch]
    diff = np.array([b[rng.integers(0, len(b), len(b))].mean() - a[rng.integers(0, len(a), len(a))].mean() for _ in range(BOOT_B)])
    scores = pio.read_parquet(FINAL_SCORES, columns=["doc_id", "S"]).set_index("doc_id").loc[cids, "S"].to_numpy(dtype=float)
    mass = (f["layer"] == "mass").to_numpy()
    o_sent, o_econ = f["o_sent"].to_numpy(), (f["o_rel"] == "economic").to_numpy()
    w_mask = src == "wave2"
    mass_plus = {
        "language": {lang: {"model_cv": unpooled(cv[3], m_cv & (cv[1] == lang), plus_cv, seed=7), "model_check": unpooled(ch[3], m_ch & (ch[1] == lang), plus_ch, seed=7)}
                     for lang in ("ru", "kz")},
        "p_ge_0.5": {"model_cv": unpooled(cv[3], m_cv & (p_cv >= 0.5), plus_cv, seed=7), "model_check": unpooled(ch[3], m_ch & (p_ch >= 0.5), plus_ch, seed=7)},
        "oof_by_source": {g: unpooled(cv[3], m_cv & (src == g), plus_cv, seed=7) for g in ("gold", "wave2")},
        "oof_W_weighted": unpooled(cv[3], m_cv & w_mask, plus_cv, seed=7, w=wt),
        "oof_W_weighted_p_ge_0.5": unpooled(cv[3], m_cv & w_mask & (p_cv >= 0.5), plus_cv, seed=7, w=wt),
        "check_owner_labels_168": unpooled(ch[3], m_ch, o_sent[both] == 1, seed=7),
        "check_owner_labels_all_economic": unpooled(scores, mass & o_econ, o_sent == 1, seed=7),
        "check_second_also_plus_of_owner_plus": int(((o_sent[both] == 1) & m_ch & plus_ch).sum()),
        "difference_check_minus_oof": {"mean": float(b.mean() - a.mean()), "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]},
    }
    oof = json.loads(OOF_JSON.read_text(encoding="utf-8"))
    final = json.loads(FINAL_JSON.read_text(encoding="utf-8"))
    out = {"documents": {"model_cv": int(len(cv[0])), "model_check": int(len(ch[0])), "by_layer_cv": np.bincount(cv[0], minlength=3).tolist(), "by_layer_check": np.bincount(ch[0], minlength=3).tolist()},
           "min_count": am.MIN_COUNT, "min_show": MIN_SHOW, "boot": BOOT_B, "pool_table": rows, "unpooled": ul, "slope_from_labels": slopes, "mass_plus_one": mass_plus,
           "temperature": {"folds": oof["temperatures"], "final": final["temperature"]}, "fold_models_saved": False}
    ITEM7.parent.mkdir(parents=True, exist_ok=True)
    ITEM7.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"mass_plus_one": ul["mass|1"], "difference": mass_plus["difference_check_minus_oof"]}))
    sd.verified("dummies item7", [] if ITEM7.is_file() else [f"нет {ITEM7}"])
    return 0


def cmd_smoke(reps: int) -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    calib = load_calib()
    all_cells = cells(calib)
    by = {c["key"]: c for c in all_cells}
    picks = {"base": "N2_L1_base", "ar": "N2_L1_ar05", "model": "N2_L1_model_cv", "gov": "N2_L1_gov_m4", "channel": "N2_L1_channel", "labels": "N2_L1_labels",
             "up": "N2_L1_model_cv_up", "T122": "T122_N0_L1", "T122m": "T122_N0_L1_model_cv_up", "T396": "T396_N0_L1", "T396m": "T396_N0_L1_model_cv_up",
             "T547": "T547_N0_L1", "T547m": "T547_N0_L1_model_cv_up"}
    got = run_cells(am.real_inputs(), [by[k] for k in picks.values()], reps, identity, None)
    rate = {n: got[k]["seconds"] / reps for n, k in picks.items()}

    def kind(c: dict) -> str:
        sc, T_ = c["scenario"], c["T"]
        pool = sc in MODES
        if T_ != BASE_T:
            return f"T{T_}" + ("m" if pool else "")
        if sc in am.AR_RHOS:
            return "ar"
        if sc in am.GOV_M:
            return "gov"
        if sc == "channel":
            return "channel"
        if sc == "labels":
            return "labels"
        if sc.endswith("_up"):
            return "up"
        return "model" if pool else "base"

    total = sum(rate[kind(c)] * REPS for c in all_cells)
    print(json.dumps({"seconds_per_replication": {k: round(v, 4) for k, v in rate.items()}, "cells": len(all_cells), "process_hours_total": round(total / 3600, 2)}))
    sd.verified("dummies smoke", [])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Сетка основного теста с дамми")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("guard")
    sub.add_parser("calib")
    a = sub.add_parser("run")
    a.add_argument("--part", required=True)
    a.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    a = sub.add_parser("merge")
    a.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    sub.add_parser("item7")
    a = sub.add_parser("smoke")
    a.add_argument("--reps", type=int, default=100)
    args = p.parse_args(argv)
    if args.cmd == "guard":
        return cmd_guard()
    if args.cmd == "calib":
        return cmd_calib()
    if args.cmd == "run":
        return cmd_run(args.part, args.stage)
    if args.cmd == "merge":
        return cmd_merge(args.stage)
    if args.cmd == "item7":
        return cmd_item7()
    return cmd_smoke(args.reps)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
