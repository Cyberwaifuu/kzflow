# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import relevance_cv as rcv  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    """Текст исключения или None. / Ерекшелік мәтіні немесе None."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _rr():
    import relevance_report as rr
    return rr


def evaluate_stub(thr: float, p: float) -> dict:
    """Минимальная запись evaluate() с нужными полями."""
    return {"thresholds_by_fold": {0: thr, 1: thr + 0.01},
            "unweighted": {"macro_f1": 0.7, "macro_f1_ci": [0.6, 0.8], "precision_on": p,
                           "precision_on_ci": [p - 0.05, p + 0.05], "recall_on": 0.9, "recall_on_ci": [0.85, 0.95],
                           "ap": 0.8},
            "precision_on_by_fold": {0: p - 0.02, 1: p + 0.02}, "macro_f1_at_0.5": 0.75,
            "frame_G": {"precision_on": p, "precision_on_ci": [p - 0.1, p + 0.1], "recall_on": 0.9},
            "frame_R": {"flagged_share": 0.2, "flagged_share_ci": [0.1, 0.3], "fp_share": 0.1, "fp_share_ci": [0.05, 0.2]},
            "k_of_K": [15, 19], "k_of_K_conf3": [10, 11], "recall_sample_offtopic_flagged": [12, 101],
            "v5_sample": {"share_mean": 0.3, "share_min": 0.25, "share_max": 0.35, "share_by_cell": {"mass|kw": 0.5}},
            "calibration": {"brier_raw": 0.15, "brier_platt": 0.12, "ece_raw": 0.1, "ece_platt": 0.03,
                            "reliability_raw": [], "reliability_platt": []}}


def g1_render() -> None:
    print("\n[G1] render: блоки из сводок и констант кода")
    rr = _rr()
    d = case_dir("g1")
    text = ("Recall target <!-- gen:const.recall_target -->old<!-- /gen --> inline.\n\n"
            "<!-- gen:c1.labels -->\nстарое\n<!-- /gen -->\n")
    out = rr.render(text, rr.Summaries(d))
    check(f"<!-- gen:const.recall_target -->{rcv.RECALL_TARGET:.2f}<!-- /gen -->" in out,
          f"константа из кода: {rcv.RECALL_TARGET:.2f}")
    check("pending" in out.split("<!-- gen:c1.labels -->")[1] and "старое" not in out,
          "нет сводки → явное pending, старый текст заменён")
    check(raises(rr.render, "<!-- gen:no.such.block -->x<!-- /gen -->", rr.Summaries(d)) is not None,
          "неизвестный блок → ошибка")


def g2_typed_numbers() -> None:
    print("\n[G2] typed_numbers: числа в прозе вне блоков")
    rr = _rr()
    clean = ("# Report 2026-10-02, commit 2bccd3b\n\n"
             "See §C1.5 and checkpoint 2 (a checkpoint-1 draft); items 1–5 done, п. 7 too.\n\n"
             "1. first item\n2. second\n\n"
             "Run `venv\\Scripts\\python scripts\\x.py --n-docs` now on `tgcomment_@qumash_kz:2739837`.\n\n"
             "```powershell\nfoo 123\n```\n\n"
             "Value <!-- gen:const.recall_target -->0.90<!-- /gen --> from code.\n"
             "M1, M3 e5-small, v5, Frame G, C1.5, R.6 are names.\n")
    found = rr.typed_numbers(clean)
    check(found == [], f"даты, хэш, §, checkpoint, items, п., списки, код, блоки, имена → чисто {found}")
    dirty = clean + "\nThe precision was 0.62 and 19 documents.\n"
    found = rr.typed_numbers(dirty)
    check([t for _, t, _ in found] == ["0.62", "19"], f"отрицательный контроль: набранные числа пойманы {found}")


def g3_check() -> None:
    print("\n[G3] check: устаревший блок и набранное число — ошибки")
    rr = _rr()
    d = case_dir("g3")
    s = rr.Summaries(d)
    fresh = rr.render("Target <!-- gen:const.recall_target -->x<!-- /gen -->.\n", s)
    check(rr.check(fresh, s) == [], "свежий отчёт без чисел в прозе — чист")
    stale = fresh.replace(f"{rcv.RECALL_TARGET:.2f}", "0.95")
    problems = rr.check(stale, s)
    check(any("устарел" in p for p in problems), f"устаревший блок пойман {problems}")
    typed = fresh + "\nWe found 42 errors.\n"
    check(any("42" in p for p in rr.check(typed, s)), "набранное число поймано")


def g4_tables() -> None:
    print("\n[G4] Таблицы из синтетических сводок")
    rr = _rr()
    d = case_dir("g4")
    c1 = {"folds": {"merges": {"on|recall|mass": "on|gold|mass"},
                    "cell_sizes": {"on|gold|mass": 85, "on|recall|government": 5},
                    "cell_sizes_before_merge": {"on|gold|mass": 82, "on|recall|mass": 3, "on|recall|government": 5},
                    "merged_docs": {"on|recall|mass": [{"doc_id_v3": "a", "language": "ru", "label_topic": "[]"},
                                                       {"doc_id_v3": "b", "language": "ru", "label_topic": "[]"},
                                                       {"doc_id_v3": "c", "language": "kz", "label_topic": "[]"}]},
                    "table": [], "group_violations": []}}
    (d / "checkpoint1_summary.json").write_text(json.dumps(c1), encoding="utf-8")
    s = rr.Summaries(d)
    merge = rr.RENDERERS["c1.fold_merge"](s)
    check("on\\|recall\\|mass" in merge and "| 3 |" in merge and "| 82 |" in merge and "| 85 |" in merge
          and "`a`" in merge and "`c`" in merge,
          "слияние: 3 → 82 + 3 = 85, документы из сводки")
    cv = {"configs": {"m1|kw=self": {"variants": {"mean": evaluate_stub(0.25, 0.5), "ru": evaluate_stub(0.26, 0.51)},
                                     "final_threshold_all_620": {"mean": 0.24, "ru": 0.24, "unit": 0.25},
                                     "v5_hours_estimate": 0.1}}}
    (d / "cv_m1.json").write_text(json.dumps(cv), encoding="utf-8")
    acc = rr.RENDERERS["c2.results_accuracy"](rr.Summaries(d))
    rows = [ln for ln in acc.splitlines() if ln.startswith("| M1")]
    check(len(rows) == 2 and all("0.25–0.26" in r or "0.26–0.27" in r for r in rows),
          f"строка на конфигурацию × вариант, порог в строке: {len(rows)}")
    check("0.500 [0.450, 0.550]" in acc, "precision с CI из сводки")


# G5: синтетический полный прогон (M1, M3 e5-small a/b/c, M2, selection, encode)
PREC = {"m1|kw=self+parent": 0.62, "m1|kw=self": 0.63, "m1|kw=none": 0.45,
        "m2|kw=self+parent": 0.53, "m2|kw=self": 0.56,
        **{f"m3|e5-small|long={lg}|kw={kw}": round(base + d, 2)
           for lg, base in (("a", 0.60), ("b", 0.61), ("c", 0.65))
           for kw, d in (("self+parent", 0.0), ("self", 0.01), ("none", -0.01))}}
GUARD = {"m1|kw=self+parent": ((9, 19), (11, 101), 0.08), "m1|kw=self": ((11, 19), (23, 101), 0.21),
         "m1|kw=none": ((14, 19), (59, 101), 0.45)}


def full_eval(label: str) -> dict:
    """Запись evaluate() со всеми полями checkpoint 2; precision - из PREC."""
    p = PREC[label]
    kk, off, fp = GUARD.get(label, ((17, 19), (25, 101), 0.17))
    e = evaluate_stub(0.05, p)
    e["unweighted"]["confusion"] = {"tp": 200, "fp": 100, "fn": 20, "tn": 300}
    e["frame_G"].update({"recall_on": 0.92, "recall_on_ci": [0.85, 0.97]})
    e["frame_R"].update({"precision_on": 0.4, "precision_on_ci": [0.2, 0.6], "recall_on": 0.95,
                         "recall_on_ci": [0.8, 1.0], "fp_share": fp, "fp_share_ci": [round(fp - 0.05, 2), fp + 0.05]})
    e["k_of_K"], e["recall_sample_offtopic_flagged"] = list(kk), list(off)
    metric = {"macro_f1": 0.7, "ap": 0.7}
    e["by_layer"] = {"mass": {"n": 315, "n_on": 85, "precision_on": round(p - 0.1, 4), "recall_on": 0.87, **metric}}
    e["by_lang_v5"] = {"kz": {"n": 139, "n_on": 51, "precision_on": round(p - 0.05, 4), "recall_on": 0.84, **metric}}
    e["by_source"] = {"recall": {"n": 120, "n_on": 19, "precision_on": 0.4, "recall_on": 0.89, **metric}}
    e["calibration"]["reliability_raw"] = [{"bin": "0.0-0.1", "n": 300, "mean_pred": 0.01, "observed": 0.09}]
    e["calibration"]["reliability_platt"] = [{"bin": "0.0-0.1", "n": 180, "mean_pred": 0.04, "observed": 0.05},
                                             {"bin": "0.9-1.0", "n": 60, "mean_pred": 0.95, "observed": 0.92}]
    return e


HALVES = {"docs": 25, "mean_kz": 0.73, "mean_ru": 0.74, "mean_diff_kz_minus_ru": -0.006, "kz_gt_ru": 9,
          "max_abs_diff": 0.62, "mean_diff_on": -0.009, "mean_diff_off": 0.004}


def cv_summary(labels: list[str], hours) -> dict:
    return {"configs": {lab: {"variants": {v: full_eval(lab) for v in ("mean", "ru")},
                              "final_threshold_all_620": {"mean": 0.05, "ru": 0.05, "unit": 0.05},
                              "v5_hours_estimate": hours(lab), "parallel_halves": dict(HALVES)}
                        for lab in labels}}


def encode_summary() -> dict:
    """Время по блокам: первый блок (размеченные) медленный; веса ячеек v5 = 1000."""
    blk = lambda u, t, s, i=None: {"units": u, "inputs": i or u, "tokens": t, "seconds": s}  # noqa: E731
    return {"v5_sample": {"units_by_cell": {"blogger|kw": 40, "mass|kw": 100},
                          "v5_units_by_cell": {"blogger|kw": 40000, "mass|kw": 100000}},
            "v5_estimate": {"hours": {"a": 2.66, "b": 3.33, "c": 3.11}},
            "variants": {
                "a": {"timing": {"labelled": {"labelled|short": blk(50, 5000, 10.0)},
                                 "v5sample": {"blogger|kw|short": blk(30, 3000, 3.0), "blogger|kw|long": blk(10, 2560, 2.56),
                                              "mass|kw|short": blk(100, 2000, 4.0)}}},
                "b": {"timing": {"labelled": {"labelled|long": blk(10, 4000, 5.0)},
                                 "v5sample": {"blogger|kw|long": blk(10, 4000, 5.0)}}},
                "c": {"timing": {"labelled": {"labelled|long": blk(10, 4200, 4.2, 20)},
                                 "v5sample": {"blogger|kw|long": blk(10, 4200, 4.2, 20)}}}}}


def selection_summary(selected: str = "m1|kw=self|par=ru") -> dict:
    """Кандидаты: M1, M3 e5-small long=c (выбор правила), M2; порядок перемешан."""
    m3 = [f"m3|e5-small|long=c|kw={k}" for k in ("self+parent", "self", "none")]
    labels = ["m1|kw=self+parent", "m1|kw=self", "m1|kw=none", *m3, "m2|kw=self+parent", "m2|kw=self"]
    cost = lambda lab: 0.1 if lab.startswith("m1") else 0.23 if lab.startswith("m2") else 3.11  # noqa: E731
    cands = [{"label": f"{lab}|par={v}", "precision_on": PREC[lab], "recall_on": 0.9, "macro_f1": 0.7,
              "k_of_K": [17, 19], "frame_R_fp_share": 0.17, "cost_hours": cost(lab),
              "n_keyword_features": {"self+parent": 2, "self": 1, "none": 0}[lab.rsplit("=", 1)[1]], "variant": v}
             for lab in labels for v in ("mean", "ru")]
    pool = ["m3|e5-small|long=c|kw=self|par=mean", "m1|kw=self|par=ru", "m1|kw=self|par=mean",
            "m1|kw=self+parent|par=ru"]
    return {"candidates": cands, "winner_by_precision": "m3|e5-small|long=c|kw=self|par=ru",
            "indistinguishable": pool, "indistinguishable_ci": {lab: [-0.01, 0.05] for lab in pool},
            "selected": selected, "guard_flags": [], "candidates_n": len(cands), "B": 1000,
            "low_score_analysis": {"m3|e5-small|long=c|kw=self|par=ru": {
                "cutoff": 0.107, "n_on": 233, "n_below": 30, "below": [], "quantiles": {"0": 0.0},
                "histogram": {"edges": [0.0, 0.5, 1.0], "on_topic": [1, 2], "off_topic": [3, 4]},
                "by_fold": {"0": {"threshold": 0.02, "on_topic": 47, "on_below_cutoff": 5, "on_below_own_threshold": 4}},
                "below_by_layer": {"mass": 15}, "below_by_source": {"gold": 28},
                "below_by_lang_v5": {"kz": 11, "ru": 16}}}}


def write_world(d: Path, *, selection: bool = True) -> None:
    hours = lambda lab: 0.1 if lab.startswith("m1") else 0.23  # noqa: E731
    m3 = [lab for lab in PREC if lab.startswith("m3")]
    m3_hours = lambda lab: {"a": 2.66, "b": 3.33, "c": 3.11}[lab.split("long=")[1][0]]  # noqa: E731
    files = {"cv_m1": cv_summary([lab for lab in PREC if lab.startswith("m1")], hours),
             "cv_m2": cv_summary([lab for lab in PREC if lab.startswith("m2")], hours),
             "cv_m3_e5-small": {**cv_summary(m3, m3_hours), "long_texts": {"rule": {
                 "lower_bounds": {"b": 0.01, "c": 0.02}, "fits_memory": {"b": True, "c": True}, "choice": "c"}}},
             "encode_e5-small": encode_summary()}
    if selection:
        files["selection"] = selection_summary()
    for name, obj in files.items():
        (d / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")


def _row(text: str, start: str) -> str:
    return next((ln for ln in text.splitlines() if ln.startswith(start)), "")


def _u(text: str) -> str:
    """Метки конфигураций в ячейках экранированы (\\|) - сравниваем без экранирования."""
    return text.replace("\\|", "|")


def g5_checkpoint2() -> None:
    print("\n[G5] Полный checkpoint 2: блоки из синтетических сводок")
    rr = _rr()
    d = case_dir("g5")
    write_world(d)
    s = rr.Summaries(d)

    guards = rr.RENDERERS["c2.results_guards"](s)
    has_p = lambda t: "| 0.630 | 0.900 | 11/19 |" in _row(t, "| M1 kw=self ru")  # noqa: E731
    check(has_p(guards), "guards: precision и recall стоят рядом с k/K в строке конфигурации")
    check(not has_p(guards.replace("0.630", "0.500")), "отр. контроль: другая precision не проходит проверку")

    frames = rr.RENDERERS["c2.results_frames"](s)
    only_cands = lambda t: ("M3 e5-small (c) kw=self ru" in t and "(a)" not in t and "(b)" not in t)  # noqa: E731
    check(only_cands(frames), "рамки: только кандидаты отбора (M3 — вариант длинных текстов по правилу)")
    row = _row(frames, "| M3 e5-small (c) kw=self ru")
    check("0.400 [0.200, 0.600]" in row and "0.920 [0.850, 0.970]" in row and "0.950 [0.800, 1.000]" in row,
          "рамки: Frame G recall, Frame R precision и recall с CI из сводки")
    orig = rr._candidate_labels
    rr._candidate_labels = lambda summaries: None
    try:
        check(not only_cands(rr.RENDERERS["c2.results_frames"](s)),
              "отр. контроль: без фильтра кандидатов в таблицу попадают (a) и (b)")
    finally:
        rr._candidate_labels = orig

    conf = rr.RENDERERS["c2.confusion_calibration"](s)
    check("| 200 | 100 | 20 | 300 |" in conf and "0.150 → 0.120" in conf, "confusion и Brier до/после Platt")

    best = lambda t: all(lab in t for lab in ("m1|kw=self|par=ru", "m3|e5-small|long=c|kw=self|par=ru",  # noqa: E731
                                              "m2|kw=self|par=ru"))
    rel = _u(rr.RENDERERS["c2.reliability"](s))
    check(best(rel) and "m1|kw=self+parent|par=ru" not in rel, "надёжность: лучший кандидат семьи по precision")
    check("0.050 (180)" in rel and "—" in _row(rel, "| M1 | `m1|kw=self|par=ru` | raw"),
          "надёжность: наблюдаемая доля (n) по корзине; пустая корзина — «—»")
    orig = rr._family_best

    def first_in_list(sel):
        out = {}
        for c in sel["candidates"]:
            out.setdefault(rr._family(c["label"]), c)
        return out
    rr._family_best = first_in_list
    try:
        check(not best(_u(rr.RENDERERS["c2.reliability"](s))), "отр. контроль: «первый в списке» выбирает не того")
    finally:
        rr._family_best = orig

    fam = rr.RENDERERS["c2.breakdowns_families"](s)
    mass = _row(fam, "| layer | mass")
    check("0.530 / 0.870" in mass and "0.560 / 0.870" in mass and "0.460 / 0.870" in mass,
          "разрезы по семьям: precision / recall лучшего кандидата каждой семьи")

    halves = rr.RENDERERS["c2.parallel_halves"](s)
    n_rows = len([ln for ln in halves.splitlines() if ln.startswith("| M")])
    check(n_rows == 8 and "-0.006" in halves, f"половины parallel: строка на конфигурацию-кандидата ({n_rows})")

    abl = rr.RENDERERS["c2.ablation"](s)
    none_row = _row(abl, "| M1 kw=none")
    check("-0.170" in none_row and "+0.370" in none_row and "59/101" in none_row and "14/19" in none_row,
          "абляция: Δprecision и ΔFP к self+parent рядом с k/K и ложными")
    check("| ref |" in _row(abl, "| M1 kw=self+parent"), "абляция: self+parent — опорная строка")

    exp = {"a": (1000 * (3000 / 750 + 2560 / 750) + 1000 * (2000 / 750)) / 3600,
           "b": (1000 * (3000 / 750 + 4000 / 800) + 1000 * (2000 / 750)) / 3600,
           "c": (1000 * (3000 / 750 + 4200 / 1000) + 1000 * (2000 / 750)) / 3600}
    got = rr.steady_v5_hours(encode_summary())
    check(all(abs(got[v] - exp[v]) < 1e-9 for v in exp), f"часы по медианной пропускной способности = арифметика {got}")
    cost = rr.RENDERERS["c2.cost"](s)
    row_a = _row(cost, "| e5-small | a")
    check("2.66" in row_a and f"{exp['a']:.2f}" in row_a and "| 500 |" in row_a,
          "стоимость: записанные часы, часы по медиане, пропускная способность первого блока")
    check("unchanged" in cost and "**changes**" not in cost and "`m1|kw=self|par=ru`" in cost,
          "стоимость: выбор длинных текстов и отбор не меняются")
    orig = rr.steady_v5_hours
    try:
        rr.steady_v5_hours = lambda enc: {"a": 2.8, "b": 0.01, "c": 3.0}
        flip = rr.RENDERERS["c2.cost"](s)
        check("**changes**" in flip and "re-run" in flip, "отр. контроль: дешёвый (b) меняет выбор длинных текстов")
        rr.steady_v5_hours = lambda enc: {"a": 2.8, "b": 9.0, "c": 0.01}
        flip = rr.RENDERERS["c2.cost"](s)
        check("**changes**" in flip and "`m3|e5-small|long=c|kw=self|par=ru`" in flip,
              "отр. контроль: дешёвый M3 меняет отбор")
    finally:
        rr.steady_v5_hours = orig

    prop = _u(rr.RENDERERS["c2.proposal"](s))
    head = prop.splitlines()[0]
    check(all(t in head for t in ("selected", "winner by precision", "no keyword evidence")),
          "предложение: выбранная, победитель, выбранная без ключевых признаков")
    check("0.630 [0.580, 0.680]" in _row(prop, "| precision") and "`m1|kw=none|par=ru`" in prop,
          "предложение: precision с CI и метка варианта без ключей")
    sel2 = selection_summary("m1|kw=none|par=ru")
    (d / "selection.json").write_text(json.dumps(sel2), encoding="utf-8")
    prop2 = rr.RENDERERS["c2.proposal"](rr.Summaries(d))
    check("no keyword evidence" not in prop2.splitlines()[0], "выбрана без ключей → третьей колонки нет")
    (d / "selection.json").write_text(json.dumps(selection_summary()), encoding="utf-8")

    low = rr.RENDERERS["c2.low_scores"](rr.Summaries(d))
    check("kz 11, ru 16" in low, "низкие баллы: разрез по языку v5")


REGION_NAMES = ("source gold", "source recall", "Frame G", "Frame R")


def diagnostics_summary(keyword_flag: bool = True) -> dict:
    """Сводка relevance_diagnostics: группы калибровки, флаги, выборка v5 против фильтра."""
    def grp(name, scope, weighted, citl, ci):
        return {"name": name, "scope": scope, "weighted": weighted,
                "selected": {"n": 100, "n_on": 40, "mean_p": 0.4, "observed": round(0.4 - citl, 4), "citl": citl,
                             "citl_ci": ci, "brier": 0.13, "ece": 0.03},
                "no_keywords": {"n": 100, "n_on": 40, "mean_p": 0.42, "observed": round(0.4 - citl, 4),
                                "citl": round(citl + 0.02, 4), "citl_ci": [ci[0] + 0.02, ci[1] + 0.02],
                                "brier": 0.14, "ece": 0.04},
                "abs_citl_diff": 0.02, "abs_citl_diff_ci": [0.01, 0.03] if not keyword_flag else [-0.01, 0.03]}
    groups = [grp("source gold", "region", False, -0.018, [-0.049, 0.014]),
              grp("source recall", "region", False, 0.07, [0.021, 0.12]),
              grp("Frame G", "region", True, -0.019, [-0.1, 0.056]), grp("Frame R", "region", True, 0.064, [0.009, 0.123]),
              grp("Frame G | government", "layer_judged", True, -0.017, [-0.124, 0.087]),
              grp("Frame R | mass", "layer_descriptive", True, 0.062, [-0.014, 0.144])]
    status = "not shown better" if keyword_flag else "better"
    cell = lambda n, gate, share: {"v5_docs": n, "gate_share": gate, "share_above": share,  # noqa: E731
                                   "share_above_ci": [share - 0.03, share + 0.03], "share_min": share - 0.02,
                                   "share_max": share + 0.02, "v5_docs_above": share * n}
    cells = {"blogger|kw": cell(16869, 1.0, 0.721), "blogger|nokw": cell(27315, 0.0, 0.338)}
    lay = {"v5_docs": 44184, "gate_share": 16869 / 44184, "share_above": 0.484, "share_above_ci": [0.45, 0.52],
           "v5_docs_above": 21385.0}
    return {"run_identity": {"git_commit": "869d25e" + "0" * 33, "git_dirty": False, "code_clean": False},
            "input_commit": "bc9b88a" + "0" * 33,
            "cross_checks": {"brier_platt": [0.1256, 0.1256], "ece_platt": [0.0252, 0.0252],
                             "share_by_cell_max_abs_diff": 0.0},
            "calibration_groups": groups,
            "verdicts": {"keyword_regions": [{"group": g, "status": status,
                                              "selected_citl_material": g in ("source recall", "Frame R")}
                                             for g in REGION_NAMES],
                         "keyword_flag": keyword_flag, "selected_material_regions": ["source recall", "Frame R"],
                         "layer_material": [], "layer_flag": False, "descriptive_material": []},
            "v5_gate": {"variant": "ru", "cells": cells, "layers": {"blogger": lay}, "total": dict(lay)}}


def g6_diagnostics() -> None:
    print("\n[G6] Диагностика перед скорингом: калибровка по регионам и слоям, выборка v5 против фильтра")
    rr = _rr()
    d = case_dir("g6")
    write_world(d)
    (d / "diagnostics.json").write_text(json.dumps(diagnostics_summary()), encoding="utf-8")
    s = rr.Summaries(d)
    cal = _u(rr.RENDERERS["c2.calibration_regions"](s))
    row_g = _row(cal, "| Frame G | government")
    check("-0.017 [-0.124, +0.087]" in row_g and "| no |" in row_g, "калибровка: CITL с CI по слою Frame G, CI содержит 0 → «no»")
    check("**yes**" in _row(cal, "| source recall | region"), "калибровка: CI CITL не содержит 0 → **yes**")
    check("code clean: **no**" in cal and "`bc9b88a`" in cal and "`869d25e`" in cal,
          "калибровка: коммит входов и коммит диагностики, грязный код виден")
    flag_line = next((ln for ln in cal.splitlines() if ln.startswith("Keyword flag")), "")
    check("**raised**" in flag_line.split("Layer flag")[0] and "Layer flag: not raised" in flag_line,
          "флаг ключевых признаков поднят, флаг слоя — нет")
    (d / "diagnostics.json").write_text(json.dumps(diagnostics_summary(keyword_flag=False)), encoding="utf-8")
    cal2 = rr.RENDERERS["c2.calibration_regions"](rr.Summaries(d))
    flag2 = next((ln for ln in cal2.splitlines() if ln.startswith("Keyword flag")), "")
    check(flag2 != "" and "**raised**" not in flag2.split("Layer flag")[0] and "| better |" in cal2,
          "отр. контроль: флаг не поднят → «not raised», статус better")
    gate = rr.RENDERERS["c2.v5_gate"](s)
    check("| blogger | passed | 16,869 | 1.000 | 0.721 [0.691, 0.751] | 0.701–0.741 | 12,163 |" in gate,
          "выборка v5: ячейка, доля фильтра, доля выше порога с CI и размахом, документы v5")
    check("| **blogger** | all | 44,184 | 0.382 | 0.484 [0.450, 0.520] | — | 21,385 |" in gate
          and "| **all** | all |" in gate, "выборка v5: строка слоя и итог с CI")
    check("Σ" not in gate and "mean p" not in gate, "суммы и средние p_on_topic v0 не выводятся (решение владельца)")
    prop = rr.RENDERERS["c2.proposal"](s)
    check("0.400 [0.200, 0.600]" in _row(prop, "| Frame R precision") and _row(prop, "| Frame G precision") != "",
          "предложение: Frame R и Frame G precision с CI")
    ident = rr.RENDERERS["c2.identity"](s)
    check("| `diagnostics.json` | `869d25e` | no | **no** |" in ident, "идентичность: строка диагностики")


def scoring_summaries(d: Path, *, smoke: bool) -> None:
    """Сводки train / score / finalize / verify (для smoke - без проверки долей)."""
    ident = {"git_commit": "fedcba9" + "0" * 33, "git_dirty": False, "code_clean": True}
    out = d / "score_smoke" if smoke else d
    out.mkdir(parents=True, exist_ok=True)
    ret = {"docs": 1000, "gate_kept": 400, "gate_share": 0.4, "classifier_kept": 450, "classifier_share": 0.45,
           "rejected_entering": 150, "rejected_entering_share": 0.25, "passed_dropping": 100, "passed_dropping_share": 0.25}
    checks = [{"name": "rows", "ok": True, "detail": {"scored": 100, "v5": 100}}]
    if not smoke:
        checks.append({"name": "share_above:blogger", "ok": False, "detail": {"share": 0.5, "ci": [0.4, 0.45]}})
    files = {
        "final_model": {"run_identity": ident, "threshold_raw": 0.0505, "threshold_p_on_topic": 0.2111, "platt": [1.1, 0.2],
                        "encoder": "e5-small", "revision": "614241f6" + "0" * 32, "long_variant": "b",
                        "parallel_variant": "ru", "keyword_set": "self+parent", "model_sha256": "ab" * 32,
                        "checks": {"threshold_vs_cv_summary": [0.0505, 0.0505, 0.0], "head_vs_sklearn_max_abs_diff": 1e-16,
                                   "embeddings_vs_cv_cache_max_abs_diff": 0.0},
                        "timing": {"load_s": 20.0, "encode_s": 40.0}, "memory": {"peak_working_set_mb": 1500.0},
                        "sanity": {"docs": 620, "units": 645, "on_topic_docs": 233}},
        "scoring_run": {"run_identity": ident, "stats": {"batches": 1, "computed": 1, "reused": 0, "docs": 100,
                                                         "seconds_computing": 12.0},
                        "seconds": 13.0, "seconds_per_doc": 0.12, "projected_hours_full_v5": 9.44, "input_rows": 100,
                        "full_v5_rows": 283093,
                        "memory": {"run_window": {"peak_working_set_mb": 1800.0}}},
        "scoring_finalize": {"run_identity": ident, "rows": 100, "in_training": 0},
        "scoring": {"run_identity": ident, "checks": checks, "all_ok": smoke, "share_above": {"layers": {"blogger": 0.5},
                                                                                           "total": 0.3},
                    "retention": {"layers": {"blogger": ret}, "total": ret, "outside_words": {"blogger": ret},
                                  "outside_words_total": ret, "words_range": [10, 280]},
                    "threshold_p_on_topic": 0.2111, "scored_metadata": {"commit": "fedcba9" + "0" * 33}}}
    for name, obj in files.items():
        (out / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")


def g8_scoring_blocks() -> None:
    print("\n[G8] Ограничение v0, пробный прогон и итоги скоринга")
    rr = _rr()
    d = case_dir("g8")
    s = rr.Summaries(d)
    check(all("pending" in rr.RENDERERS[n](s) for n in ("c2.v0_limits", "c3.smoke", "c3.scoring")),
          "нет сводок → pending")
    (d / "diagnostics.json").write_text(json.dumps(diagnostics_summary()), encoding="utf-8")
    lim = rr.RENDERERS["c2.v0_limits"](rr.Summaries(d))
    check("+0.064 [+0.009, +0.123]" in lim and "0.400" in lim and "0.336" in lim and "must not be used as weights" in lim,
          "ограничение v0: CITL Frame R с CI, средний p против наблюдаемой доли, запрет весов и сумм")
    scoring_summaries(d, smoke=True)
    sm = rr.RENDERERS["c3.smoke"](rr.Summaries(d))
    check("0.0505" in sm and "9.44" in sm and "283,093" in sm and "all checks passed" in sm,
          "пробный прогон: порог, прогноз часов на полный v5, проверки")
    check("pending" in rr.RENDERERS["c3.scoring"](rr.Summaries(d)), "основного прогона нет → pending")
    scoring_summaries(d, smoke=False)
    sc = _u(rr.RENDERERS["c3.scoring"](rr.Summaries(d)))
    check("| share_above:blogger | **FAIL** |" in sc and "| blogger | 0.500 | [0.400, 0.450] | **no** |" in sc,
          "итоги: провал проверки виден, доля слоя против CI эталона")
    check("| blogger | passed | 400 | 1.000 | 0.750 | 300 | — | 100 (0.250) |" in sc
          and "| blogger | rejected | 600 | 0.000 | 0.250 | 150 | 150 (0.250) | — |" in sc
          and "| **blogger** | all | 1,000 | 0.400 | 0.450 | 450 | 150 (0.250) | 100 (0.250) |" in sc,
          "итоги: удержание по слой × keyword_pass — passed 300/400, rejected 150/600, слой 450/1000")
    outside = sc.split("outside")[1] if "outside" in sc else ""
    check("extrapolat" in outside and "| blogger | passed | 400 |" in outside,
          "вне диапазона слов: та же разбивка, помечена как экстраполяция")
    zero = {"docs": 0, "gate_kept": 0, "gate_share": None, "classifier_kept": 0, "classifier_share": None,
            "rejected_entering": 0, "rejected_entering_share": None, "passed_dropping": 0, "passed_dropping_share": None}
    ver = json.loads((d / "scoring.json").read_text(encoding="utf-8"))
    ver["retention"]["outside_words"]["government"] = zero
    (d / "scoring.json").write_text(json.dumps(ver), encoding="utf-8")
    err = raises(rr.RENDERERS["c3.scoring"], rr.Summaries(d))
    z = _u(rr.RENDERERS["c3.scoring"](rr.Summaries(d))) if err is None else ""
    check(err is None and "| government | passed | 0 | — | — | 0 | — | 0 (—) |" in z,
          f"пустая ячейка вне диапазона слов → «—», не падение ({err})")


def gap_summary() -> dict:
    """Сводка разрыва: две ячейки blogger, слой и итог заданы числами (рендер их не пересчитывает)."""
    def cell(v5_docs, own, common, lo, hi, final, ci, v5, steps, in_range, in_ci):
        return {"v5_docs": v5_docs, "own": own, "common": common, "common_min": lo, "common_max": hi, "final": final,
                "final_ci": ci, "v5": v5, "step_threshold": steps[0], "step_model": steps[1], "step_sample": steps[2],
                "step_total": steps[3], "final_in_fold_range": in_range, "v5_in_final_ci": in_ci}
    agg = {"v5_docs": 4000, "own": 0.42, "common": 0.40, "final": 0.35, "final_ci": [0.30, 0.40], "v5": 0.36,
           "step_threshold": -0.02, "step_model": -0.05, "step_sample": 0.01, "step_total": -0.06, "v5_in_final_ci": True}
    return {"run_identity": {"git_commit": "1234abc" + "0" * 33, "git_dirty": False, "code_clean": True},
            "input_commit": "bc9b88a" + "0" * 33, "scoring_commit": "ef3edac" + "0" * 33, "variant": "ru",
            "threshold_raw": 0.0505, "fold_thresholds": {"0": 0.0268, "1": 0.107, "2": 0.0219},
            "cells": {"blogger|kw": cell(1000, 0.80, 0.75, 0.70, 0.78, 0.72, [0.65, 0.79], 0.74,
                                         (-0.05, -0.03, 0.02, -0.06), True, True),
                      "blogger|nokw": cell(3000, 0.30, 0.28, 0.25, 0.30, 0.20, [0.15, 0.26], 0.22,
                                           (-0.02, -0.08, 0.02, -0.08), False, True)},
            "layers": {"blogger": agg}, "total": agg,
            "cross_checks": {"own_vs_reference_max_abs_diff": 0.0, "v5_vs_verify_max_abs_diff": 4e-05}}


def g9_scoring_gap() -> None:
    print("\n[G9] Разрыв доли выше порога после скоринга")
    rr = _rr()
    d = case_dir("g9")
    check("pending" in rr.RENDERERS["c3.gap"](rr.Summaries(d)), "нет сводки разрыва → pending")
    (d / "scoring_gap.json").write_text(json.dumps(gap_summary()), encoding="utf-8")
    gap = _u(rr.RENDERERS["c3.gap"](rr.Summaries(d)))
    check("| blogger | passed | 1,000 | 0.800 | 0.750 (0.700–0.780) | 0.720 [0.650, 0.790] | 0.740 | -0.050 | -0.030 "
          "| +0.020 | -0.060 |" in gap, "ячейка: (1)–(4), размах фолдов на общем пороге, шаги со знаком")
    check("| **blogger** | all | 4,000 | 0.420 | 0.400 | 0.350 [0.300, 0.400] | 0.360 | -0.020 | -0.050 | +0.010 "
          "| -0.060 |" in gap and "| **all** | all | 4,000 |" in gap, "слой и итог")
    check("0.0268, 0.1070, 0.0219" in gap and "0.0505" in gap and "above 2 of 3" in gap,
          "пороги фолдов и порог финальной модели: выше двух из трёх")
    check("threshold -0.020 (33 % of the gap), model -0.050 (83 % of the gap), sample +0.010 (-17 % of the gap)" in gap,
          "доли шагов в разрыве итога")
    check("1 of 2 cells" in gap.split("fold range")[-1] and "2 of 2 cells, 1 of 1 layers, total: yes" in gap,
          "счётчики: (3) в размахе фолдов, v5 в CI (3)")
    check("`bc9b88a`" in gap and "`ef3edac`" in gap and "`1234abc`" in gap and "4.0e-05" in gap,
          "коммиты входов, скоринга и сводки; сверки")
    g = gap_summary()
    g["cells"]["blogger|nokw"]["v5_in_final_ci"] = False
    (d / "scoring_gap.json").write_text(json.dumps(g), encoding="utf-8")
    check("1 of 2 cells, 1 of 1 layers" in _u(rr.RENDERERS["c3.gap"](rr.Summaries(d))),
          "отр. контроль: снятый флаг ячейки уменьшает счётчик")
    ident = rr.RENDERERS["c2.identity"](rr.Summaries(d))
    check("| `scoring_gap.json` | `1234abc` | no | yes |" in ident, "идентичность: строка сводки разрыва")


def d2_degenerate_checkpoint2() -> None:
    print("\n[D2] Вырожденный ввод checkpoint 2")
    rr = _rr()
    d = case_dir("d2")
    s = rr.Summaries(d)
    for name in ("c2.results_frames", "c2.proposal", "c2.reliability", "c2.cost", "c2.ablation",
                 "c2.calibration_regions", "c2.v5_gate"):
        check("pending" in rr.RENDERERS[name](s), f"нет сводок → {name}: pending")
    write_world(d, selection=False)
    s = rr.Summaries(d)
    check("(a)" in rr.RENDERERS["c2.results_frames"](s), "нет selection → рамки по всем конфигурациям")
    check("pending" in rr.RENDERERS["c2.proposal"](s), "нет selection → предложение pending")
    enc = encode_summary()
    enc["variants"]["b"]["timing"]["v5sample"] = {}
    (d / "encode_e5-small.json").write_text(json.dumps(enc), encoding="utf-8")
    err = raises(rr.RENDERERS["c2.cost"], rr.Summaries(d))
    check(err is None and "—" in _row(rr.RENDERERS["c2.cost"](rr.Summaries(d)), "| e5-small | b"),
          f"вариант без блоков выборки → «—», не падение ({err})")


def g7_table_pipes() -> None:
    print("\n[G7] Таблица: «|» в заголовке и ячейках экранирован, число колонок сходится")
    rr = _rr()
    cells = lambda line: len(re.split(r"(?<!\\)\|", line)) - 2  # noqa: E731
    t = rr._table(["max |kz − ru|", "b"], [["|x|", 1]]).splitlines()
    check(all(cells(ln) == 2 for ln in t), f"заголовок, разделитель и строка — по 2 колонки: {[cells(ln) for ln in t]}")
    check(cells("| max |kz − ru| | b |") != 2, "отр. контроль: неэкранированный «|» в заголовке ломает число колонок")


ERRATA_OK = ("## Errata (2026-10-05)\n\n<!-- errata 2026-10-05 -->\n"
             "- Line 1304: the share was 0.428 (214/500), not 37.6 %; compare `0.363`.\n"
             "<!-- /errata -->\n")
IDENTIFIERS = "Intro: `tgcomment_@qumash_kz:2739837`, `m3|e5-small|long=b`, `logs/relevance_v0/cv_m2.json`.\n\n"


def g10_errata(quiet: bool = False) -> list[str]:
    """Блок errata и числа в `коде`; возвращает проваленные метки (для отр. контроля)."""
    rr = _rr()
    failed: list[str] = []

    def rec(ok: bool, label: str) -> None:
        if not ok:
            failed.append(label)
        if not quiet:
            check(ok, label)

    def tokens(text: str):
        try:
            return [t for _, t, _ in rr.typed_numbers(text)]
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    got = tokens(IDENTIFIERS + ERRATA_OK)
    rec(got == [], f"числа в блоке errata и слова с буквами в `коде` — не ошибка ({got})")
    got = tokens(IDENTIFIERS + ERRATA_OK + "\nAfter the block 0.5 of documents.\n")
    rec(got == ["0.5"], f"число после закрывающей метки ловится ({got})")
    got = tokens(IDENTIFIERS + "Precision was `0.428` (`214/500`; `37.6 %`).\n")
    rec(got == ["0.428", "214", "500", "37.6"], f"число в `коде` вне errata ловится ({got})")
    for name, text in (
        ("метка errata без заголовка «## Errata (дата)»", "Text\n<!-- errata 2026-10-05 -->\n0.5\n<!-- /errata -->\n"),
        ("незакрытый блок errata", "## Errata (2026-10-05)\n<!-- errata 2026-10-05 -->\n0.5\n"),
        ("дата метки ≠ дате заголовка", "## Errata (2026-10-05)\n<!-- errata 2026-10-04 -->\n0.5\n<!-- /errata -->\n"),
        ("лишняя закрывающая метка", ERRATA_OK + "0.7\n<!-- /errata -->\n"),
    ):
        rec(isinstance(tokens(text), str), f"{name} → ошибка")
    d = case_dir("g10")
    rec(rr.check(IDENTIFIERS + ERRATA_OK, rr.Summaries(d)) == [], "check: отчёт с блоком errata — чист")
    return failed


def g10_negative() -> None:
    print("\n[G10-N] Отрицательный контроль: ослабленное исключение проваливает G10")
    rr = _rr()
    original = rr._mask_code_span
    try:
        rr._mask_code_span = lambda m: rr._blank(m.group(0))      # `код` скрыт целиком, как раньше
        failed = g10_errata(quiet=True)
    finally:
        rr._mask_code_span = original
    check(any("в `коде` вне errata" in f for f in failed), f"`код` скрыт целиком: G10 ловит ({failed})")
    original_re = rr.ERRATA_RE
    try:
        rr.ERRATA_RE = re.compile(r"<!-- errata [^>]*-->(?P<body>.*?)<!-- /errata -->", re.S)
        failed = g10_errata(quiet=True)
    finally:
        rr.ERRATA_RE = original_re
    check(any("без заголовка" in f for f in failed), f"блок errata без требования заголовка: G10 ловит ({failed})")


FENCED = ("```powershell\n# 1. Prepare the summary (about 6 min)\nvenv\\Scripts\\python x.py --n 300\n"
          "if ($LASTEXITCODE -ne 0) { break }\ncmd --top 3  # takes 5 min\n```\n\n"
          "```\nOutput: 42 rows, 0.5 share\n```\n\n```text\n# 7 is program output here\n```\n")


def g11_fenced(quiet: bool = False) -> list[str]:
    """Комментарии в блоках кода; возвращает проваленные метки (для отр. контроля)."""
    rr = _rr()
    failed: list[str] = []

    def rec(ok: bool, label: str) -> None:
        if not ok:
            failed.append(label)
        if not quiet:
            check(ok, label)

    got = [t for _, t, _ in rr.typed_numbers(FENCED)]
    rec(got == ["6", "5"], f"в блоке powershell ловятся числа комментариев (6, 5); команды, номер шага, вывод "
                          f"программы и блок text — нет ({got})")
    return failed


def g11_render_and_negative() -> None:
    rr = _rr()
    d = case_dir("g11")
    (d / "cv_m1.json").write_text(json.dumps({"configs": {"a": {"seconds": 30.0}, "b": {"seconds": 31.0}}}),
                                  encoding="utf-8")
    (d / "cv_m2.json").write_text(json.dumps({"seconds_total": 4156.1}), encoding="utf-8")
    table = rr.c2_run_times(rr.Summaries(d))
    rows = {r.split("|")[1].strip(): r for r in table.splitlines()[2:]}
    check("about 6 min" in rows["1"] and "not recorded" in rows["1"] and "1.0 min" in rows["2"]
          and "pending" in rows["3"] and "1.15 h" in rows["4"],
          "c2.run_times: план из кода; M1 61 с → 1.0 min; M3 без сводок → pending; M2 4156.1 с → 1.15 h")
    original = rr._mask_fenced
    try:
        rr._mask_fenced = lambda m: rr._blank(m.group(0))         # блок кода скрыт целиком, как раньше
        failed = g11_fenced(quiet=True)
    finally:
        rr._mask_fenced = original
    check(bool(failed), f"отр. контроль: блок кода скрыт целиком — оценка в комментарии не ловится ({len(failed)})")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    rr = _rr()
    d = case_dir("d1")
    check(rr.render("", rr.Summaries(d)) == "" and rr.typed_numbers("") == [], "пустой отчёт → пусто")
    check(raises(rr.render, "<!-- gen:const.recall_target -->x", rr.Summaries(d)) is not None,
          "блок без закрывающей метки → ошибка")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="relevance_report_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Отчёт из сводок: блоки, набранные числа, устаревшие блоки")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _rr()
        except ImportError as exc:
            check(False, f"relevance_report импортируется ({exc})")
        else:
            g1_render()
            g2_typed_numbers()
            g3_check()
            g4_tables()
            g5_checkpoint2()
            g6_diagnostics()
            g7_table_pipes()
            g8_scoring_blocks()
            g9_scoring_gap()
            print("\n[G10] Блок errata и числа в `коде`")
            g10_errata()
            g10_negative()
            print("\n[G11] Блоки кода: проверяется проза комментариев, не команды и не вывод")
            g11_fenced()
            g11_render_and_negative()
            d1_degenerate()
            d2_degenerate_checkpoint2()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_relevance_report(tmp_path: Path) -> None:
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
