# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _untracked_data as ud  # noqa: E402
from _relevance_synth import synth_units  # noqa: E402

OWNER = "tests/test_relevance_training_switch.py"
FAILURES: list[str] = []
QUIET = False
# Ключи метрик качества: ни один не должен встретиться в выходе dry run (решение 2026-10-21).
METRIC_PARTS = ("precision", "recall_on", "f1", "brier", "citl", "mse", "auc", "accuracy", "kappa", "macro",
                "threshold", "score", "flagged", "fp_share", "k_of_k", "calibration", "reliability")
METRIC_TOKENS = ("ap", "ece", "roc")


def is_metric_key(key: str) -> bool:
    k = key.lower()
    return any(p in k for p in METRIC_PARTS) or any(t in METRIC_TOKENS for t in re.split(r"[^a-z0-9]+", k))


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return exc
    return None


def with_wave2(units: pd.DataFrame, n_docs: int = 30) -> pd.DataFrame:
    """Копии первых n_docs документов как строки волны 2 (новые id, обратная метка)."""
    docs = units["doc_id_v3"].drop_duplicates().iloc[:n_docs]
    w = units[units["doc_id_v3"].isin(docs)].copy()
    w["doc_id_v3"] = "w_" + w["doc_id_v3"]
    w["unit_id"] = "w_" + w["unit_id"]
    w["group"] = "w_" + w["group"].astype(str)
    w["label_source"] = "wave2"
    w["on_topic"] = ~w["on_topic"]
    return pd.concat([units, w], ignore_index=True)


def fake_result(rcv, units: pd.DataFrame, seed: int, *, wrong_w: bool = False):
    rng = np.random.default_rng(seed)
    oof = rng.random(len(units))
    if wrong_w:                                      # у строк W - уверенно неверный балл
        w = (units["label_source"] == "wave2").to_numpy()
        oof[w] = np.where(units.loc[w, "on_topic"].to_numpy(), 0.01, 0.99)
    folds = sorted(int(f) for f in units["fold"].unique())
    thr = {f: {"mean": 0.5, "ru": 0.5, "unit": 0.5} for f in folds}
    platt = {f: {"mean": (1.0, 0.0), "ru": (1.0, 0.0)} for f in folds}
    return rcv.CVResult(oof, thr, platt)


def frames_for(units: pd.DataFrame) -> dict:
    docs = units.drop_duplicates("doc_id_v3")
    g = docs.loc[docs["label_source"] == "gold", "doc_id_v3"].to_numpy()
    r = docs.loc[docs["label_source"] == "recall", "doc_id_v3"].to_numpy()
    return {"G": pd.Series(1.0, index=g), "R": pd.Series(np.arange(1.0, 1 + len(r)), index=r)}


def s1_view(rcv) -> None:
    base = synth_units()
    units = with_wave2(base)
    res = fake_result(rcv, units, 1)
    exc = raises(lambda: rcv.selection_view(units, res))
    check(exc is None, f"S1 selection_view работает{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    u, r = rcv.selection_view(units, res)
    check(set(u["label_source"]) == {"gold", "recall"} and len(u) == len(base), "S1 остались только gold и recall")
    check(np.array_equal(r.unit_oof, res.unit_oof[: len(base)]), "S1 OOF — те же значения тех же единиц")
    check(r.thresholds == res.thresholds and r.platt == res.platt, "S1 пороги и Platt не тронуты")
    check(tuple(rcv.SELECTION_SOURCES) == ("gold", "recall"), "S1 источники отбора — gold и recall (уточнение п. 9)")


def s2_no_w_effect(rcv) -> None:
    base = synth_units()
    units = with_wave2(base)
    frames = frames_for(base)
    res_all = fake_result(rcv, units, 2, wrong_w=True)
    res_base = rcv.CVResult(res_all.unit_oof[: len(base)], res_all.thresholds, res_all.platt)
    for v in rcv.PARALLEL_VARIANTS:
        a = rcv.evaluate(units, res_all, v, frames, B=50)
        b = rcv.evaluate(base, res_base, v, frames, B=50)
        check(a == b, f"S2 evaluate ({v}): строки W не меняют ни одного числа")
    check(rcv.parallel_halves(units, res_all) == rcv.parallel_halves(base, res_base),
          "S2 parallel_halves: строки W не меняют результат")
    m_all = np.ones(len(units), dtype=bool)
    check(rcv.unit_metrics(units, res_all, m_all) == rcv.unit_metrics(base, res_base, np.ones(len(base), dtype=bool)),
          "S2 unit_metrics: строки W не меняют результат")


def s3_select(rcv, rsel) -> None:
    rows = ([("gold", True)] * 20 + [("gold", False)] * 20 + [("recall", True)] * 5 + [("recall", False)] * 15
            + [("wave2", True)] * 30 + [("wave2", False)] * 60)
    docs = pd.DataFrame([{"doc_id_v3": f"d{i}", "group": f"d{i}", "label_source": s, "on_topic": on,
                          "w_R": 2.0 if s == "recall" else np.nan} for i, (s, on) in enumerate(rows)])
    y = docs["on_topic"].to_numpy()
    gr = docs["label_source"].isin(["gold", "recall"]).to_numpy()
    # A: на G+R без ошибок, на W - все положительные (60 ложных). B: на G+R 3 ложных, на W - без ошибок.
    a = np.where(gr, y, True)
    b = y.copy()
    b[np.flatnonzero(gr & ~y)[:3]] = True

    def cand(label, pred, cost):
        return rsel.Candidate(label=label, model="M1", encoder=None, long=None, kw="self", variant="mean",
                              cost_hours=cost, pred=np.asarray(pred, dtype=bool), score=np.asarray(pred, dtype=float))
    exc = raises(lambda: rsel.select([cand("A", a, 2.0), cand("B", b, 3.0)], docs, B=200, seed=0))
    check(exc is None, f"S3 select работает{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    out = rsel.select([cand("A", a, 2.0), cand("B", b, 3.0)], docs, B=200, seed=0)
    check(out["winner_by_precision"] == "A" and out["selected"] == "A",
          f"S3 победитель и выбор — A (лучше на G+R), а не B (лучше только за счёт W): "
          f"{out['winner_by_precision']} / {out['selected']}")


def s4_inner(rcv) -> None:
    cells = {"on|wave2|blogger": 2, "on|recall|blogger": 6, "off|recall|blogger": 6, "on|gold|mass": 8,
             "off|gold|mass": 8, "on|wave2|mass": 6, "off|wave2|mass": 6, "on|gold|government": 6,
             "off|gold|government": 6}
    rows = []
    for cell, n in cells.items():
        label, s, layer = cell.split("|")
        rows += [{"doc_id_v3": f"{cell}:{i}", "unit_id": f"{cell}:{i}", "group": f"{cell}:{i}", "label_source": s,
                  "actor_type": layer, "on_topic": label == "on"} for i in range(n)]
    units = pd.DataFrame(rows)
    exc = raises(lambda: rcv.inner_folds(units))
    check(exc is None, f"S4 внутренние фолды на трёх источниках строятся{'' if exc is None else f' ({exc})'}")
    if exc is None:
        check(set(rcv.inner_folds(units)) == {0, 1, 2, 3, 4}, "S4 у каждой единицы внутренний фолд 0–4")


def s5_real(rcv) -> None:
    if not (ud.requires("wave2:training_labels", OWNER, "S5", check) and ud.requires("v5", OWNER, "S5", check)):
        return
    import relevance_v0 as rv
    units, frames = rcv.build_training_units()
    docs = units.drop_duplicates("doc_id_v3")
    check(len(docs) == 2102 and len(units) == 2160, f"S5 документов {len(docs)}, единиц {len(units)}")
    check(docs["label_source"].value_counts().to_dict() == {"wave2": 1482, "gold": 500, "recall": 120},
          "S5 источники 500 / 120 / 1 482")
    check(rv.group_violations(units) == [], "S5 ни группа, ни документ не разрезаны между фолдами")
    check(sorted(frames) == ["G", "R"] and len(frames["G"]) == 500 and len(frames["R"]) == 120,
          "S5 рамки CV — G (500) и R (120); W в рамки CV не входит")
    w = rcv.frame_w(units)
    check(len(w) == 1482 and bool((w > 0).all()) and round(float(w.sum())) == 282406,
          f"S5 веса W: {len(w)} документов, все > 0, сумма {round(float(w.sum()))}")


def s7_threshold_key(rcv) -> None:
    import relevance_score as rs
    units = with_wave2(synth_units())
    docs = units.drop_duplicates("doc_id_v3")
    frames = frames_for(units)
    cfg, _, _ = rcv.run_config(units, rcv.m1_inputs(units, "self"), lambda: rcv.make_m1("self"), frames, "m1|kw=self")
    check("final_threshold_all_labelled" in cfg and "final_threshold_all_620" not in cfg,
          "S7 сводка v1: ключ final_threshold_all_labelled, ключа _620 нет")
    check(cfg.get("final_threshold_units") == len(units) and len(units) != len(docs),
          f"S7 рядом — число единиц, на которых он выбран: {cfg.get('final_threshold_units')} из {len(units)}")
    cv = {"configs": {"m1|kw=self": cfg}}
    want = (cfg.get("final_threshold_all_labelled") or {}).get("mean")
    got = raises(lambda: rs.cv_final_threshold(cv, "m1|kw=self", "mean"))
    check(want is not None and got is None and rs.cv_final_threshold(cv, "m1|kw=self", "mean") == want,
          "S7 relevance_score читает порог по новому ключу")
    v0 = {"configs": {"m1|kw=self": {"final_threshold_all_620": {"mean": 0.3}}}}
    check(isinstance(raises(lambda: rs.cv_final_threshold(v0, "m1|kw=self", "mean")), KeyError),
          "S7 сводка v0 (только _620) в пути v1 — отказ")


def collect_keys(obj, out: list) -> list:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            collect_keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_keys(v, out)
    return out


def s6_dry_run(rcv, base: Path) -> None:
    if not (ud.requires("wave2:training_labels", OWNER, "S6", check) and ud.requires("v5", OWNER, "S6", check)):
        return
    out_path = base / "dry_run.json"
    exc = raises(lambda: rcv.dry_run(100, out_path))
    check(exc is None, f"S6 dry run проходит{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    out = json.loads(out_path.read_text(encoding="utf-8"))
    bad = sorted({k for k in collect_keys(out, []) if is_metric_key(k)})
    check(not bad, f"S6 в выходе нет ключей метрик качества ({bad})")
    sub = out.get("subset", {})
    check(50 <= sub.get("docs", 0) <= 100, f"S6 подвыборка 50–100 документов: {sub.get('docs')}")
    full = out.get("units_full", {})
    check(full.get("docs_by_source") == {"gold": 500, "recall": 120, "wave2": 1482},
          f"S6 строки на входе по файлу: {full.get('docs_by_source')}")
    for part in ("by_layer", "by_lang_v5"):
        check(sum((sub.get(part) or {}).values()) == sub.get("docs"), f"S6 подвыборка: {part} в сумме = документам")
    cv = out.get("cv_m1_dry", {})
    check(cv.get("oof_units") == sub.get("units") and cv.get("oof_missing") == 0,
          f"S6 OOF у каждой единицы подвыборки: {cv.get('oof_units')} из {sub.get('units')}")
    view = out.get("selection_view", {})
    n_in, n_out, n_w = (view.get(k) for k in ("units_in", "units_out", "dropped_wave2"))
    check(None not in (n_in, n_out, n_w) and n_in == sub.get("units") and n_in - n_out == n_w == sub.get("wave2_units"),
          f"S6 вид отбора: на входе = подвыборка, выброшены ровно строки W ({n_in}, {n_out}, {n_w})")


# Мутанты
def load_module(path: Path, text: str, name: str):
    p = path / f"{name}.py"
    p.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                          # @dataclass ищет модуль в sys.modules
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def n1_mutants(base: Path) -> None:
    global FAILURES, QUIET
    import relevance_cv as rcv
    import relevance_select as rsel
    cv_src = (PROJECT_ROOT / "scripts" / "relevance_cv.py").read_text(encoding="utf-8")
    sel_src = (PROJECT_ROOT / "scripts" / "relevance_select.py").read_text(encoding="utf-8")
    score_src = (PROJECT_ROOT / "scripts" / "relevance_score.py").read_text(encoding="utf-8")
    fallback = ("    if \"final_threshold_all_labelled\" not in cfg:\n"
                "        raise KeyError(f\"{base}: в сводке нет final_threshold_all_labelled (сводка v0?)\")\n"
                "    return cfg[\"final_threshold_all_labelled\"][variant]")

    def s7_with_score(m):
        import sys as _s
        real = _s.modules.get("relevance_score")
        _s.modules["relevance_score"] = m
        try:
            s7_threshold_key(rcv)
        finally:
            _s.modules["relevance_score"] = real
    cases = [("снято ограничение evaluate", "cv", "    docs = docs[docs[\"label_source\"].isin(SELECTION_SOURCES)]\n",
              "", lambda m: s2_no_w_effect(m)),
             ("снято ограничение select", "sel", "    keep = docs[\"label_source\"].isin(rcv.SELECTION_SOURCES).to_numpy()",
              "    keep = np.ones(len(docs), dtype=bool)", lambda m: s3_select(rcv, m)),
             ("внутренние фолды на старом правиле", "cv", "key, _ = strata_fn(docs)", "key, _ = rv.fold_strata(docs)",
              lambda m: s4_inner(m)),
             ("dry run пишет метрику", "cv", "    out[\"selection_view\"] = view",
              "    out[\"selection_view\"] = {**view, \"precision_on\": 0.0}", lambda m: s6_dry_run(m, base / "n1_dry")),
             ("сводка v1 под ключом _620", "cv", "\"final_threshold_all_labelled\": final, ",
              "\"final_threshold_all_620\": final, ", lambda m: s7_threshold_key(m)),
             ("relevance_score подхватывает ключ v0", "score", fallback,
              "    return (cfg.get(\"final_threshold_all_labelled\") or cfg[\"final_threshold_all_620\"])[variant]",
              s7_with_score)]
    needs = {"dry run пишет метрику": ("wave2:training_labels", "v5")}
    for i, (name, which, anchor, repl, run) in enumerate(cases):
        src = {"cv": cv_src, "sel": sel_src, "score": score_src}[which]
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        if not all(ud.requires(n, OWNER, f"N1 мутант «{name}»", check) for n in needs.get(name, ())):
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            (base / "n1_dry").mkdir(exist_ok=True)
            mod = load_module(base, src.replace(anchor, repl), f"mut{i}_{which}")
            run(mod)
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    base = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="relevance_switch_"))
    print("=" * 78)
    print("relevance: метки для обучения, три рамки, отбор по G+R")
    print("=" * 78)
    import relevance_cv as rcv
    import relevance_select as rsel
    for title, fn in (("S1 вид отбора", lambda: s1_view(rcv)), ("S2 строки W не влияют на метрики CV", lambda: s2_no_w_effect(rcv)),
                      ("S3 отбор по G+R", lambda: s3_select(rcv, rsel)), ("S4 внутренние фолды", lambda: s4_inner(rcv)),
                      ("S5 настоящие единицы и рамки", lambda: s5_real(rcv)),
                      ("S6 dry run: только счётчики", lambda: s6_dry_run(rcv, base)),
                      ("S7 ключ финального порога", lambda: s7_threshold_key(rcv)), ("N1 мутанты", lambda: n1_mutants(base))):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_relevance_training_switch(tmp_path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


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
