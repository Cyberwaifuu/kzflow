# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "relevance_w_check.py"
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _relevance_synth import synth_units  # noqa: E402

FAILURES: list[str] = []
QUIET = False


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn):
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - SystemExit тоже
        return exc
    return None


def load(name: str, text: str | None = None):
    path = SCRIPT
    if text is not None:
        path = Path(tempfile.mkdtemp(prefix="wcheck_mut_")) / f"{name}.py"
        path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def small_docs() -> pd.DataFrame:
    rows = [("d1", "government", True, True, 0.9, 2.0), ("d2", "government", True, False, 0.4, 1.0),
            ("d3", "blogger", False, True, 0.6, 1.0), ("d4", "blogger", False, False, 0.1, 4.0),
            ("d5", "mass", True, True, 0.7, 1.0)]
    return pd.DataFrame(rows, columns=["doc_id_v3", "actor_type", "on_topic", "pred", "score_cal", "weight"]).assign(
        label_source="wave2", group=lambda d: d["doc_id_v3"])


def w1_w3_literals(wc) -> None:
    out = wc.w_metrics(small_docs(), B=50, seed=0)
    o = out["overall"]
    check(abs(o["precision_on"] - 0.75) < 1e-9 and abs(o["recall_on"] - 0.75) < 1e-9,
          f"W1 взвешенные precision {o['precision_on']}, recall {o['recall_on']} = 0.75 (без весов было бы 2/3)")
    check(abs(o["citl"] - (-1 / 90)) < 1e-9 and abs(o["observed"] - 4 / 9) < 1e-9,
          f"W2 CITL {o['citl']} = −1/90; доля on-topic 4/9")
    g = out["by_layer"]["government"]
    check(sorted(out["by_layer"]) == ["blogger", "government", "mass"] and abs(g["precision_on"] - 1.0) < 1e-9
          and abs(g["recall_on"] - 2 / 3) < 1e-9 and g["n"] == 2, f"W3 слой government: {g['precision_on']}, {g['recall_on']}")


def big_docs(seed: int, *, recall_low: bool, blogger_off: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for lay in ("government", "blogger", "mass"):
        for i in range(60):
            y = i % 2 == 0
            pred = (y and rng.random() < 0.3) if recall_low else y
            p = 0.9 if (blogger_off and lay == "blogger") else 0.5
            y = False if (blogger_off and lay == "blogger") else y
            rows.append((f"{lay}{i}", lay, y, pred or (not y and rng.random() < 0.1), p, float(rng.integers(1, 5))))
    return pd.DataFrame(rows, columns=["doc_id_v3", "actor_type", "on_topic", "pred", "score_cal", "weight"]).assign(
        label_source="wave2", group=lambda d: d["doc_id_v3"])


def border_docs() -> pd.DataFrame:
    """100 on-topic (90 найдены) и 100 off-topic, веса 1: полнота ровно 0.90."""
    rows = [(f"on{i}", ("government", "blogger", "mass")[i % 3], True, i < 90, 0.6, 1.0) for i in range(100)]
    rows += [(f"off{i}", ("government", "blogger", "mass")[i % 3], False, False, 0.4, 1.0) for i in range(100)]
    return pd.DataFrame(rows, columns=["doc_id_v3", "actor_type", "on_topic", "pred", "score_cal", "weight"]).assign(
        label_source="wave2", group=lambda d: d["doc_id_v3"])


def w4_w5_ci_flags(wc) -> None:
    d = big_docs(1, recall_low=False, blogger_off=False)
    a, b = wc.w_metrics(d, B=200, seed=3), wc.w_metrics(d, B=200, seed=3)
    o = a["overall"]
    check(o["recall_on_ci"][0] <= o["recall_on"] <= o["recall_on_ci"][1]
          and o["citl_ci"][0] <= o["citl"] <= o["citl_ci"][1], "W4 оценка внутри своего CI")
    check(a == b, "W4 тот же seed — те же границы")
    check(not a["flags"]["recall_upper_below_target"], "W5 (i) полная полнота — флага нет")
    check(a["flags"]["citl_material_layers"] == [] and not a["flags"]["calibration_flag"], "W5 (ii) CITL около 0 — флага нет")
    edge = border_docs()
    e = wc.w_metrics(edge, B=300, seed=3)
    ci = e["overall"]["recall_on_ci"]
    check(ci[0] < 0.90 <= ci[1] and not e["flags"]["recall_upper_below_target"],
          f"W5 (i) полнота 0.90, CI {ci} перекрывает 0.90 — флага нет (решает верхняя граница)")
    low = wc.w_metrics(big_docs(2, recall_low=True, blogger_off=True), B=200, seed=3)
    check(low["flags"]["recall_upper_below_target"], f"W5 (i) полнота низкая — флаг (CI {low['overall']['recall_on_ci']})")
    check(low["flags"]["citl_material_layers"] == ["blogger"] and low["flags"]["calibration_flag"],
          f"W5 (ii) назван только слой blogger: {low['flags']['citl_material_layers']}")


def with_wave2(units: pd.DataFrame, n_docs: int = 30) -> pd.DataFrame:
    docs = units["doc_id_v3"].drop_duplicates().iloc[:n_docs]
    w = units[units["doc_id_v3"].isin(docs)].copy()
    for c in ("doc_id_v3", "unit_id", "group"):
        w[c] = "w_" + w[c].astype(str)
    w["label_source"] = "wave2"
    return pd.concat([units, w], ignore_index=True)


def w6_only_w(wc) -> None:
    import relevance_cv as rcv
    units = with_wave2(synth_units())
    folds = sorted(int(f) for f in units["fold"].unique())
    res = rcv.CVResult(np.random.default_rng(4).random(len(units)), {f: {"mean": 0.5, "ru": 0.5, "unit": 0.5} for f in folds},
                       {f: {"mean": (1.0, 0.0), "ru": (1.0, 0.0)} for f in folds})
    wdocs = units.loc[units["label_source"] == "wave2", "doc_id_v3"].drop_duplicates()
    w = pd.Series(np.arange(1.0, 1 + len(wdocs)), index=wdocs.to_numpy())
    exc = raises(lambda: wc.w_docs(units, res, "mean", w))
    d = wc.w_docs(units, res, "mean", w) if exc is None else pd.DataFrame(columns=["label_source", "weight"])
    check(exc is None and set(d["label_source"]) == {"wave2"} and len(d) == len(wdocs)
          and np.allclose(d["weight"], w.reindex(d.index)), f"W6 только документы волны 2 ({len(d)} из {len(wdocs)}), веса по doc_id_v3")
    check(isinstance(raises(lambda: wc.w_docs(units, res, "mean", w.iloc[1:])), ValueError), "W6 нет веса у документа W — отказ")


def w7_cli(wc) -> None:
    import ast
    src = SCRIPT.read_text(encoding="utf-8")
    node = next((n for n in ast.parse(src).body if isinstance(n, ast.AnnAssign)
                 and getattr(n.target, "id", "") == "FLAG_CONSEQUENCE"), None)
    lines = src.splitlines(keepends=True)
    unset = None
    if node is not None:
        lines[node.lineno - 1:node.end_lineno] = ["FLAG_CONSEQUENCE: str | None = None\n"]
        unset = load("wc_unset", "".join(lines))
    exc = raises(lambda: unset.main([])) if unset else None
    check(isinstance(exc, SystemExit) and "FLAG_CONSEQUENCE" in str(exc), "W7 CLI отказывает, пока последствие флага не записано")
    rec = wc.FLAG_CONSEQUENCE or ""
    check("WAVE2_DECISIONS" in rec and "intercept-only" in rec and "limitation" in rec,
          f"W7 записанное последствие ссылается на запись WAVE2_DECISIONS: {rec[:80]}")


def w8_run(wc, base: Path) -> None:
    """run(): выбранная конфигурация из selection.json и её OOF-файл (как пишет relevance_cv) в каталоге сводок."""
    import json

    import relevance_cv as rcv
    units = with_wave2(synth_units())
    units["design_weight"] = np.where(units["label_source"] == "wave2", 2.0, np.nan)
    folds = sorted(int(f) for f in units["fold"].unique())
    res = rcv.CVResult(np.random.default_rng(5).random(len(units)), {f: {"mean": 0.5, "ru": 0.5, "unit": 0.5} for f in folds},
                       {f: {"mean": (1.0, 0.0), "ru": (1.0, 0.0)} for f in folds})
    d = base / "w8"
    d.mkdir(parents=True, exist_ok=True)
    rcv.write_oof(d / "oof_m2.json", {"git_commit": "t"}, units, None, {"m2|kw=self": rcv.oof_record(res, None)})
    (d / "selection.json").write_text(json.dumps({"selected": "m2|kw=self|par=ru", "run_identity": {"git_commit": "t"}}),
                                      encoding="utf-8")
    exc = raises(lambda: wc.run(d / "w_check.json", summary_dir=d, units=units))
    check(exc is None and (d / "w_check.json").is_file(),
          f"W8 run() читает selection.json и oof_<модель>.json каталога сводок{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is None:
        out = json.loads((d / "w_check.json").read_text(encoding="utf-8"))
        n_w = units.loc[units["label_source"] == "wave2", "doc_id_v3"].nunique()
        check(out["selected"] == "m2|kw=self|par=ru" and out["overall"]["n"] == n_w and out["flag_consequence"],
              f"W8 в выходе — выбранная конфигурация, {n_w} документов W, записанное последствие флага")


def slope_docs(seed: int, b: float, n: int = 3000) -> pd.DataFrame:
    """y ~ Bernoulli(sigmoid(b*logit(p))) - истинный наклон калибровки b; веса 1-3."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    z = b * np.log(p / (1 - p))
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    lay = np.array(["government", "blogger", "mass"])[np.arange(n) % 3]
    return pd.DataFrame({"doc_id_v3": [f"s{i}" for i in range(n)], "actor_type": lay, "on_topic": y, "pred": p >= 0.5,
                         "score_cal": p, "weight": rng.integers(1, 4, n).astype(float)}).assign(
        label_source="wave2", group=lambda d: d["doc_id_v3"])


def w9_slope(wc) -> None:
    good, flat = slope_docs(7, 1.0), slope_docs(8, 0.5)
    s1 = wc.calibration_slope(good["on_topic"], good["score_cal"], good["weight"])
    s2 = wc.calibration_slope(flat["on_topic"], flat["score_cal"], flat["weight"])
    check(abs(s1 - 1.0) < 0.15 and abs(s2 - 0.5) < 0.12, f"W9 наклон: калиброванный ≈ 1 ({s1:.3f}), сжатый ≈ 0.5 ({s2:.3f})")
    d = flat.iloc[:400]
    rep = d.loc[d.index.repeat(d["weight"].astype(int))]
    sw = wc.calibration_slope(d["on_topic"], d["score_cal"], d["weight"])
    sr = wc.calibration_slope(rep["on_topic"], rep["score_cal"], np.ones(len(rep)))
    check(abs(sw - sr) < 1e-3, f"W9 веса дизайна = повтор строк ({sw:.5f} vs {sr:.5f})")
    out = wc.post_hoc_slopes(good, B=100, seed=42)
    o = out["overall"]
    check(sorted(out["by_layer"]) == ["blogger", "government", "mass"] and o["slope_ci"][0] <= o["slope"] <= o["slope_ci"][1]
          and wc.post_hoc_slopes(good, B=100, seed=42) == out, "W9 по слоям и всего; оценка внутри CI; тот же seed — то же")
    one = good.assign(on_topic=True)
    check(np.isnan(wc.calibration_slope(one["on_topic"], one["score_cal"], one["weight"])), "W9 один класс → nan")


MUTANTS = [("веса отброшены", "    m = rcv.binary_metrics(y, pred, w)", "    m = rcv.binary_metrics(y, pred)", w1_w3_literals),
           ("наклон без весов", "    lr.fit(x, y, sample_weight=np.asarray(w, dtype=float))", "    lr.fit(x, y)", w9_slope),
           ("флаг (i) по нижней границе", "ci_r[1] < RECALL_TARGET", "ci_r[0] < RECALL_TARGET", w4_w5_ci_flags),
           ("флаг (ii) только если все слои", "    calibration_flag = bool(material)",
            "    calibration_flag = len(material) == len(by_layer)", w4_w5_ci_flags),
           ("W не отфильтрована", "    dp = dp[dp[\"label_source\"] == \"wave2\"]\n", "", w6_only_w)]


def n1_mutants() -> None:
    global FAILURES, QUIET
    src = SCRIPT.read_text(encoding="utf-8")
    for i, (name, anchor, repl, group) in enumerate(MUTANTS):
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            group(load(f"wc_mut{i}", src.replace(anchor, repl)))
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    base = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="w_check_"))
    print("=" * 78)
    print("relevance_w_check: проверка W выбранной конфигурации (только синтетика)")
    print("=" * 78)
    check(SCRIPT.is_file(), "scripts/relevance_w_check.py есть")
    if FAILURES:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    wc = load("relevance_w_check_t")
    for title, fn in (("W1–W3 литералы", lambda: w1_w3_literals(wc)), ("W4–W5 CI и флаги", lambda: w4_w5_ci_flags(wc)),
                      ("W6 только W", lambda: w6_only_w(wc)), ("W7 CLI", lambda: w7_cli(wc)), ("W8 run на каталоге сводок", lambda: w8_run(wc, base)),
                      ("W9 наклон калибровки (post-hoc)", lambda: w9_slope(wc)),
                      ("N1 мутанты", n1_mutants)):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_relevance_w_check(tmp_path) -> None:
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
