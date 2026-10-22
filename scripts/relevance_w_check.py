from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import relevance_cv as rcv
import relevance_diagnostics as rdg
import relevance_v0 as rv

# Последствие поднятого флага (запись автора); None - метрики W не считаются.
FLAG_CONSEQUENCE: str | None = ("WAVE2_DECISIONS «Owner decisions before the W check and the Mac benchmark», item 2: "
                                "(i) calibration flag → design-weighted intercept-only recalibration per layer for all "
                                "layers, fitted on W (cross-fitted for the W evaluation); (ii) recall flag → limitation only")
RECALL_TARGET: float = rcv.RECALL_TARGET
LAYERS: tuple[str, ...] = rdg.LAYERS
OUT_PATH: Path = rv.TRAINING_DIR / "w_check.json"
SLOPE_PATH: Path = rv.TRAINING_DIR / "w_check_slope.json"
POST_HOC_NOTE: str = ("computed after the W check run (owner, 2026-10-22, item E): description only, "
                      "no decision depends on it")


def w_docs(units: pd.DataFrame, res: rcv.CVResult, variant: str, weights: pd.Series) -> pd.DataFrame:
    """Документы волны 2 с OOF-прогнозом, калиброванным баллом и весом дизайна; нет веса - ValueError."""
    dp = rcv.doc_predictions(units, res, variant)
    dp = dp[dp["label_source"] == "wave2"]
    w = weights.reindex(dp.index)
    if w.isna().any():
        raise ValueError(f"нет веса дизайна у {int(w.isna().sum())} документов волны 2")
    return dp.assign(weight=w.to_numpy(dtype=float))


def _block(docs: pd.DataFrame, B: int, seed: int) -> dict:
    y = docs["on_topic"].to_numpy(dtype=bool)
    pred = docs["pred"].to_numpy(dtype=bool)
    p = docs["score_cal"].to_numpy(dtype=float)
    w = docs["weight"].to_numpy(dtype=float)
    m = rcv.binary_metrics(y, pred, w)
    cal = rdg.calibration(y, p, w)

    def stat(idx):
        mi = rcv.binary_metrics(y[idx], pred[idx], w[idx])
        tw = w[idx].sum()
        citl = (w[idx] * p[idx]).sum() / tw - (w[idx] * y[idx]).sum() / tw if tw > 0 else np.nan
        return [mi["precision_on"], mi["recall_on"], citl]

    boot = rcv.bootstrap_stats(docs.reset_index(), stat, B=B, seed=seed)
    return {"n": int(len(docs)), "n_on": int(y.sum()), "weight_sum": round(float(w.sum()), 4),
            "precision_on": m["precision_on"], "precision_on_ci": rcv.ci(boot[:, 0]),
            "recall_on": m["recall_on"], "recall_on_ci": rcv.ci(boot[:, 1]),
            "mean_p": cal["mean_p"], "observed": cal["observed"], "citl": cal["citl"], "citl_ci": rcv.ci(boot[:, 2])}


def w_metrics(docs: pd.DataFrame, *, B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    """Метрики W всего и по слоям и два флага записи. / W метрикалары және екі белгі."""
    overall = _block(docs, B, seed)
    by_layer = {lay: _block(docs[docs["actor_type"] == lay], B, seed) for lay in LAYERS if (docs["actor_type"] == lay).any()}
    ci_r = overall["recall_on_ci"]
    recall_flag = ci_r[1] is not None and ci_r[1] < RECALL_TARGET
    material = [lay for lay, b in by_layer.items() if rdg.material(b["citl_ci"])]
    calibration_flag = bool(material)
    return {"overall": overall, "by_layer": by_layer,
            "flags": {"recall_upper_below_target": bool(recall_flag), "citl_material_layers": material,
                      "calibration_flag": calibration_flag}}


def calibration_slope(y, p, w) -> float:
    """Наклон калибровки: b в logit P(y) = a + b*logit(p), логистическая регрессия с весами дизайна; один класс - nan."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=bool)
    if y.all() or not y.any():
        return float("nan")
    x = rcv._logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)  # как rcv.platt_fit
    lr.fit(x, y, sample_weight=np.asarray(w, dtype=float))
    return float(lr.coef_[0, 0])


def post_hoc_slopes(docs: pd.DataFrame, *, B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    """Наклон калибровки всего и по слоям с 95 % CI тем же бутстрэпом, что у метрик W (описание после прогона)."""
    def block(d: pd.DataFrame) -> dict:
        y, p, w = d["on_topic"].to_numpy(dtype=bool), d["score_cal"].to_numpy(dtype=float), d["weight"].to_numpy(dtype=float)
        boot = rcv.bootstrap_stats(d.reset_index(), lambda idx: [calibration_slope(y[idx], p[idx], w[idx])], B=B, seed=seed)
        return {"n": int(len(d)), "n_on": int(y.sum()), "slope": calibration_slope(y, p, w), "slope_ci": rcv.ci(boot[:, 0])}
    return {"overall": block(docs), "by_layer": {lay: block(docs[docs["actor_type"] == lay]) for lay in LAYERS
                                                 if (docs["actor_type"] == lay).any()}}


def load_w_docs(summary_dir: Path, units: pd.DataFrame | None) -> tuple[dict, dict, pd.DataFrame]:
    summary_dir = Path(summary_dir)
    sel = json.loads((summary_dir / "selection.json").read_text(encoding="utf-8"))
    base, _, variant = sel["selected"].rpartition("|par=")
    oof = rcv.read_oof(summary_dir / f"{rdg.oof_name(base)}.json")
    units = rcv.training_units() if units is None else units
    if oof["unit_ids"] != units["unit_id"].astype(str).tolist():
        raise ValueError("OOF: другие единицы или порядок")
    return sel, oof, w_docs(units, oof["configs"][base]["result"], variant, rcv.frame_w(units))


def run(out_path: Path = OUT_PATH, *, summary_dir: Path = rv.TRAINING_DIR, units: pd.DataFrame | None = None) -> dict:
    """Выбранная конфигурация из selection.json, её OOF и веса W; пишет out_path."""
    sel, oof, docs = load_w_docs(summary_dir, units)
    out = {"run_identity": rv.run_identity(), "selection_identity": sel.get("run_identity"),
           "oof_identity": oof.get("run_identity"), "selected": sel["selected"], "flag_consequence": FLAG_CONSEQUENCE,
           **w_metrics(docs)}
    rv.write_summary(out, Path(out_path))
    return out


def run_slope(out_path: Path = SLOPE_PATH, *, summary_dir: Path = rv.TRAINING_DIR, units: pd.DataFrame | None = None) -> dict:
    """Наклон калибровки на тех же OOF-прогнозах W; пишет out_path, флагов и выбора не касается."""
    sel, oof, docs = load_w_docs(summary_dir, units)
    out = {"run_identity": rv.run_identity(), "selection_identity": sel.get("run_identity"),
           "oof_identity": oof.get("run_identity"), "selected": sel["selected"], "post_hoc": POST_HOC_NOTE,
           "definition": "b in logit P(on_topic) = a + b·logit(p_cal), design-weighted logistic regression (C = 1e4)",
           "B": rcv.BOOTSTRAP_B, "seed": rcv.SEED, **post_hoc_slopes(docs)}
    rv.write_summary(out, Path(out_path))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка W выбранной конфигурации релевантности")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--post-hoc-slope", action="store_true",
                        help="наклон калибровки по слоям на тех же OOF (описание после прогона) → w_check_slope.json")
    args = parser.parse_args(argv)
    if FLAG_CONSEQUENCE is None:
        raise SystemExit("FLAG_CONSEQUENCE не записан: последствие поднятого флага решается до расчёта метрик W")
    if args.post_hoc_slope:
        run_slope(args.out or SLOPE_PATH)
    else:
        run(args.out or OUT_PATH)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
