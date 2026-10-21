"""
Отбор конфигурации классификатора релевантности v0 - правило ревью checkpoint 2,
п. 9, зафиксированное в коде до прогонов. Применяется кодом; результат не
переопределяется.
Релеванттылық классификаторының конфигурациясын таңдау ережесі.

  1. Главный критерий - out-of-fold precision на 620 документах при пороге своего
     фолда (порог даёт полноту on-topic >= 0.90 без весов, выбран внутри обучающего
     фолда).
  2. Конфигурация, у которой нижняя граница парного бутстрэп-CI разности precision с
     победителем <= 0 (те же документы, группы тянутся целиком, страты по
     источнику), неотличима от него. Из победителя и неотличимых выбирается самая
     дешёвая и простая: меньше часов скоринга v5, затем меньше ключевых признаков,
     затем вариант parallel "ru" раньше "mean".
  3. Стражи - k/K и доля ложных среди keyword-отвергнутых (Frame R). Если близкий
     конкурент (из неотличимых) заметно лучше выбранной (нижняя граница парного CI
     разности > 0), ставится флаг для решения; выбор не меняется.
Кандидаты: M1 и M2 - все наборы ключевых признаков x варианты parallel; M3 - только
вариант длинных текстов, выбранный правилом п. 6, x наборы x варианты.
Цифры выбранной конфигурации оптимистичны: она выбрана из многих по тем же
данным. Независимая проверка - волна 2 разметки.

  venv\\Scripts\\python scripts\\relevance_select.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

import relevance_cv as rcv
import relevance_v0 as rv

PARALLEL_RANK: dict[str, int] = {"ru": 0, "mean": 1}
LIST_N: int = 20
SNIPPET: int = 150
LOW_SCORE_ENCODER: str = "e5-small"  # п. 5 ревью: пороги e5-small доходили до 0.01
HIST_EDGES: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
OPTIMISM_NOTE = ("The selected configuration was chosen among many on the same 620 documents (G+R), so its "
                 "figures are optimistic. The independent check is annotation wave 2 (W): in training and in "
                 "the threshold, not in the selection; its metrics are computed only after the choice is recorded.")


@dataclass
class Candidate:
    label: str
    model: str
    encoder: str | None
    long: str | None
    kw: str
    variant: str
    cost_hours: float
    pred: np.ndarray
    score: np.ndarray
    result: rcv.CVResult | None = None

    def key(self) -> tuple:
        """Порядок «дешевле и проще». / Арзан және қарапайым."""
        return (self.cost_hours, rcv.n_keyword_features(self.kw), PARALLEL_RANK[self.variant])


def _precision(y, pred) -> float:
    return rcv.binary_metrics(y, pred)["precision_on"]


def _percentiles(stats: np.ndarray) -> tuple[float, float]:
    s = np.asarray(stats, dtype=float)
    s = s[~np.isnan(s)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def paired_precision_diff(pred_a, pred_b, docs: pd.DataFrame, *, B: int, seed: int) -> tuple[float, float]:
    """CI разности precision(a) - precision(b) на одних и тех же бутстрэп-выборках."""
    y = docs["on_topic"].to_numpy(dtype=bool)
    stats = rcv.bootstrap_stats(docs, lambda idx: _precision(y[idx], pred_a[idx]) - _precision(y[idx], pred_b[idx]),
                                B=B, seed=seed)
    return _percentiles(stats)


def _k_rate(y, rec, pred, idx) -> float:
    k_all = (y & rec)[idx].sum()
    return float((y & rec & pred)[idx].sum() / k_all) if k_all else np.nan


def _fp_share(y, rec, w, pred, idx) -> float:
    sel = idx[rec[idx]]
    total = w[sel].sum()
    return float((w[sel] * (pred[sel] & ~y[sel])).sum() / total) if total > 0 else np.nan


def select(cands: list[Candidate], docs: pd.DataFrame, *, B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    """Правило п. 9 на кандидатах (прогнозы выровнены с docs: on_topic, group,"""
    if not cands:
        raise ValueError("нет кандидатов")
    keep = docs["label_source"].isin(rcv.SELECTION_SOURCES).to_numpy()
    docs = docs[keep].reset_index(drop=True)
    cands = [replace(c, pred=np.asarray(c.pred)[keep], score=np.asarray(c.score)[keep]) for c in cands]
    y = docs["on_topic"].to_numpy(dtype=bool)
    rec = (docs["label_source"] == "recall").to_numpy()
    w = docs["w_R"].fillna(0.0).to_numpy(dtype=float)
    prec = {c.label: _precision(y, c.pred) for c in cands}
    winner = sorted(cands, key=lambda c: (-prec[c.label], c.key()))[0]
    indist, indist_ci = [], {}
    for c in cands:
        if c is winner:
            continue
        lo, hi = paired_precision_diff(winner.pred, c.pred, docs, B=B, seed=seed)
        if lo <= 0:
            indist.append(c.label)
            indist_ci[c.label] = [round(lo, 4), round(hi, 4)]
    pool = [winner] + [c for c in cands if c.label in indist]
    selected = min(pool, key=lambda c: c.key())
    guards = []
    for r in pool:
        if r is selected:
            continue
        k_stats = rcv.bootstrap_stats(docs, lambda idx: _k_rate(y, rec, r.pred, idx) - _k_rate(y, rec, selected.pred, idx),
                                      B=B, seed=seed)
        lo, hi = _percentiles(k_stats)
        if lo > 0:
            guards.append({"runner_up": r.label, "metric": "k_of_K", "ci_runner_minus_selected": [round(lo, 4), round(hi, 4)]})
        fp_stats = rcv.bootstrap_stats(docs, lambda idx: _fp_share(y, rec, w, selected.pred, idx)
                                       - _fp_share(y, rec, w, r.pred, idx), B=B, seed=seed)
        lo, hi = _percentiles(fp_stats)
        if lo > 0:
            guards.append({"runner_up": r.label, "metric": "frame_R_fp_share",
                           "ci_selected_minus_runner": [round(lo, 4), round(hi, 4)]})
    table = []
    for c in sorted(cands, key=lambda c: -prec[c.label]):
        m = rcv.binary_metrics(y, c.pred)
        k, k_all = rcv.k_of_k(y, rec, c.pred)
        all_idx = np.arange(len(y))
        table.append({"label": c.label, "precision_on": round(m["precision_on"], 4),
                      "recall_on": round(m["recall_on"], 4), "macro_f1": round(m["macro_f1"], 4),
                      "k_of_K": [k, k_all], "frame_R_fp_share": round(_fp_share(y, rec, w, c.pred, all_idx), 4),
                      "cost_hours": c.cost_hours, "n_keyword_features": rcv.n_keyword_features(c.kw),
                      "variant": c.variant})
    return {"rule": __doc__.split("\n\n")[1].strip() if __doc__ else "",
            "winner_by_precision": winner.label, "indistinguishable": indist, "indistinguishable_ci": indist_ci,
            "selected": selected.label, "guard_flags": guards, "candidates": table, "B": B, "seed": seed}


# Кандидаты из файлов
def _parse_label(label: str) -> tuple[str, str | None, dict]:
    parts = label.split("|")
    model = parts[0].upper()
    encoder = parts[1] if model == "M3" else None
    fields = dict(p.split("=", 1) for p in parts if "=" in p)
    return model, encoder, fields


def recompute_command(cv_name: str) -> str:
    """Команда, которая заново делает сводку cv_name (cv_m1, cv_m3_<энкодер>, cv_m2)."""
    py = "venv\\Scripts\\python scripts\\"
    if cv_name.startswith("cv_m3_"):
        enc = cv_name[len("cv_m3_"):]
        return f"{py}relevance_encoders.py encode --encoder {enc}; {py}relevance_cv.py cv --model m3 --encoder {enc}"
    if cv_name == "cv_m2":
        return f"{py}relevance_bilstm.py cv"
    return f"{py}relevance_cv.py cv --model m1"


def load_candidates(summary_dir: Path, units: pd.DataFrame, sample: pd.DataFrame | None = None, *,
                    current: dict | None = None) -> list[Candidate]:
    """Кандидаты из сводок cv_m*.json и OOF oof_m*.json (смоуки пропускаются). Сводка и"""
    current = current if current is not None else rv.run_identity()
    unit_ids = units["unit_id"].astype(str).tolist()
    cands = []
    for cv_path in sorted(Path(summary_dir).glob("cv_m*.json")):
        if "smoke" in cv_path.stem:
            continue
        oof_path = cv_path.with_name(cv_path.name.replace("cv_", "oof_", 1))
        summary = json.loads(cv_path.read_text(encoding="utf-8"))
        oof = rcv.read_oof(oof_path)
        for what, ident in ((cv_path.name, summary.get("run_identity")), (oof_path.name, oof.get("run_identity"))):
            rv.require_current(ident, what, recompute_command(cv_path.stem), current=current)
        if oof["unit_ids"] != unit_ids:
            raise ValueError(f"{oof_path.name}: другие единицы или порядок")
        if sample is not None and oof["sample_unit_ids"] != sample["unit_id"].astype(str).tolist():
            raise ValueError(f"{oof_path.name}: другая выборка v5")
        choice = ((summary.get("long_texts") or {}).get("rule") or {}).get("choice", "a")
        for label, cfg in summary["configs"].items():
            model, encoder, fields = _parse_label(label)
            if model == "M3" and fields.get("long") != choice:
                continue
            res = oof["configs"][label]["result"]
            for v in rcv.PARALLEL_VARIANTS:
                dp = rcv.doc_predictions(units, res, v)
                cands.append(Candidate(label=f"{label}|par={v}", model=model, encoder=encoder,
                                       long=fields.get("long"), kw=fields["kw"], variant=v,
                                       cost_hours=float(cfg["v5_hours_estimate"]), pred=dp["pred"].to_numpy(),
                                       score=dp["score"].to_numpy(), result=res))
    return cands


# Анализ (п. 5) и списки (п. 8)
def low_score_positives(units: pd.DataFrame, res: rcv.CVResult, variant: str) -> dict:
    """
    On-topic документы с out-of-fold баллом ниже отсечки = максимум порогов фолдов
    конфигурации; распределение баллов on-topic и off-topic, разрезы, по фолдам.
    """
    dp = rcv.doc_predictions(units, res, variant)
    meta = units.drop_duplicates("doc_id_v3").set_index("doc_id_v3")
    cutoff = max(t[variant] for t in res.thresholds.values())
    pos = dp[dp["on_topic"]]
    below = pos[pos["score"] < cutoff].sort_values("score", kind="stable")
    rows = [{"doc_id": d, "layer": r["actor_type"], "source": r["label_source"], "lang_v5": r["lang_v5"],
             "word_count": int(meta.loc[d, "word_count_v5"]), "fold": int(r["fold"]),
             "score": round(float(r["score"]), 4), "score_platt": round(float(r["score_cal"]), 4),
             "fold_threshold": round(float(r["threshold"]), 4)} for d, r in below.iterrows()]
    edges = np.asarray(HIST_EDGES)
    hist = {lab: np.histogram(dp.loc[dp["on_topic"] == on, "score"], bins=edges)[0].astype(int).tolist()
            for lab, on in (("on_topic", True), ("off_topic", False))}
    return {
        "cutoff": round(float(cutoff), 4), "n_on": int(len(pos)), "n_below": int(len(below)), "below": rows,
        "quantiles":{str(q): round(float(pos["score"].quantile(q)), 4) for q in (0, 0.05, 0.1, 0.25, 0.5)},
        "histogram": {"edges": list(HIST_EDGES), **hist},
        "by_fold": {int(f): {"threshold": round(float(g["threshold"].iloc[0]), 4), "on_topic": int(g["on_topic"].sum()),
                             "on_below_cutoff": int((g["on_topic"] & (g["score"] < cutoff)).sum()),
                             "on_below_own_threshold": int((g["on_topic"] & ~g["pred"]).sum())}
                    for f, g in dp.groupby("fold")},
        "below_by_layer": below["actor_type"].value_counts().to_dict(),
        "below_by_source": below["label_source"].value_counts().to_dict(),
        "below_by_lang_v5": below["lang_v5"].value_counts().to_dict(),
    }


def _pick(ids: list, n: int, rng: np.random.Generator) -> list:
    ids = sorted(ids)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist()) if ids else []


def passed_lists(units: pd.DataFrame, sample: pd.DataFrame, res: rcv.CVResult, variant: str, *,
                 n: int = LIST_N, seed: int = rcv.SEED) -> dict:
    rng = np.random.default_rng(seed)
    dp = rcv.doc_predictions(units, res, variant)
    meta = units.drop_duplicates("doc_id_v3").set_index("doc_id_v3")
    off = [{"doc_id": d, "layer": meta.loc[d, "actor_type"], "source": meta.loc[d, "label_source"],
            "doc_type": meta.loc[d, "doc_type"], "lang_v5": meta.loc[d, "lang_v5"],
            "score": round(float(dp.loc[d, "score"]), 4), "fold_threshold": round(float(dp.loc[d, "threshold"]), 4),
            "text_150": str(meta.loc[d, "text"])[:SNIPPET]}
           for d in _pick(dp.index[~dp["on_topic"] & dp["pred"]].tolist(), n, rng)]
    flags = pd.DataFrame({f: s.astype(float) for f, s in rcv.sample_flags(sample, res, variant).items()}).mean(axis=1)
    s_meta = sample.drop_duplicates("doc_id_v3").set_index("doc_id_v3")
    nokw = s_meta["cell"].reindex(flags.index).str.endswith("|nokw")
    v5 = [{"doc_id": d, "layer": s_meta.loc[d, "actor_type"], "doc_type": s_meta.loc[d, "doc_type"],
           "lang_v5": s_meta.loc[d, "lang_v5"], "cell": s_meta.loc[d, "cell"],
           "share_of_folds_flagging": round(float(flags[d]), 2), "text_150": str(s_meta.loc[d, "text"])[:SNIPPET]}
          for d in _pick(flags.index[(flags >= 0.5) & nokw].tolist(), n, rng)]
    return {"offtopic_flagged": off, "offtopic_flagged_total": int((~dp["on_topic"] & dp["pred"]).sum()),
            "v5_nokw_flagged": v5, "v5_nokw_flagged_total": int(((flags >= 0.5) & nokw).sum()),
            "v5_nokw_sample_docs": int(nokw.sum())}


def run(out: Path) -> dict:
    identity = rv.run_identity()
    units, frames = rcv.build_training_units()
    sample, info = rcv.build_sample(units)
    cands = load_candidates(rv.TRAINING_DIR, units, sample, current=identity)
    docs = units.drop_duplicates("doc_id_v3").reset_index(drop=True)
    docs = docs.assign(w_R=docs["doc_id_v3"].map(frames["R"]))
    result = select(cands, docs)
    chosen = next(c for c in cands if c.label == result["selected"])
    # Списки и анализ низких баллов - тоже только G+R: метрик волны 2 до записи выбора нет.
    u_sel, r_sel = rcv.selection_view(units, chosen.result)
    summary = {"run_identity": identity, "inputs": sorted(p.name for p in rv.TRAINING_DIR.glob("cv_m*.json")
                                                          if "smoke" not in p.name),
               "candidates_n": len(cands), **result, "note": OPTIMISM_NOTE,
               "lists": passed_lists(u_sel, sample, r_sel, chosen.variant),
               "low_score_analysis": {c.label: low_score_positives(*rcv.selection_view(units, c.result), c.variant)
                                      for c in cands if c.encoder == LOW_SCORE_ENCODER}}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Отбор конфигурации по правилу п. 9")
    parser.add_argument("--out", type=Path, default=rv.TRAINING_DIR / "selection.json")
    args = parser.parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    summary = run(args.out)
    logger.info("Выбрана: {}; сводка {}", summary["selected"], args.out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
