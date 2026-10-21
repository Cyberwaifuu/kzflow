from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import relevance_v0 as rv
import training_labels as TL

PARALLEL_VARIANTS: tuple[str, ...] = ("mean", "ru")
KW_SETS: tuple[str, ...] = tuple(rv.KEYWORD_SETS)
RECALL_TARGET: float = 0.90
FIXED_THRESHOLD: float = 0.5  # вторичная колонка macro-F1 (ревью checkpoint 2, п. 8)
INNER_SPLITS: int = 5
SEED: int = 42
BOOTSTRAP_B: int = 1000
LONG_VARIANTS: tuple[str, ...] = ("a", "b", "c")
# Правило выбора варианта длинных текстов (ревью checkpoint 1, п. 6) считается на
# наборе "self" (= прежнее «без parent_keyword_pass») - объявлено до результатов.
LONG_RULE_KW: str = "self"
MEMORY_LIMIT_MB: float = 2.6 * 1024
# Источники, по которым считаются метрики сводок CV и отбор (уточнение правила п. 9, автор 2026-10-21):
# «все размеченные документы» правила - G+R; волна 2 - независимая проверка выбранной конфигурации.
SELECTION_SOURCES: tuple[str, ...] = ("gold", "recall")
DRY_RUN_KW: str = "self"
V5_SAMPLE_PER_CELL: int = 300
V5_SAMPLE_SEED: int = 42
V5_SAMPLE_COLUMNS: tuple[str, ...] = ("doc_id", "actor_type", "source", "language", "text", "word_count",
                                      "n_keywords_self", "parent_keyword_pass", "keyword_pass", "build_run_id")


# 1. Модели и входы
def make_m1(kw: str) -> Pipeline:
    """M1: TF-IDF [+ ключевые признаки набора kw] -> LR, class_weight balanced."""
    return Pipeline([("features", rv.make_transformer(**rv.KEYWORD_SETS[kw])),
                     ("clf", LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear"))])


def make_m3() -> Pipeline:
    """M3: StandardScaler -> LR, class_weight balanced. / M3 пайплайны."""
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                                max_iter=5000))])


def m1_inputs(units: pd.DataFrame, kw: str) -> pd.DataFrame:
    """Входы M1 - только разрешённые колонки набора kw (rv.feature_frame)."""
    return rv.feature_frame(units, **rv.KEYWORD_SETS[kw])


def keyword_columns(units: pd.DataFrame, kw: str) -> np.ndarray:
    """log1p(n_keywords_self) [+ parent_keyword_pass] по набору kw; "none" - 0 колонок."""
    flags = rv.KEYWORD_SETS[kw]
    ff = rv.feature_frame(units, **flags)
    cols = []
    if flags["with_self"]:
        cols.append(np.log1p(ff["n_keywords_self"].to_numpy(dtype=float)))
    if flags["with_parent"]:
        cols.append(ff["parent_keyword_pass"].to_numpy(dtype=float))
    return np.column_stack(cols) if cols else np.zeros((len(units), 0))


def n_keyword_features(kw: str) -> int:
    return int(sum(rv.KEYWORD_SETS[kw].values()))


def m3_inputs(emb: np.ndarray, units: pd.DataFrame, kw: str) -> np.ndarray:
    """Эмбеддинг единицы + ключевые признаки набора kw. / Эмбеддинг + кілт сөздер."""
    if len(emb) != len(units):
        raise ValueError(f"эмбеддингов {len(emb)} ≠ единиц {len(units)}")
    return np.hstack([emb.astype(np.float64), keyword_columns(units, kw)])


# 2. Фолды, обучение, порог
def train_mask(units: pd.DataFrame, fold: int) -> np.ndarray:
    """Строки обучающего фолда: все, кроме внешнего фолда fold. / Оқу фолды."""
    return (units["fold"] != fold).to_numpy()


def inner_folds(units: pd.DataFrame, n_splits: int = INNER_SPLITS, seed: int = SEED) -> np.ndarray:
    """
    Внутренние фолды единиц обучающего фолда: StratifiedGroupKFold по ключу
    fold_strata документа (метка|источник|слой со слиянием) и группе. С волной 2 - правило
    """
    docs = units.drop_duplicates("doc_id_v3")
    strata_fn = TL.fold_strata if (docs["label_source"] == "wave2").any() else rv.fold_strata
    key, _ = strata_fn(docs)
    y = units["doc_id_v3"].map(dict(zip(docs["doc_id_v3"], key))).to_numpy()
    out = np.full(len(units), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(units)), y, units["group"].to_numpy())):
        out[test] = i
    return out


def take(X, idx: np.ndarray):
    """Строки X по позициям. / X жолдары."""
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def fit_model(model, X, y):
    """Единственное место обучения M1/M3: fit(X, y), без весов документов."""
    return model.fit(X, y)


def predict(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def doc_scores(units: pd.DataFrame, p, variant: str) -> pd.Series:
    """
    Балл документа (индекс doc_id_v3, порядок первого появления): единица без
    половины - её балл; parallel - "mean" (среднее половин kz и ru) или "ru".
    """
    if variant not in PARALLEL_VARIANTS:
        raise ValueError(f"неизвестный вариант parallel: {variant}")
    p = np.asarray(p, dtype=float)
    if len(p) != len(units):
        raise ValueError(f"баллов {len(p)} ≠ единиц {len(units)}")
    if units.empty:
        return pd.Series(dtype=float)
    df = pd.DataFrame({"doc": units["doc_id_v3"].to_numpy(), "half": units["half"].to_numpy(), "p": p})
    single = df[df["half"] == ""].set_index("doc")["p"]
    halves = df[df["half"] != ""].pivot(index="doc", columns="half", values="p")
    if not halves.empty and (set(halves.columns) != {"kz", "ru"} or halves.isna().any().any()):
        raise ValueError("parallel-документ без пары половин kz + ru")
    par = (halves.mean(axis=1) if variant == "mean" else halves["ru"]) if not halves.empty else pd.Series(dtype=float)
    out = pd.concat([single, par])
    if out.index.duplicated().any():
        raise ValueError("документ и как целый, и как половины")
    return out.reindex(pd.unique(df["doc"]))


def doc_labels(units: pd.DataFrame) -> pd.Series:
    return units.drop_duplicates("doc_id_v3").set_index("doc_id_v3")["on_topic"].astype(bool)


def choose_threshold(scores, on_topic, target: float = RECALL_TARGET) -> float:
    """
    Наибольший порог t, при котором доля on-topic с баллом >= t не меньше target
    (без весов). / Толықтығы >= target болатын ең үлкен шек.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(on_topic, dtype=bool)
    pos = np.sort(s[y])[::-1]
    if len(pos) == 0:
        raise ValueError("нет on-topic: порог не определён")
    k = max(1, int(np.ceil(target * len(pos) - 1e-9)))
    return float(pos[k - 1])


def _logit(s) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def platt_fit(scores, y) -> tuple[float, float]:
    """Platt: LR на logit(балла) -> (a, b). / Platt калибрлеуі."""
    lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
    lr.fit(_logit(scores).reshape(-1, 1), np.asarray(y, dtype=bool))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt_apply(scores, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * _logit(scores) + b)))


def thresholds_and_platt(units: pd.DataFrame, scores: np.ndarray) -> tuple[dict, dict]:
    """
    По OOF-баллам единиц обучающего фолда: порог для каждого варианта parallel
    (по документам) и для единиц ("unit"); Platt для каждого варианта.
    """
    thr, platt = {}, {}
    for v in PARALLEL_VARIANTS:
        ds = doc_scores(units, scores, v)
        y = doc_labels(units).reindex(ds.index)
        thr[v] = choose_threshold(ds, y)
        platt[v] = platt_fit(ds.to_numpy(), y.to_numpy())
    thr["unit"] = choose_threshold(scores, units["on_topic"])
    return thr, platt


@dataclass
class CVResult:
    unit_oof: np.ndarray
    thresholds: dict
    platt: dict
    models: dict | None = None
    sample_scores: dict | None = None
    sample_seconds: dict | None = None


def run_cv(units: pd.DataFrame, X, make_model, *, sample_X=None, inner_splits: int = INNER_SPLITS,
           seed: int = SEED, keep_models: bool = False) -> CVResult:
    """Вложенная CV для M1/M3. make_model() - новая необученная модель (Pipeline)."""
    units = units.reset_index(drop=True)
    y = units["on_topic"].to_numpy(dtype=bool)
    oof = np.full(len(units), np.nan)
    thresholds, platt, models, sample_scores, sample_seconds = {}, {}, {}, {}, {}
    for f in sorted(units["fold"].unique()):
        f = int(f)
        tr_idx = np.flatnonzero(train_mask(units, f))
        te_idx = np.flatnonzero((units["fold"] == f).to_numpy())
        u_tr = units.iloc[tr_idx].reset_index(drop=True)
        inner = inner_folds(u_tr, inner_splits, seed)
        inner_oof = np.full(len(u_tr), np.nan)
        for j in range(inner_splits):
            model = fit_model(make_model(), take(X, tr_idx[inner != j]), y[tr_idx[inner != j]])
            inner_oof[inner == j] = predict(model, take(X, tr_idx[inner == j]))
        thresholds[f], platt[f] = thresholds_and_platt(u_tr, inner_oof)
        final = fit_model(make_model(), take(X, tr_idx), y[tr_idx])
        oof[te_idx] = predict(final, take(X, te_idx))
        if sample_X is not None:
            t0 = time.time()
            sample_scores[f] = predict(final, sample_X)
            sample_seconds[f] = time.time() - t0
        if keep_models:
            models[f] = final
    if np.isnan(oof).any():
        raise ValueError("OOF: не все единицы получили прогноз")
    return CVResult(oof, thresholds, platt, models if keep_models else None,
                    sample_scores if sample_X is not None else None,
                    sample_seconds if sample_X is not None else None)


def final_thresholds(units: pd.DataFrame, X, make_model, *, inner_splits: int = INNER_SPLITS,
                     seed: int = SEED) -> dict:
    """
    Порог модели, обученной на всех 620: то же правило по внутренней CV на всех
    единицах (§6 постановки) - рядом с разбросом по фолдам.
    """
    units = units.reset_index(drop=True)
    y = units["on_topic"].to_numpy(dtype=bool)
    inner = inner_folds(units, inner_splits, seed)
    oof = np.full(len(units), np.nan)
    for j in range(inner_splits):
        idx_fit, idx_pred = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        oof[idx_pred] = predict(fit_model(make_model(), take(X, idx_fit), y[idx_fit]), take(X, idx_pred))
    return thresholds_and_platt(units, oof)[0]


# 3. Фиксированная выборка v5
def cell_of(layer, keyword_pass) -> str:
    """Ячейка выборки: слой x keyword_pass. / Үлгі ұяшығы."""
    return f"{layer}|{'kw' if bool(keyword_pass) else 'nokw'}"


def stratified_pick(meta: pd.DataFrame, per_cell: int, seed: int, exclude=()) -> pd.DataFrame:
    """
    По per_cell документов из каждой ячейки (meta: doc_id, cell), без exclude; не
    зависит от порядка строк meta (сначала сортировка по doc_id).
    """
    pool = meta[~meta["doc_id"].isin(set(exclude))].sort_values("doc_id", kind="stable").reset_index(drop=True)
    picked = pool.sample(frac=1.0, random_state=seed).groupby("cell", sort=True).head(per_cell)
    return picked.sort_values(["cell", "doc_id"], kind="stable").reset_index(drop=True)


def poststratified_share(flags, cells, cell_n: dict) -> float:
    """Доля с флагом, перевзвешенная к размерам ячеек в v5 (Σ доля_c * N_c / Σ N_c)."""
    df = pd.DataFrame({"flag": np.asarray(flags, dtype=bool), "cell": np.asarray(cells)})
    shares = df.groupby("cell")["flag"].mean()
    missing = sorted(set(shares.index) - set(cell_n))
    if missing:
        raise ValueError(f"ячейки без размера в v5: {missing}")
    n = pd.Series({c: float(cell_n[c]) for c in shares.index})
    return float((shares * n).sum() / n.sum())


def v5_sample(exclude) -> tuple[pd.DataFrame, dict]:
    meta = pq.read_table(rv.V5_PATH, columns=["doc_id", "actor_type", "keyword_pass", "language"]).to_pandas()
    meta["cell"] = [cell_of(a, k) for a, k in zip(meta["actor_type"], meta["keyword_pass"])]
    pool = meta[~meta["doc_id"].isin(set(exclude))]
    cell_docs = pool["cell"].value_counts().astype(int).to_dict()
    cell_units = (pool["cell"].value_counts() + pool[pool["language"] == "parallel"]["cell"].value_counts()
                  .reindex(pool["cell"].unique(), fill_value=0)).astype(int).to_dict()
    picked = stratified_pick(meta[["doc_id", "cell"]], V5_SAMPLE_PER_CELL, V5_SAMPLE_SEED, exclude)
    docs = pq.read_table(rv.V5_PATH, columns=list(V5_SAMPLE_COLUMNS),
                         filters=pc.field("doc_id").isin(picked["doc_id"].tolist())).to_pandas()
    docs = docs.merge(picked, on="doc_id").sort_values(["cell", "doc_id"]).reset_index(drop=True)
    docs = docs.rename(columns={"doc_id": "doc_id_v3", "language": "lang_v5", "source": "doc_type"})
    info = {"per_cell": V5_SAMPLE_PER_CELL, "seed": V5_SAMPLE_SEED, "docs": len(docs),
            "docs_by_cell": docs["cell"].value_counts().astype(int).to_dict(),
            "v5_docs_by_cell": cell_docs, "v5_units_by_cell": cell_units,
            "build_run_id": sorted(docs["build_run_id"].unique().tolist())}
    return docs, info


def release_memory() -> None:
    """После чтения v5: сборка мусора и возврат свободной памяти пула pyarrow ОС."""
    import gc

    import pyarrow as pa

    gc.collect()
    pa.default_memory_pool().release_unused()


def sample_units(docs: pd.DataFrame) -> pd.DataFrame:
    """Единицы выборки: parallel -> две половины (как у размеченных)."""
    return rv.expand_parallel(docs).reset_index(drop=True)


def sample_flags(sample: pd.DataFrame, res: CVResult, variant: str) -> dict[int, pd.Series]:
    """Документы выборки выше порога каждого фолда (балл финальной модели фолда)."""
    out = {}
    for f in sorted(res.sample_scores):
        ds = doc_scores(sample, res.sample_scores[f], variant)
        out[f] = ds >= res.thresholds[f][variant]
    return out


# 4. Метрики / Метрикалар
def binary_metrics(y, pred, w=None) -> dict:
    """Матрица ошибок и F1 по обоим классам (zero_division = 0). / Метрикалар."""
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    if len(y) != len(pred):
        raise ValueError(f"длины {len(y)} ≠ {len(pred)}")
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    tp, fp = float(w[y & pred].sum()), float(w[~y & pred].sum())
    fn, tn = float(w[y & ~pred].sum()), float(w[~y & ~pred].sum())

    def ratio(a, b):
        return a / b if b > 0 else 0.0

    def f1(p, r):
        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    p_on, r_on = ratio(tp, tp + fp), ratio(tp, tp + fn)
    p_off, r_off = ratio(tn, tn + fn), ratio(tn, tn + fp)
    f_on, f_off = f1(p_on, r_on), f1(p_off, r_off)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision_on": p_on, "recall_on": r_on,
            "f1_on": f_on, "f1_off": f_off, "macro_f1": (f_on + f_off) / 2}


def average_precision(y, s, w=None) -> float:
    y = np.asarray(y, dtype=bool)
    if not y.any():
        return float("nan")
    return float(average_precision_score(y, s, sample_weight=w))


def k_of_k(y, is_recall, pred) -> tuple[int, int]:
    """(пойманные, все) on-topic из keyword-отвергнутых. / k/K."""
    y, r, p = (np.asarray(a, dtype=bool) for a in (y, is_recall, pred))
    return int((y & r & p).sum()), int((y & r).sum())


def brier(y, s) -> float:
    return float(np.mean((np.asarray(s, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def _bins(s, bins: int) -> np.ndarray:
    return np.minimum((np.asarray(s, dtype=float) * bins).astype(int), bins - 1)


def ece(y, s, bins: int = 10) -> float:
    """Ожидаемая ошибка калибровки по равным бинам [0, 1]. / ECE."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    b = _bins(s, bins)
    return float(sum((b == k).mean() * abs(s[b == k].mean() - y[b == k].mean())
                     for k in range(bins) if (b == k).any()))


def reliability(y, s, bins: int = 10) -> list[dict]:
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    b = _bins(s, bins)
    return [{"bin": f"{k / bins:.1f}-{(k + 1) / bins:.1f}", "n": int((b == k).sum()),
             "mean_pred": round(float(s[b == k].mean()), 3), "observed": round(float(y[b == k].mean()), 3)}
            for k in range(bins) if (b == k).any()]


def bootstrap_stats(rows: pd.DataFrame, stat, *, B: int = BOOTSTRAP_B, seed: int = SEED,
                    strata_col: str = "label_source", group_col: str = "group") -> np.ndarray:
    """
    Бутстрэп по группам внутри страт: в каждой страте группы тянутся с возвращением
    (столько же, сколько их есть), строки группы идут вместе. stat(idx) получает
    """
    rng = np.random.default_rng(seed)
    plans = []
    strata = rows[strata_col].to_numpy()
    groups = rows[group_col].to_numpy()
    for s in pd.unique(strata):
        pos = np.flatnonzero(strata == s)
        codes, uniq = pd.factorize(groups[pos])
        plans.append([pos[codes == g] for g in range(len(uniq))])
    out = []
    for _ in range(B):
        parts = []
        for members in plans:
            for g in rng.integers(0, len(members), len(members)):
                parts.append(members[g])
        out.append(stat(np.concatenate(parts)))
    return np.asarray(out, dtype=float)


def ci(values: np.ndarray) -> list[float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else [None, None]


def paired_ap_diff(y, s_a, s_b, groups, strata, *, B: int = BOOTSTRAP_B, seed: int = SEED) -> dict:
    """
    Парная разность AP(b) - AP(a) на одних и тех же единицах; CI - бутстрэп групп
    внутри страт. / Жұптасқан AP айырмасы.
    """
    y, s_a, s_b = np.asarray(y, dtype=bool), np.asarray(s_a, dtype=float), np.asarray(s_b, dtype=float)
    rows = pd.DataFrame({"group": np.asarray(groups), "label_source": np.asarray(strata)})

    def diff(idx):
        if not y[idx].any():
            return np.nan
        return average_precision(y[idx], s_b[idx]) - average_precision(y[idx], s_a[idx])

    stats = bootstrap_stats(rows, diff, B=B, seed=seed)
    stats = stats[~np.isnan(stats)]
    point = average_precision(y, s_b) - average_precision(y, s_a)
    return {"diff": float(point), "lo": float(np.percentile(stats, 2.5)),
            "hi": float(np.percentile(stats, 97.5)), "B_used": int(len(stats))}


def choose_long_variant(lo: dict, cost: dict, fits_memory: dict) -> str:
    """Правило ревью (п. 6), зафиксировано до результатов: (a), если ни у (b), ни у (c)"""
    qualified = [v for v in ("b", "c") if lo[v] > 0]
    if not qualified:
        return "a"
    if len(qualified) == 1:
        return qualified[0]
    pool = [v for v in qualified if fits_memory[v]] or qualified
    return min(pool, key=lambda v: cost[v])


# 5. Оценка конфигурации
def _r(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def _metrics_row(d: pd.DataFrame) -> dict:
    m = binary_metrics(d["on_topic"], d["pred"])
    return {"n": int(len(d)), "n_on": int(d["on_topic"].sum()), "precision_on": _r(m["precision_on"]),
            "recall_on": _r(m["recall_on"]), "f1_on": _r(m["f1_on"]), "macro_f1": _r(m["macro_f1"]),
            "ap": _r(average_precision(d["on_topic"], d["score"]))}


def doc_predictions(units: pd.DataFrame, res: CVResult, variant: str) -> pd.DataFrame:
    """Документы с баллом, порогом своего фолда, прогнозом и калиброванным баллом."""
    docs = units.drop_duplicates("doc_id_v3").set_index("doc_id_v3")
    docs = docs[["on_topic", "label_source", "actor_type", "lang_v5", "label_confidence", "group", "fold"]].copy()
    docs["score"] = doc_scores(units, res.unit_oof, variant).reindex(docs.index)
    docs["threshold"] = docs["fold"].map(lambda f: res.thresholds[f][variant])
    docs["pred"] = docs["score"] >= docs["threshold"]
    docs["score_cal"] = [float(platt_apply([s], *res.platt[f][variant])[0])
                         for s, f in zip(docs["score"], docs["fold"])]
    return docs


def evaluate(units: pd.DataFrame, res: CVResult, variant: str, frames: dict[str, pd.Series], *,
             sample: tuple[pd.DataFrame, dict] | None = None, B: int = BOOTSTRAP_B, seed: int = SEED) -> dict:
    docs = doc_predictions(units, res, variant)
    docs = docs[docs["label_source"].isin(SELECTION_SOURCES)]
    y = docs["on_topic"].to_numpy(dtype=bool)
    pred = docs["pred"].to_numpy(dtype=bool)
    rows = docs.reset_index()

    def stat_unweighted(idx):
        m = binary_metrics(y[idx], pred[idx])
        return [m["macro_f1"], m["precision_on"], m["recall_on"]]

    boot = bootstrap_stats(rows, stat_unweighted, B=B, seed=seed)
    m = binary_metrics(y, pred)
    out = {
        "variant": variant, "n_docs": int(len(docs)),
        "thresholds_by_fold": {int(f): round(res.thresholds[f][variant], 4) for f in sorted(res.thresholds)},
        "unweighted": {"macro_f1": _r(m["macro_f1"]), "macro_f1_ci": ci(boot[:, 0]),
                       "precision_on": _r(m["precision_on"]), "precision_on_ci": ci(boot[:, 1]),
                       "recall_on": _r(m["recall_on"]), "recall_on_ci": ci(boot[:, 2]),
                       "f1_on": _r(m["f1_on"]), "ap": _r(average_precision(y, docs["score"])),
                       "confusion": {k: int(m[k]) for k in ("tp", "fp", "fn", "tn")}},
        "precision_on_by_fold": {int(f): _r(binary_metrics(g["on_topic"], g["pred"])["precision_on"])
                                 for f, g in docs.groupby("fold")},
        "macro_f1_at_0.5": _r(binary_metrics(y, docs["score"] >= FIXED_THRESHOLD)["macro_f1"]),
    }
    for name, w_all in frames.items():
        sel = docs.index.isin(w_all.index)
        d = docs[sel]
        w = w_all.reindex(d.index).to_numpy(dtype=float)
        yy, pp = d["on_topic"].to_numpy(dtype=bool), d["pred"].to_numpy(dtype=bool)

        def stat_w(idx, yy=yy, pp=pp, w=w):
            mw = binary_metrics(yy[idx], pp[idx], w[idx])
            return [mw["macro_f1"], mw["precision_on"], mw["recall_on"],
                    float((w[idx] * pp[idx]).sum() / w[idx].sum()),
                    float((w[idx] * (pp[idx] & ~yy[idx])).sum() / w[idx].sum())]

        bw = bootstrap_stats(d.reset_index(), stat_w, B=B, seed=seed)
        mw = binary_metrics(yy, pp, w)
        out[f"frame_{name}"] = {
            "n": int(sel.sum()), "macro_f1": _r(mw["macro_f1"]), "macro_f1_ci": ci(bw[:, 0]),
            "precision_on": _r(mw["precision_on"]), "precision_on_ci": ci(bw[:, 1]),
            "recall_on": _r(mw["recall_on"]), "recall_on_ci": ci(bw[:, 2]),
            "flagged_share": _r((w * pp).sum() / w.sum()), "flagged_share_ci": ci(bw[:, 3]),
            "fp_share": _r((w * (pp & ~yy)).sum() / w.sum()), "fp_share_ci": ci(bw[:, 4])}
    is_rec = (docs["label_source"] == "recall").to_numpy()
    conf3 = (docs["label_confidence"] == 3).to_numpy()
    out["k_of_K"] = list(k_of_k(y, is_rec, pred))
    out["k_of_K_conf3"] = list(k_of_k(y & conf3, is_rec, pred))
    out["recall_sample_offtopic_flagged"] = [int((is_rec & ~y & pred).sum()), int((is_rec & ~y).sum())]
    if sample is not None and res.sample_scores is not None:
        s_units, cell_n = sample
        cells = s_units.drop_duplicates("doc_id_v3").set_index("doc_id_v3")["cell"]
        flags = sample_flags(s_units, res, variant)
        by_fold = {f: _r(poststratified_share(fl.to_numpy(), cells.reindex(fl.index).to_numpy(), cell_n))
                   for f, fl in flags.items()}
        per_cell = pd.DataFrame({f: fl.astype(float) for f, fl in flags.items()}).mean(axis=1)
        out["v5_sample"] = {"share_by_fold": by_fold,
                            "share_mean": _r(np.mean(list(by_fold.values()))),
                            "share_min": min(by_fold.values()), "share_max": max(by_fold.values()),
                            "share_by_cell": {c: _r(per_cell[cells.reindex(per_cell.index) == c].mean())
                                              for c in sorted(cells.unique())}}
    out["by_layer"] = {k: _metrics_row(g) for k, g in docs.groupby("actor_type")}
    out["by_lang_v5"] = {k: _metrics_row(g) for k, g in docs.groupby("lang_v5")}
    out["by_source"] = {k: _metrics_row(g) for k, g in docs.groupby("label_source")}
    out["calibration"] = {
        "brier_raw": _r(brier(y, docs["score"])), "brier_platt": _r(brier(y, docs["score_cal"])),
        "ece_raw": _r(ece(y, docs["score"])), "ece_platt": _r(ece(y, docs["score_cal"])),
        "reliability_raw": reliability(y, docs["score"]),
        "reliability_platt": reliability(y, docs["score_cal"]),
    }
    return out


def parallel_halves(units: pd.DataFrame, res: CVResult) -> dict:
    """Вероятности половин parallel рядом (только SELECTION_SOURCES): средние, разность, где kz > ru."""
    keep = ((units["half"] != "") & units["label_source"].isin(SELECTION_SOURCES)).to_numpy()
    par = units[keep].assign(p=res.unit_oof[keep])
    wide = par.pivot(index="doc_id_v3", columns="half", values="p")
    lab = doc_labels(units).reindex(wide.index)
    diff = wide["kz"] - wide["ru"]
    return {"docs": int(len(wide)), "mean_kz": _r(wide["kz"].mean()), "mean_ru": _r(wide["ru"].mean()),
            "mean_diff_kz_minus_ru": _r(diff.mean()), "kz_gt_ru": int((diff > 0).sum()),
            "max_abs_diff": _r(diff.abs().max()),
            "mean_diff_on": _r(diff[lab].mean()), "mean_diff_off": _r(diff[~lab].mean())}


def unit_metrics(units: pd.DataFrame, res: CVResult, mask: np.ndarray) -> dict:
    """Метрики единиц (длинные тексты) по SELECTION_SOURCES: AP, macro-F1 и полнота при пороге единиц."""
    mask = np.asarray(mask, dtype=bool) & units["label_source"].isin(SELECTION_SOURCES).to_numpy()
    thr = units["fold"].map(lambda f: res.thresholds[f]["unit"]).to_numpy()
    y = units["on_topic"].to_numpy(dtype=bool)[mask]
    s = res.unit_oof[mask]
    m = binary_metrics(y, s >= thr[mask])
    return {"n": int(mask.sum()), "n_on": int(y.sum()), "ap": _r(average_precision(y, s)),
            "macro_f1": _r(m["macro_f1"]), "recall_on": _r(m["recall_on"]),
            "unit_threshold_by_fold": {int(f): round(t["unit"], 4) for f, t in res.thresholds.items()}}


def keyword_evidence(units: pd.DataFrame) -> dict:
    """Ключевые признаки x источник выборки по документам (проверка ревью п. 7): есть"""
    docs = units.drop_duplicates("doc_id_v3")
    self_pos = docs["n_keywords_self"].astype(int) > 0
    parent = docs["parent_keyword_pass"].astype("boolean").fillna(False).astype(bool)
    table = {}
    for src, g in docs.groupby("label_source"):
        s, p = self_pos[g.index], parent[g.index]
        table[src] = {"docs": int(len(g)), "self_only": int((s & ~p).sum()), "parent_only": int((~s & p).sum()),
                      "both": int((s & p).sum()), "neither": int((~s & ~p).sum())}
    none_gold = docs[(docs["label_source"] == "gold") & ~self_pos & ~parent]
    return {"by_source": table,
            "gold_without_keyword_evidence": [{"doc_id": d, "on_topic": bool(o)}
                                              for d, o in zip(none_gold["doc_id_v3"], none_gold["on_topic"])]}


# 6. OOF-файлы и стоимость
def oof_record(res: CVResult, final_thr: dict | None) -> dict:
    """Всё, что нужно отбору и отчёту без переобучения: OOF, пороги, Platt, выборка."""
    return {"unit_oof": [float(x) for x in res.unit_oof],
            "thresholds": {str(f): t for f, t in res.thresholds.items()},
            "platt": {str(f): {v: list(ab) for v, ab in p.items()} for f, p in res.platt.items()},
            "final_thresholds": final_thr,
            "sample_scores": ({str(f): [float(x) for x in s] for f, s in res.sample_scores.items()}
                              if res.sample_scores is not None else None),
            "sample_seconds": ({str(f): round(s, 3) for f, s in res.sample_seconds.items()}
                               if res.sample_seconds is not None else None)}


def write_oof(path: Path, identity: dict, units: pd.DataFrame, sample: pd.DataFrame | None,
              records: dict[str, dict]) -> None:
    """OOF всех конфигураций одного прогона: JSON, атомарно. / OOF файлы."""
    obj = {"run_identity": identity, "unit_ids": units["unit_id"].astype(str).tolist(),
           "sample_unit_ids": sample["unit_id"].astype(str).tolist() if sample is not None else None,
           "configs": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_oof(path: Path) -> dict:
    """OOF-файл; результаты конфигураций - как CVResult (фолды - int)."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    for rec in obj["configs"].values():
        rec["result"] = CVResult(
            np.asarray(rec["unit_oof"]), {int(f): t for f, t in rec["thresholds"].items()},
            {int(f): {v: tuple(ab) for v, ab in p.items()} for f, p in rec["platt"].items()},
            sample_scores=({int(f): np.asarray(s) for f, s in rec["sample_scores"].items()}
                           if rec.get("sample_scores") else None))
    return obj


def v5_hours_from_sample(seconds: float, sample: pd.DataFrame, info: dict) -> float:
    """
    Часы скоринга всего v5 по времени на единицу выборки (без постстратификации по
    длине: выборка перепредставляет длинные посты, оценка сверху).
    """
    units_v5 = sum(info["v5_units_by_cell"].values())
    return float(seconds / max(1, len(sample)) * units_v5 / 3600)


# 7. Данные и запуск
def labelled_units(labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """645 единиц (620 документов, parallel -> половины) с фолдами и группами."""
    labels = rv.load_labels() if labels is None else labels
    joined = rv.join_v5(labels).assign(fold=rv.make_folds(labels).values, group=rv.group_ids(labels).values)
    return rv.expand_parallel(joined).reset_index(drop=True)


def build_units() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """
    645 единиц с фолдами и группами и веса рамок G и R по doc_id_v3 - отдельно от
    единиц (в обучение не попадают). / Бірліктер және салмақтар.
    """
    labels = rv.load_labels()
    units = labelled_units(labels)
    wg = rv.frame_g_weights(labels, rv.frame_g_inclusion())
    wr = rv.frame_r_weights(labels)
    frames = {"G": pd.Series(wg.to_numpy(), index=labels.loc[wg.index, "doc_id_v3"].to_numpy()),
              "R": pd.Series(wr.to_numpy(), index=labels.loc[wr.index, "doc_id_v3"].to_numpy())}
    return units, frames


def _training_units_from(labels: pd.DataFrame) -> pd.DataFrame:
    joined = rv.join_v5(labels).assign(fold=TL.make_folds(labels).values, group=TL.near_dup_groups(labels).values)
    return rv.expand_parallel(joined).reset_index(drop=True)


def training_units() -> pd.DataFrame:
    """
    Единицы меток для обучения (gold, recall, волна 2 по манифесту; parallel -> половины) с фолдами
    и группами почти-дубликатов по трём файлам (training_labels). / Оқыту белгілерінің бірліктері.
    """
    return _training_units_from(TL.load_training_labels())


def build_training_units() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Единицы меток для обучения и веса рамок G и R по doc_id_v3 (рамки сводок CV). Веса W -"""
    labels = TL.load_training_labels()
    units = _training_units_from(labels)
    wg = rv.frame_g_weights(labels, rv.frame_g_inclusion())
    wr = rv.frame_r_weights(labels)
    frames = {"G": pd.Series(wg.to_numpy(), index=labels.loc[wg.index, "doc_id_v3"].to_numpy()),
              "R": pd.Series(wr.to_numpy(), index=labels.loc[wr.index, "doc_id_v3"].to_numpy())}
    return units, frames


def frame_w(units: pd.DataFrame) -> pd.Series:
    """Вес дизайна волны 2 (1/π) по doc_id_v3; пропуск или вес <= 0 - ошибка. / W салмақтары."""
    docs = units.drop_duplicates("doc_id_v3")
    w = docs.loc[docs["label_source"] == "wave2"].set_index("doc_id_v3")["design_weight"].astype(float)
    if w.isna().any() or (w <= 0).any():
        raise ValueError(f"веса дизайна волны 2: пропусков или ≤ 0 — {int(w.isna().sum() + (w <= 0).sum())}")
    return w.rename("weight")


def selection_view(units: pd.DataFrame, res: CVResult) -> tuple[pd.DataFrame, CVResult]:
    """Единицы SELECTION_SOURCES и их OOF; пороги, Platt и выборка v5 - те же. / Таңдау көрінісі."""
    keep = units["label_source"].isin(SELECTION_SOURCES).to_numpy()
    view = CVResult(res.unit_oof[keep], res.thresholds, res.platt, res.models, res.sample_scores, res.sample_seconds)
    return units[keep].reset_index(drop=True), view


def _counts(s: pd.Series) -> dict:
    return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}


def _doc_counters(units: pd.DataFrame) -> dict:
    docs = units.drop_duplicates("doc_id_v3")
    return {"docs": int(len(docs)), "units": int(len(units)), "on_topic_docs": int(docs["on_topic"].sum()),
            "parallel_docs": int((docs["lang_v5"] == "parallel").sum()),
            "wave2_units": int((units["label_source"] == "wave2").sum()),
            "docs_by_source": _counts(docs["label_source"]), "by_layer": _counts(docs["actor_type"]),
            "by_lang_v5": _counts(docs["lang_v5"]),
            "on_topic_by_source": {str(s): int(g["on_topic"].sum()) for s, g in docs.groupby("label_source")},
            "by_source_layer_lang": {f"{s}|{lay}|{lang}": int(n) for (s, lay, lang), n in
                                     docs.groupby(["label_source", "actor_type", "lang_v5"]).size().items()},
            "nulls": {c: int(units[c].isna().sum()) for c in ("text", "label_topic", "lang_v5", "layer",
                                                               "n_keywords_self")}}


def dry_subset(units: pd.DataFrame, n_docs: int, seed: int = SEED) -> pd.DataFrame:
    """
    n_docs документов (их единицы целиком), пропорционально источник x on-topic, не меньше 2 в
    ячейке; фолды - с полных данных. / Пропорционалды ішкі таңдау.
    """
    docs = units.drop_duplicates("doc_id_v3")
    cells = {k: sorted(g["doc_id_v3"]) for k, g in docs.groupby(["label_source", "on_topic"])}
    take = {k: max(2, int(np.floor(n_docs * len(v) / len(docs)))) for k, v in cells.items()}
    while sum(take.values()) > n_docs:
        take[max(take, key=take.get)] -= 1
    rng = np.random.default_rng(seed)
    picked = [d for k, v in sorted(cells.items()) for d in rng.choice(v, min(take[k], len(v)), replace=False)]
    return units[units["doc_id_v3"].isin(picked)].reset_index(drop=True)


def dry_run(n_docs: int, out_path: Path, *, seed: int = SEED) -> dict:
    """
    Пробный прогон шага 5: метки для обучения -> единицы и рамки -> подвыборка n_docs документов ->
    CV M1 (kw=DRY_RUN_KW) -> вид отбора. Пишет только счётчики - строки на входе и выходе по файлу,
    """
    t0 = time.time()
    units, frames = build_training_units()
    out = {"run_identity": rv.run_identity(), "rule": "dry run: counters only, no quality metrics (owner, 2026-10-21)",
           "manifest": TL.MANIFEST_PATH.relative_to(rv.PROJECT_ROOT).as_posix(), "units_full": _doc_counters(units),
           "folds_full": {"docs_by_fold": _counts(units.drop_duplicates("doc_id_v3")["fold"]),
                          "groups_or_docs_split": len(rv.group_violations(units))},
           "frames_full": {"G_docs": int(len(frames["G"])), "R_docs": int(len(frames["R"])),
                           "W_docs": int(len(frame_w(units)))}}
    sub = dry_subset(units, n_docs, seed)
    out["subset"] = {**_doc_counters(sub), "docs_by_fold": _counts(sub.drop_duplicates("doc_id_v3")["fold"])}
    t1 = time.time()
    res = run_cv(sub, m1_inputs(sub, DRY_RUN_KW), lambda: make_m1(DRY_RUN_KW))
    out["cv_m1_dry"] = {"config": f"m1|kw={DRY_RUN_KW}", "oof_units": int(len(res.unit_oof)),
                        "oof_missing": int(np.isnan(res.unit_oof).sum()), "folds_fitted": int(len(res.platt)),
                        "seconds": round(time.time() - t1, 1)}
    u_sel, _ = selection_view(sub, res)
    view = {"units_in": int(len(sub)), "units_out": int(len(u_sel)),
            "dropped_wave2": int((sub["label_source"] == "wave2").sum())}
    out["selection_view"] = view
    out["seconds_total"] = round(time.time() - t0, 1)
    rv.write_summary(out, Path(out_path))
    return out


def build_sample(units: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Единицы фиксированной выборки v5 (без размеченных) и её паспорт."""
    docs, info = v5_sample(set(units["doc_id_v3"]))
    s = sample_units(docs)
    info["units"] = len(s)
    return s, info


def sanity(units: pd.DataFrame) -> dict:
    docs = units.drop_duplicates("doc_id_v3")
    return {"units": len(units), "docs": len(docs), "on_topic_docs": int(docs["on_topic"].sum()),
            "parallel_docs": int((docs["lang_v5"] == "parallel").sum()),
            "null_text": int(units["text"].isna().sum()),
            "by_layer": docs["actor_type"].value_counts().to_dict(),
            "by_lang_v5": docs["lang_v5"].value_counts().to_dict(),
            "by_source": docs["label_source"].value_counts().to_dict()}


def run_config(units, X, make_model, frames, label: str, *, sample=None, sample_X=None) -> tuple[dict, CVResult, dict]:
    t0 = time.time()
    res = run_cv(units, X, make_model, sample_X=sample_X)
    seconds = round(time.time() - t0, 1)
    final = {k: round(v, 4) for k, v in final_thresholds(units, X, make_model).items()}
    # Доля выборки выше порога - по документам, поэтому веса - документы ячеек v5.
    sample_eval = (sample[0], sample[1]["v5_docs_by_cell"]) if sample is not None else None
    out = {"config": label, "seconds": seconds,
           "variants": {v: evaluate(units, res, v, frames, sample=sample_eval) for v in PARALLEL_VARIANTS},
           "parallel_halves": parallel_halves(units, res),
           "unit_threshold_by_fold": {int(f): round(t["unit"], 4) for f, t in res.thresholds.items()},
           "final_threshold_all_labelled": final, "final_threshold_units": int(len(units))}
    logger.info("{}: {} с", label, seconds)
    return out, res, oof_record(res, final)


def _start(model: str) -> tuple[dict, pd.DataFrame, dict, pd.DataFrame, dict]:
    identity = rv.run_identity()
    units, frames = build_training_units()
    sample, info = build_sample(units)
    summary = {"run_identity": identity, "model": model, "sanity": sanity(units),
               "keyword_evidence": keyword_evidence(units), "v5_sample": info, "configs": {}}
    return summary, units, frames, sample, info


def cv_m1(out: Path, oof_out: Path) -> dict:
    summary, units, frames, sample, info = _start("M1")
    records = {}
    for kw in KW_SETS:
        label = f"m1|kw={kw}"
        cfg, res, rec = run_config(units, m1_inputs(units, kw), lambda k=kw: make_m1(k), frames, label,
                                   sample=(sample, info), sample_X=m1_inputs(sample, kw))
        cfg["v5_hours_estimate"] = round(v5_hours_from_sample(float(np.mean(list(res.sample_seconds.values()))),
                                                              sample, info), 3)
        summary["configs"][label], records[label] = cfg, rec
    write_oof(oof_out, summary["run_identity"], units, sample, records)
    rv.write_summary(summary, out)
    return summary


def cv_m3(encoder: str, out: Path, oof_out: Path) -> dict:
    import relevance_encoders as renc

    summary, units, frames, sample, info = _start("M3")
    summary["encoder"] = encoder
    ident = summary["run_identity"]
    enc_summary = json.loads((rv.TRAINING_DIR / f"encode_{encoder}.json").read_text(encoding="utf-8"))
    rv.require_current(enc_summary.get("run_identity"), f"encode_{encoder}.json",
                       f"venv\\Scripts\\python scripts\\relevance_encoders.py encode --encoder {encoder}", current=ident)
    summary["encode_run_identity"] = enc_summary.get("run_identity")
    cache = {v: renc.load_cached(encoder, v, units, current=ident)
             for v in LONG_VARIANTS if renc.cache_exists(encoder, v)}
    if "a" not in cache:
        raise FileNotFoundError(f"нет кэша эмбеддингов {encoder} (a): сначала relevance_encoders.py encode")
    sample_cache = {v: renc.load_cached(encoder, f"{v}_v5sample", sample, current=ident)[0] for v in cache}
    tokens = cache["a"][1]["tokens"]
    # Правило длинных текстов - часть отбора: только SELECTION_SOURCES (уточнение п. 9).
    sel = units["label_source"].isin(SELECTION_SOURCES).to_numpy()
    long_mask = (np.asarray(tokens) > rv.MAX_TOKENS) & sel
    results, records = {}, {}
    hours = (enc_summary.get("v5_estimate") or {}).get("hours") or {}
    for v, (emb, _meta) in cache.items():
        for kw in KW_SETS:
            label = f"m3|{encoder}|long={v}|kw={kw}"
            cfg, res, rec = run_config(units, m3_inputs(emb, units, kw), make_m3, frames, label,
                                       sample=(sample, info), sample_X=m3_inputs(sample_cache[v], sample, kw))
            cfg["v5_hours_estimate"] = hours.get(v)
            summary["configs"][label], records[label], results[(v, kw)] = cfg, rec, res
    groups = units["group"].to_numpy()
    strata = units["label_source"].to_numpy()
    y = units["on_topic"].to_numpy(dtype=bool)
    summary["long_texts"] = {"long_units": int(long_mask.sum()), "long_units_on": int(y[long_mask].sum()),
                             "rule_config": f"kw={LONG_RULE_KW}"}
    for kw in KW_SETS:
        block = {}
        for v in cache:
            res = results[(v, kw)]
            block[v] = {"all_units": unit_metrics(units, res, sel),
                        "long_units": unit_metrics(units, res, long_mask)}
            if v != "a":
                ra = results[("a", kw)]
                block[v]["paired_ap_diff_long_vs_a"] = paired_ap_diff(
                    y[long_mask], ra.unit_oof[long_mask], res.unit_oof[long_mask],
                    groups[long_mask], strata[long_mask])
        summary["long_texts"][f"kw={kw}"] = block
    if {"b", "c"} <= set(cache):
        summary["long_texts"]["rule"] = apply_long_rule(enc_summary, summary["long_texts"][f"kw={LONG_RULE_KW}"])
    write_oof(oof_out, summary["run_identity"], units, sample, records)
    rv.write_summary(summary, out)
    return summary


def apply_long_rule(enc: dict, block: dict) -> dict:
    lo = {v: block[v]["paired_ap_diff_long_vs_a"]["lo"] for v in ("b", "c")}
    hours = (enc.get("v5_estimate") or {}).get("hours") or {}
    cost = {v: hours.get(v, enc["variants"][v]["seconds"]) for v in ("b", "c")}
    peak = {v: enc["variants"][v]["steady_memory_window"]["peak_working_set_mb"] for v in ("b", "c")}
    fits = {v: peak[v] <= MEMORY_LIMIT_MB for v in ("b", "c")}
    return {"lower_bounds": lo, "cost": cost, "cost_unit": "v5 hours" if hours else "seconds on long units",
            "steady_peak_working_set_mb": peak, "memory_limit_mb": MEMORY_LIMIT_MB, "fits_memory": fits,
            "choice": choose_long_variant(lo, cost, fits)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Классификатор релевантности v0: CV M1/M3")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("cv", help="вложенная CV и оценка")
    cv.add_argument("--model", choices=("m1", "m3"), required=True)
    cv.add_argument("--encoder", default=None)
    cv.add_argument("--out", type=Path, default=None)
    dr = sub.add_parser("dry-run", help="пробный прогон на n документах: только счётчики")
    dr.add_argument("--n", type=int, default=100)
    dr.add_argument("--out", type=Path, default=rv.TRAINING_DIR / "dry_run.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    if args.cmd == "dry-run":
        if not 50 <= args.n <= 100:
            raise SystemExit("--n: от 50 до 100 документов")
        out = args.out
        dry_run(args.n, out)
    elif args.model == "m1":
        out = args.out or rv.TRAINING_DIR / "cv_m1.json"
        cv_m1(out, rv.TRAINING_DIR / "oof_m1.json")
    else:
        if not args.encoder:
            raise SystemExit("--encoder обязателен для m3")
        out = args.out or rv.TRAINING_DIR / f"cv_m3_{args.encoder}.json"
        cv_m3(args.encoder, out, rv.TRAINING_DIR / f"oof_m3_{args.encoder}.json")
    logger.info("Сводка: {}", out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
