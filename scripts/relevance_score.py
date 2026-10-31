from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from loguru import logger

import filter_and_annotate as fa
import relevance_cv as rcv
import relevance_diagnostics as rdg
import relevance_v0 as rv
import training_labels as TL
import parquet_io as pio

# перезаписываются). / Оқыту белгілеріндегі модель мен скоринг.
MODEL_DIR: Path = rv.PROJECT_ROOT / "models" / "relevance_v1" / "final"
PARTS_DIR: Path = rv.PROJECT_ROOT / "models" / "relevance_v1" / "scoring_parts"
SCORED_PATH: Path = rv.PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
TRAIN_SUMMARY: Path = rv.TRAINING_DIR / "final_model.json"
SCORE_SUMMARY: Path = rv.TRAINING_DIR / "scoring_run.json"
FINALIZE_SUMMARY: Path = rv.TRAINING_DIR / "scoring_finalize.json"
VERIFY_SUMMARY: Path = rv.TRAINING_DIR / "scoring.json"
DIAGNOSTICS: Path = rv.TRAINING_DIR / "diagnostics.json"
BATCH_DOCS: int = 2000
METADATA_KEY: bytes = b"relevance_v1"
CALIBRATION_FLAG: str = "v1_single_map_platt"
STAGE: str = "final"
USAGE: str = ("weights p_on_topic of the daily series per layer (SENTIMENT_MODEL_DESIGN_2026-10-11); one Platt map "
              "for both keyword-filter regions; W check without flags (logs/relevance_v1/w_check.json)")
NEW_FIELDS: tuple[pa.Field, ...] = (pa.field("p_on_topic", pa.float32(), nullable=False),
                                    pa.field("in_training", pa.bool_(), nullable=False))
REQUIRED_META: frozenset[str] = frozenset({
    "commit", "code_clean", "train_commit", "selected", "model", "encoder", "encoder_revision", "long_variant",
    "tokenizer_revision", "parallel_variant", "keyword_set", "threshold_raw", "threshold_p_on_topic", "platt",
    "calibration", "usage", "stage", "v5_sha256", "model_sha256"})
# Переименование колонок v5 - как у фиксированной выборки (relevance_cv.v5_sample).
V5_RENAME: dict[str, str] = {"doc_id": "doc_id_v3", "language": "lang_v5", "source": "doc_type"}
THRESHOLD_TOL: float = 1e-3
HEAD_TOL: float = 1e-9
EMB_TOL: float = 1e-4
REPRO_TOL: float = 1e-4  # потеря в истории CV округлена до 4 знаков
WORDS_RANGE: tuple[int, int] = (10, 280)


# 1. Голова модели без pickle
@dataclass
class Head:
    """StandardScaler + LogisticRegression как числа. / Масштаб + LR сандар ретінде."""
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def raw(self, X) -> np.ndarray:
        z = ((np.asarray(X, dtype=float) - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))


def head_from_pipeline(pipe) -> Head:
    scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
    return Head(scaler.mean_.astype(float).copy(), scaler.scale_.astype(float).copy(),
                clf.coef_[0].astype(float).copy(), float(clf.intercept_[0]))


def save_head(head: Head, path: Path) -> None:
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, mean=head.mean, scale=head.scale, coef=head.coef, intercept=np.array([head.intercept]))
    os.replace(tmp, path)


def load_head(path: Path) -> Head:
    with np.load(path, allow_pickle=False) as z:
        return Head(z["mean"], z["scale"], z["coef"], float(z["intercept"][0]))


def save_state(state: dict, path: Path) -> None:
    """Обучаемое состояние M2 (тензоры) -> .npz без pickle, атомарно."""
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in state.items()})
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    import torch

    with np.load(path, allow_pickle=False) as z:
        return {k: torch.from_numpy(z[k].copy()) for k in z.files}


@dataclass
class ScoringModel:
    head: Head | None
    platt: tuple[float, float]
    variant: str
    kw: str
    threshold_raw: float
    threshold_p: float
    training_doc_ids: list[str]
    info: dict = field(default_factory=dict)
    sha256: str = ""
    kind: str = "m3"
    state: dict | None = None  # M2: обучаемое состояние BiLSTM (без матрицы эмбеддингов)

    def raw(self, X) -> np.ndarray:
        return self.head.raw(X)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ids_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def load_model(model_dir: Path = MODEL_DIR, current: dict | None = None, *, require_current: bool = True) -> ScoringModel:
    """
    Финальная модель из model_dir: записана коммитом HEAD при чистом коде (если
    require_current), голова совпадает с хэшем в model.json.
    """
    path = Path(model_dir) / "model.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    if require_current:
        rv.require_current(info.get("run_identity"), "финальная модель",
                           "venv\\Scripts\\python scripts\\relevance_score.py train", current=current)
    if info.get("model") == "M2":
        state_path = Path(model_dir) / "state.npz"
        if file_sha256(state_path) != info["state_sha256"]:
            raise rv.StaleArtifact(f"{state_path.name}: хэш не совпадает с model.json — переобучить (train)")
        return ScoringModel(None, tuple(info["platt"]), info["parallel_variant"], info["keyword_set"],
                            float(info["threshold_raw"]), float(info["threshold_p_on_topic"]),
                            list(info["training_doc_ids"]), {**info, "train_run_identity": info["run_identity"]},
                            file_sha256(path), kind="m2", state=load_state(state_path))
    head_path = Path(model_dir) / "head.npz"
    if file_sha256(head_path) != info["head_sha256"]:
        raise rv.StaleArtifact(f"{head_path.name}: хэш не совпадает с model.json — переобучить (train)")
    return ScoringModel(load_head(head_path), tuple(info["platt"]), info["parallel_variant"], info["keyword_set"],
                        float(info["threshold_raw"]), float(info["threshold_p_on_topic"]), list(info["training_doc_ids"]),
                        {**info, "train_run_identity": info["run_identity"]}, file_sha256(path))


# 2. Обучение финальной модели
def parse_selected(label: str) -> dict:
    """m3|e5-small|long=b|kw=self+parent|par=ru -> поля конфигурации."""
    base, _, variant = label.rpartition("|par=")
    parts = base.split("|")
    fields = dict(p.split("=", 1) for p in parts if "=" in p)
    return {"model": parts[0], "encoder": parts[1] if parts[0] == "m3" else None, "long": fields.get("long"),
            "kw": fields["kw"], "variant": variant, "base": base}


def inner_oof(units: pd.DataFrame, X) -> np.ndarray:
    """Внутренняя CV на всех единицах - как relevance_cv.final_thresholds."""
    units = units.reset_index(drop=True)
    y = units["on_topic"].to_numpy(dtype=bool)
    inner = rcv.inner_folds(units)
    oof = np.full(len(units), np.nan)
    for j in range(rcv.INNER_SPLITS):
        fit, pred = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        oof[pred] = rcv.predict(rcv.fit_model(rcv.make_m3(), rcv.take(X, fit), y[fit]), rcv.take(X, pred))
    return oof


def compare_with_cv_cache(encoder: str, long: str, units: pd.DataFrame, emb: np.ndarray) -> float | None:
    """
    max |эмбеддинг - кэш прогона CV| для тех же единиц (только чтение для сверки, не
    переиспользование); нет кэша или другие единицы - None. / CV кэшімен салыстыру.
    """
    import relevance_encoders as renc

    npy, meta = renc.cache_paths(encoder, long)
    if not (npy.is_file() and meta.is_file()):
        return None
    info = json.loads(meta.read_text(encoding="utf-8"))
    if info["unit_ids"] != units["unit_id"].astype(str).tolist():
        return None
    return float(np.abs(np.load(npy, allow_pickle=False) - emb).max())


def cv_final_threshold(cv: dict, base: str, variant: str) -> float:
    """Порог модели на всех размеченных единицах из сводки v1; ключ v0 (final_threshold_all_620) - KeyError."""
    cfg = cv["configs"][base]
    if "final_threshold_all_labelled" not in cfg:
        raise KeyError(f"{base}: в сводке нет final_threshold_all_labelled (сводка v0?)")
    return cfg["final_threshold_all_labelled"][variant]


def m2_cv_parts(summary_dir: Path, kw: str) -> list[Path]:
    """Части CV M2 выбранного набора ключевых признаков по фолдам (cv_m2_parts/m2_<kw>_fold<i>.json)."""
    parts = sorted((Path(summary_dir) / "cv_m2_parts").glob(f"m2_{kw}_fold*.json"))
    if not parts:
        raise FileNotFoundError(f"нет частей CV M2 для kw={kw} в {Path(summary_dir) / 'cv_m2_parts'}")
    return parts


def train_input_paths(summary_dir: Path, cv_name: str, cfg: dict | None = None) -> dict[str, Path]:
    """Файлы, от которых зависит финальная модель: отбор, cv-сводка (M2 - и части CV), разметка, v5."""
    parts = m2_cv_parts(summary_dir, cfg["kw"]) if cfg is not None and cfg["model"] == "m2" else []
    return {"selection.json": Path(summary_dir) / "selection.json", f"{cv_name}.json": Path(summary_dir) / f"{cv_name}.json",
            **{f"cv_m2_parts/{p.name}": p for p in parts},
            "labels_manifest": TL.MANIFEST_PATH, **{f"labels_{k}": rv.PROJECT_ROOT / e["path"] for k, e in
                                                    TL.load_manifest()["files"].items()}, "v5": rv.V5_PATH}


def train(model_dir: Path = MODEL_DIR, summary_path: Path = TRAIN_SUMMARY, *, summary_dir: Path = rv.TRAINING_DIR,
          identity: dict | None = None, input_paths: dict[str, Path] | None = None, smoke: int | None = None) -> dict:
    """Финальная модель. Идемпотентно: готовая модель этого коммита, той же"""
    if smoke is not None and Path(model_dir).resolve() == MODEL_DIR.resolve():
        raise ValueError(f"смоук пишется только в отдельный --model-dir, не в {MODEL_DIR}")
    identity = rv.run_identity() if identity is None else identity
    if not identity["code_clean"]:
        raise rv.StaleArtifact("код в scripts/ или tests/ не закоммичен — финальная модель обучается чистым коммитом")
    sel = json.loads((Path(summary_dir) / "selection.json").read_text(encoding="utf-8"))
    cfg = parse_selected(sel["selected"])
    if cfg["model"] not in ("m2", "m3") or (smoke is not None and cfg["model"] != "m2"):
        raise NotImplementedError(f"финальная модель реализована для M2 и M3 (смоук — M2), выбрана {sel['selected']}")
    cv_name = rdg.oof_name(cfg["base"]).replace("oof_", "cv_", 1)
    inputs = {k: file_sha256(p) for k, p in (input_paths or train_input_paths(summary_dir, cv_name, cfg)).items()}
    done = trained_model_reusable(model_dir, summary_path, identity, sel["selected"], inputs, smoke=smoke)
    if done is not None:
        logger.info("Готовая модель этого коммита и тех же входов: не переобучается: {}", model_dir)
        return done
    model_json = Path(model_dir) / "model.json"
    cv = json.loads((Path(summary_dir) / f"{cv_name}.json").read_text(encoding="utf-8"))
    input_commit = rdg.check_inputs({"selection.json": sel.get("run_identity"), f"{cv_name}.json": cv.get("run_identity")})
    units = rcv.training_units()
    if cfg["model"] == "m2":
        return train_m2(units, cfg, sel, model_dir, summary_path, summary_dir=summary_dir, identity=identity,
                        input_commit=input_commit, inputs=inputs, smoke=smoke)
    import relevance_encoders as renc
    import torch

    torch.set_num_threads(4)
    enc_name, long, kw, v = cfg["encoder"], cfg["long"], cfg["kw"], cfg["variant"]
    spec = renc.ENCODERS[enc_name]
    t0 = time.time()
    enc = renc.load_encoder(enc_name)
    load_s = time.time() - t0
    t0 = time.time()
    emb, n_in, n_tok = renc.encode_units(enc, enc.tokenizer, enc_name, units["text"].tolist(), long)
    encode_s = time.time() - t0
    emb_diff = compare_with_cv_cache(enc_name, long, units, emb)
    if emb_diff is not None and emb_diff > EMB_TOL:
        raise ValueError(f"эмбеддинги расходятся с кэшем прогона CV ({emb_diff:.2e}) — путь кодирования изменился")
    X = rcv.m3_inputs(emb, units, kw)
    y = units["on_topic"].to_numpy(dtype=bool)
    oof = inner_oof(units, X)
    thr, platt = rcv.thresholds_and_platt(units.reset_index(drop=True), oof)
    cv_thr = cv_final_threshold(cv, cfg["base"], v)
    if abs(thr[v] - cv_thr) > THRESHOLD_TOL:
        raise ValueError(f"порог на всех 620 {thr[v]:.4f} ≠ порогу cv-сводки {cv_thr:.4f}")
    pipe = rcv.fit_model(rcv.make_m3(), X, y)
    head = head_from_pipeline(pipe)
    head_diff = float(np.abs(head.raw(X) - rcv.predict(pipe, X)).max())
    if head_diff > HEAD_TOL:
        raise AssertionError(f"голова ≠ sklearn ({head_diff:.2e})")
    a, b = platt[v]
    thr_p = float(rcv.platt_apply([thr[v]], a, b)[0])
    ds = rcv.doc_scores(units, oof, v)
    yd = rcv.doc_labels(units).reindex(ds.index).to_numpy(dtype=bool)
    cal = rcv.platt_apply(ds.to_numpy(), a, b)
    loaded_code = rdg.assert_no_new_loaded_code(input_commit)  # после ленивых импортов, до записи
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    save_head(head, Path(model_dir) / "head.npz")
    docs = units.drop_duplicates("doc_id_v3")
    info = {"run_identity": identity, "input_commit": input_commit, "selected": sel["selected"], "model": "M3",
            "encoder": enc_name, "repo": spec["repo"], "revision": spec["revision"], "prefix": spec["prefix"],
            "long_variant": long, "max_input_tokens": renc.max_input_tokens(enc_name), "keyword_set": kw,
            "parallel_variant": v, "threshold_raw": thr[v], "threshold_unit": thr["unit"],
            "threshold_p_on_topic": thr_p, "platt": [a, b], "calibration": CALIBRATION_FLAG, "usage": USAGE,
            "head_sha256": file_sha256(Path(model_dir) / "head.npz"), "head_features": int(X.shape[1]),
            "inputs_sha256": inputs, "training_doc_ids": sorted(docs["doc_id_v3"].astype(str).tolist())}
    model_bytes = json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8")
    summary = {
        "run_identity": identity, "input_commit": input_commit, "model_dir": str(model_dir),
        **{k: info[k] for k in ("selected", "encoder", "repo", "revision", "prefix", "long_variant", "keyword_set",
                                "parallel_variant", "threshold_raw", "threshold_unit", "threshold_p_on_topic",
                                "platt", "calibration", "usage", "head_sha256", "head_features")},
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(), "inputs_sha256": inputs, "loaded_code": loaded_code,
        "sanity": {"units": int(len(units)), "docs": int(len(docs)), "on_topic_docs": int(docs["on_topic"].sum()),
                   "null_text": int(units["text"].isna().sum()), "by_layer": docs["actor_type"].value_counts().to_dict(),
                   "by_lang_v5": docs["lang_v5"].value_counts().to_dict(),
                   "by_source": docs["label_source"].value_counts().to_dict(),
                   "model_inputs": int(sum(n_in)), "model_tokens": int(n_tok)},
        "checks": {"threshold_vs_cv_summary": [rcv._r(thr[v]), cv_thr, rcv._r(abs(thr[v] - cv_thr))],
                   "head_vs_sklearn_max_abs_diff": head_diff, "embeddings_vs_cv_cache_max_abs_diff": emb_diff},
        "inner_oof_calibration_docs": {"brier_raw": rcv._r(rcv.brier(yd, ds)), "brier_platt": rcv._r(rcv.brier(yd, cal)),
                                       "ece_raw": rcv._r(rcv.ece(yd, ds)), "ece_platt": rcv._r(rcv.ece(yd, cal))},
        "timing": {"load_s": round(load_s, 1), "encode_s": round(encode_s, 1)},
        "memory": renc.process_memory_mb(),
    }
    rv.write_summary(summary, summary_path)
    # model.json - последним: модель считается готовой, только когда записаны и голова, и сводка.
    tmp = model_json.with_name("model.json.tmp")
    tmp.write_bytes(model_bytes)
    os.replace(tmp, model_json)
    return summary


def trained_model_reusable(model_dir: Path, summary_path: Path, identity: dict, selected: str,
                           inputs: dict[str, str], *, smoke: int | None = None) -> dict | None:
    model_json, summary_path = Path(model_dir) / "model.json", Path(summary_path)
    if not (model_json.is_file() and summary_path.is_file()):
        return None
    info = json.loads(model_json.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (rv.artifact_is_current(info.get("run_identity"), identity) and info.get("selected") == selected
            and info.get("smoke") == smoke and info.get("inputs_sha256") == inputs
            and summary.get("model_sha256") == file_sha256(model_json)):
        return summary
    return None


def fit_final_m2(units: pd.DataFrame, seqs: list[list[int]], extra: np.ndarray, emb, *, max_epochs: int,
                 patience: int, seed: int, hidden: int, batch_size: int) -> dict:
    """
    Финальная M2 - как фолд rb.cross_validate, где обучающий фолд - все единицы: валидационная
    часть (rb.validation_split) - ранняя остановка, порог и Platt; остальное - обучение.
    """
    import relevance_bilstm as rb

    units = units.reset_index(drop=True)
    y = units["on_topic"].to_numpy(dtype=float)
    fit_idx, val_idx = rb.validation_split(units, seed)

    def pick(idx):
        return [seqs[i] for i in idx]

    state, history = rb.fit(emb, (pick(fit_idx), extra[fit_idx], y[fit_idx]), (pick(val_idx), extra[val_idx], y[val_idx]),
                            max_epochs=max_epochs, patience=patience, seed=seed, hidden=hidden, batch_size=batch_size)
    net = rb.restore(emb, extra.shape[1], state, hidden)
    p_val = rb._sigmoid(rb.predict_logits(net, pick(val_idx), extra[val_idx]))
    thr, platt = rcv.thresholds_and_platt(units.iloc[val_idx].reset_index(drop=True), p_val)
    return {"state": state, "history": history, "fit_idx": fit_idx, "val_idx": val_idx, "p_val": p_val,
            "thresholds": thr, "platt": platt}


def cv_fold_reproduction(units: pd.DataFrame, seqs: list[list[int]], extra: np.ndarray, emb, part: Path, *,
                         hidden: int, batch_size: int, seed: int) -> dict:
    """
    Путь обучения M2 не изменился с прогона CV: фолд части part заново, одна эпоха - потеря на
    валидации = history[0] части. Другие единицы фолда или размеры частей, расхождение > REPRO_TOL - ValueError.
    """
    import relevance_bilstm as rb

    saved = json.loads(Path(part).read_text(encoding="utf-8"))
    units = units.reset_index(drop=True)
    f = int(saved["fold"])
    te_idx = np.flatnonzero((units["fold"] == f).to_numpy())
    if saved["unit_ids"] != units["unit_id"].iloc[te_idx].astype(str).tolist():
        raise ValueError(f"{Path(part).name}: другие единицы фолда {f}")
    tr_idx = np.flatnonzero(rcv.train_mask(units, f))
    tr, va = rb.validation_split(units.iloc[tr_idx].reset_index(drop=True), seed)
    if (len(tr), len(va)) != (saved["train_units"], saved["val_units"]):
        raise ValueError(f"{Path(part).name}: обучение/валидация {len(tr)}/{len(va)} ≠ {saved['train_units']}/{saved['val_units']}")
    y = units["on_topic"].to_numpy(dtype=float)

    def pick(idx):
        return [seqs[tr_idx[i]] for i in idx]

    t0 = time.time()
    _, hist = rb.fit(emb, (pick(tr), extra[tr_idx[tr]], y[tr_idx[tr]]), (pick(va), extra[tr_idx[va]], y[tr_idx[va]]),
                     max_epochs=1, patience=1, seed=seed, hidden=hidden, batch_size=batch_size)
    got, want = hist[0]["val_loss"], saved["history"][0]["val_loss"]
    if abs(got - want) > REPRO_TOL:
        raise ValueError(f"{Path(part).name}: потеря эпохи 0 {got} ≠ {want} из части CV — путь обучения изменился")
    return {"part": Path(part).name, "fold": f, "abs_diff": abs(got - want), "tol": REPRO_TOL,
            "seconds": round(time.time() - t0, 1)}


def m2_network(model: ScoringModel, emb):
    """Сеть M2 из состояния модели и матрицы эмбеддингов XLM-R."""
    import relevance_bilstm as rb

    return rb.restore(emb, int(model.info["n_extra"]), model.state, int(model.info["hidden"]))


def m2_unit_scorer(net, tok, kw: str):
    """Единицы -> p BiLSTM (сигмоида логита): токены XLM-R (обрезка rv.MAX_TOKENS) и ключевые признаки kw."""
    import relevance_bilstm as rb

    def score(units: pd.DataFrame) -> np.ndarray:
        return rb._sigmoid(rb.predict_logits(net, rb.tokenize(tok, units["text"].tolist()), rcv.keyword_columns(units, kw)))
    return score


def train_m2(units: pd.DataFrame, cfg: dict, sel: dict, model_dir: Path, summary_path: Path, *, summary_dir: Path,
             identity: dict, input_commit: str, inputs: dict, smoke: int | None) -> dict:
    """Финальная M2 (fit_final_m2) со сверками; запись как у M3: состояние, сводка, model.json последним."""
    import relevance_bilstm as rb
    import relevance_encoders as renc
    import torch

    torch.set_num_threads(4)  # как в прогоне CV - иначе эпоха фолда не воспроизводится
    kw, v = cfg["kw"], cfg["variant"]
    parts = m2_cv_parts(summary_dir, kw)
    t0 = time.time()
    tok = rb.load_tokenizer()
    seqs = rb.tokenize(tok, units["text"].tolist())
    tokenize_s = time.time() - t0
    extra = rcv.keyword_columns(units, kw)
    t0 = time.time()
    with renc.MemorySampler() as load_mem:
        emb = rb.load_full_embeddings()
    load_s = time.time() - t0
    repro = cv_fold_reproduction(units, seqs, extra, emb, parts[0], hidden=rb.HIDDEN, batch_size=rb.BATCH_SIZE,
                                 seed=rb.SEED)
    fit_units = rb._smoke_units(units, smoke) if smoke else units.reset_index(drop=True)
    pos = pd.Index(units["unit_id"]).get_indexer(fit_units["unit_id"])
    fit_seqs, fit_extra = [seqs[i] for i in pos], extra[pos]
    max_epochs = 1 if smoke else rb.MAX_EPOCHS
    t0 = time.time()
    r = fit_final_m2(fit_units, fit_seqs, fit_extra, emb, max_epochs=max_epochs, patience=rb.PATIENCE, seed=rb.SEED,
                     hidden=rb.HIDDEN, batch_size=rb.BATCH_SIZE)
    fit_s = time.time() - t0
    thr, (a, b) = r["thresholds"], r["platt"][v]
    thr_p = float(rcv.platt_apply([thr[v]], a, b)[0])
    fold_thr = [json.loads(p.read_text(encoding="utf-8"))["thresholds"][v] for p in parts]
    loaded_code = rdg.assert_no_new_loaded_code(input_commit)  # после ленивых импортов, до записи
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    state_path = Path(model_dir) / "state.npz"
    save_state(r["state"], state_path)
    back = rb.restore(emb, fit_extra.shape[1], load_state(state_path), rb.HIDDEN)
    val = r["val_idx"]
    roundtrip = float(np.abs(rb._sigmoid(rb.predict_logits(back, [fit_seqs[i] for i in val], fit_extra[val]))
                             - r["p_val"]).max()) if len(val) else 0.0
    if roundtrip > HEAD_TOL:
        raise AssertionError(f"сеть из state.npz ≠ обученной ({roundtrip:.2e})")
    docs = fit_units.drop_duplicates("doc_id_v3")
    val_docs = fit_units.iloc[val].drop_duplicates("doc_id_v3")
    best = int(np.argmin([h["val_loss"] for h in r["history"]]))
    info = {"run_identity": identity, "input_commit": input_commit, "selected": sel["selected"], "model": "M2",
            "smoke": smoke, "tokenizer_repo": rv.TOKENIZER_REPO, "tokenizer_revision": rv.TOKENIZER_REVISION,
            "max_tokens": rv.MAX_TOKENS, "embedding_tensor": rb.EMB_TENSOR, "embedding_dtype": str(rb.EMB_DTYPE),
            "hidden": rb.HIDDEN, "dropout": rb.DROPOUT, "lr": rb.LR, "batch_size": rb.BATCH_SIZE,
            "max_epochs": max_epochs, "patience": rb.PATIENCE, "seed": rb.SEED, "val_splits": rb.VAL_SPLITS,
            "n_extra": int(fit_extra.shape[1]), "keyword_set": kw, "parallel_variant": v, "threshold_raw": thr[v],
            "threshold_unit": thr["unit"], "threshold_p_on_topic": thr_p, "platt": [a, b],
            "calibration": CALIBRATION_FLAG, "usage": USAGE, "stage": STAGE, "state_sha256": file_sha256(state_path),
            "epochs_run": len(r["history"]), "best_epoch": best, "history": r["history"],
            "fit_units": int(len(r["fit_idx"])), "val_units": int(len(val)), "inputs_sha256": inputs,
            "training_doc_ids": sorted(docs["doc_id_v3"].astype(str).tolist())}
    model_bytes = json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8")
    summary = {
        "run_identity": identity, "input_commit": input_commit, "model_dir": str(model_dir),
        **{k: info[k] for k in ("selected", "model", "smoke", "tokenizer_repo", "tokenizer_revision", "max_tokens",
                                "keyword_set", "parallel_variant", "threshold_raw", "threshold_unit",
                                "threshold_p_on_topic", "platt", "calibration", "usage", "stage", "state_sha256",
                                "epochs_run", "best_epoch", "fit_units", "val_units")},
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(), "inputs_sha256": inputs, "loaded_code": loaded_code,
        "sanity": {"units": int(len(fit_units)), "docs": int(len(docs)), "on_topic_docs": int(docs["on_topic"].sum()),
                   "null_text": int(fit_units["text"].isna().sum()), "by_layer": docs["actor_type"].value_counts().to_dict(),
                   "by_lang_v5": docs["lang_v5"].value_counts().to_dict(),
                   "by_source": docs["label_source"].value_counts().to_dict(),
                   "val_docs_by_source": val_docs["label_source"].value_counts().to_dict(),
                   "units_truncated_at_max_tokens": int(sum(len(s) >= rv.MAX_TOKENS for s in fit_seqs)),
                   "tokens": int(sum(map(len, fit_seqs)))},
        "checks": {"cv_fold_reproduction": repro, "state_roundtrip_max_abs_diff": roundtrip},
        "threshold_vs_cv_folds": {"fold_thresholds_raw": [rcv._r(t) for t in fold_thr],
                                  "final_above_folds": int(sum(thr[v] > t for t in fold_thr))},
        "timing": {"tokenize_s": round(tokenize_s, 1), "load_embeddings_s": round(load_s, 1), "fit_s": round(fit_s, 1)},
        "memory": {"load_window": load_mem.as_dict(), "process_end": renc.process_memory_mb()},
    }
    rv.write_summary(summary, summary_path)
    tmp = (Path(model_dir) / "model.json").with_name("model.json.tmp")
    tmp.write_bytes(model_bytes)
    os.replace(tmp, Path(model_dir) / "model.json")
    return summary


# 3. Скоринг батчами
def preflight_parallel(v5_path: Path) -> list[str]:
    """doc_id parallel-документов, которые split_parallel не делит на две половины."""
    t = pio.read_table(v5_path, columns=["doc_id", "language", "text"], filters=pc.field("language") == "parallel")
    bad = []
    for d, txt in zip(t.column("doc_id").to_pylist(), t.column("text").to_pylist()):
        kz, ru = fa.split_parallel(txt)
        if not kz or not ru:
            bad.append(d)
    return bad


def unit_scores(units: pd.DataFrame, model: ScoringModel, encode) -> np.ndarray:
    """Сырые баллы единиц: M3 - encode(тексты) -> эмбеддинги -> голова; M2 - encode(единицы) -> p BiLSTM."""
    if model.kind == "m2":
        return np.asarray(encode(units), dtype=float)
    emb = np.asarray(encode(units["text"].tolist()), dtype=float)
    return model.raw(rcv.m3_inputs(emb, units, model.kw))


def score_docs(docs: pd.DataFrame, model: ScoringModel, encode) -> tuple[np.ndarray, np.ndarray]:
    """
    Документы батча v5 (исходные имена колонок) -> (сырой балл документа, p_on_topic
    float32): единицы как у выборки v5, parallel - вариант модели, затем Platt.
    """
    d = docs.rename(columns=V5_RENAME)
    units = rv.expand_parallel(d)
    if units.empty:
        return np.zeros(0), np.zeros(0, dtype=np.float32)
    raw_u = unit_scores(units, model, encode)
    raw_d = rcv.doc_scores(units, raw_u, model.variant).reindex(d["doc_id_v3"]).to_numpy(dtype=float)
    if np.isnan(raw_d).any():
        raise ValueError("документ батча без балла")
    return raw_d, rcv.platt_apply(raw_d, *model.platt).astype(np.float32)


def part_is_reusable(part: Path, meta: dict) -> bool:
    """Часть того же коммита (чистый код), модели, v5, батча и документов."""
    if not part.is_file():
        return False
    try:
        md = json.loads((pio.read_schema(part).metadata or {})[METADATA_KEY])
    except (KeyError, ValueError, OSError, pa.ArrowException):
        return False
    return (rv.artifact_is_current(md.get("run_identity"), meta["run_identity"])
            and all(md.get(k) == meta[k] for k in ("model_sha256", "v5_sha256", "doc_ids_sha256", "batch")))


def write_part(part: Path, ids: list[str], raw: np.ndarray, p: np.ndarray, meta: dict) -> None:
    table = pa.table({"doc_id": pa.array(ids, pa.large_string()), "score_raw": pa.array(raw, pa.float64()),
                      "p_on_topic": pa.array(p, pa.float32())})
    table = table.replace_schema_metadata({METADATA_KEY: json.dumps(meta, ensure_ascii=False).encode("utf-8")})
    tmp = part.with_name(part.name + ".tmp")
    pio.write_table(table, tmp)
    os.replace(tmp, part)


def score_batches(v5_path: Path, model: ScoringModel, encode, parts_dir: Path, *, batch_docs: int = BATCH_DOCS,
                  identity: dict, v5_sha: str, limit: int | None = None) -> dict:
    """
    v5 батчами по batch_docs документов -> part_<i>.parquet (doc_id, score_raw,
    p_on_topic; метаданные - коммит, модель, v5, документы). Текущая часть не
    """
    parts_dir = Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    pf = pio.parquet_file(v5_path)
    stats = {"batches": 0, "computed": 0, "reused": 0, "docs": 0, "seconds_computing": 0.0}
    for i, batch in enumerate(pf.iter_batches(batch_size=batch_docs, columns=list(rcv.V5_SAMPLE_COLUMNS))):
        docs = batch.to_pandas()
        if limit is not None:
            docs = docs.iloc[:max(0, limit - stats["docs"])]
        if docs.empty:
            break
        ids = docs["doc_id"].astype(str).tolist()
        meta = {"run_identity": identity, "model_sha256": model.sha256, "v5_sha256": v5_sha,
                "doc_ids_sha256": _ids_sha(ids), "batch": i}
        part = parts_dir / f"part_{i:05d}.parquet"
        if part_is_reusable(part, meta):
            stats["reused"] += 1
            status = "готовая часть"
        else:
            t0 = time.time()
            raw, p = score_docs(docs, model, encode)
            write_part(part, ids, raw, p, meta)
            stats["computed"] += 1
            stats["seconds_computing"] += time.time() - t0
            status = f"{time.time() - t0:.0f} с"
        stats["batches"] += 1
        stats["docs"] += len(ids)
        logger.info("батч {}: {} док. ({}), всего {}", i, len(ids), status, stats["docs"])
    stats["seconds_computing"] = round(stats["seconds_computing"], 1)
    return stats


# 4. Сборка файла / Файлды жинау
def scored_metadata(model: ScoringModel, identity: dict, v5_sha: str, v5: pa.Table) -> dict:
    info = model.info
    return {"commit": identity.get("git_commit"), "code_clean": identity.get("code_clean"),
            "train_commit": (info.get("train_run_identity") or {}).get("git_commit"),
            "selected": info.get("selected"), "model": info.get("model"), "encoder": info.get("encoder"),
            "encoder_repo": info.get("repo"), "encoder_revision": info.get("revision"), "prefix": info.get("prefix"),
            "long_variant": info.get("long_variant"), "tokenizer_repo": info.get("tokenizer_repo"),
            "tokenizer_revision": info.get("tokenizer_revision"), "max_tokens": info.get("max_tokens"),
            "parallel_variant": model.variant, "keyword_set": model.kw,
            "threshold_raw": model.threshold_raw, "threshold_p_on_topic": model.threshold_p,
            "platt": list(model.platt), "calibration": CALIBRATION_FLAG, "usage": USAGE, "stage": STAGE,
            "v5_sha256": v5_sha,
            "v5_build_run_id": sorted(set(v5.column("build_run_id").to_pylist())) if "build_run_id" in v5.schema.names
            else None, "model_sha256": model.sha256}


def finalize(v5_path: Path, parts_dir: Path, model: ScoringModel, out_path: Path, *, identity: dict) -> dict:
    """v5 + p_on_topic + in_training -> out_path атомарно. Отказ: часть другой модели,"""
    v5_sha = file_sha256(v5_path)
    ids: list[str] = []
    ps = []
    for part in sorted(Path(parts_dir).glob("part_*.parquet")):
        t = pio.read_table(part)
        md = json.loads((t.schema.metadata or {}).get(METADATA_KEY, b"{}"))
        if md.get("model_sha256") != model.sha256:
            raise rv.StaleArtifact(f"{part.name}: другая модель — пересчитать (score)")
        if md.get("v5_sha256") != v5_sha:
            raise rv.StaleArtifact(f"{part.name}: v5 изменился после скоринга — пересчитать (score)")
        if not rv.artifact_is_current(md.get("run_identity"), identity):
            raise rv.StaleArtifact(f"{part.name}: записана другим коммитом или незакоммиченным кодом — пересчитать (score)")
        ids += t.column("doc_id").to_pylist()
        ps.append(t.column("p_on_topic").to_numpy())
    dup = len(ids) - len(set(ids))
    if dup:
        raise ValueError(f"дубли doc_id в частях: {dup}")
    v5 = pio.read_table(v5_path)
    v5_ids = v5.column("doc_id").to_pylist()
    missing, extra = set(v5_ids) - set(ids), set(ids) - set(v5_ids)
    if missing or extra:
        raise ValueError(f"нет оценок для {len(missing)} документов v5, лишних {len(extra)} — досчитать (score)")
    p = np.concatenate(ps) if ps else np.zeros(0, dtype=np.float32)
    aligned = pd.Series(p, index=ids, dtype=np.float32).reindex(v5_ids).to_numpy(dtype=np.float32)
    train_ids = set(model.training_doc_ids)
    in_train = np.fromiter((i in train_ids for i in v5_ids), dtype=bool, count=len(v5_ids))
    out = v5.append_column(NEW_FIELDS[0], pa.array(aligned, pa.float32())).append_column(
        NEW_FIELDS[1], pa.array(in_train, pa.bool_()))
    meta = dict(v5.schema.metadata or {})
    meta[METADATA_KEY] = json.dumps(scored_metadata(model, identity, v5_sha, v5), ensure_ascii=False).encode("utf-8")
    out = out.replace_schema_metadata(meta)
    expected = v5.schema.names + [f.name for f in NEW_FIELDS]
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        pio.write_table(out, tmp)
        back = pio.read_schema(tmp)
        if (back.names != expected or pio.parquet_file(tmp).metadata.num_rows != len(v5_ids)
                or any(back.field(f.name).type != f.type for f in NEW_FIELDS)
                or any(back.field(n).type != v5.schema.field(n).type for n in v5.schema.names)):
            raise ValueError("записанный файл не совпадает со схемой v5 + две колонки")
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"rows": len(v5_ids), "parts": len(list(Path(parts_dir).glob("part_*.parquet"))),
            "in_training": int(in_train.sum()), "training_docs_not_in_v5": len(train_ids - set(v5_ids)),
            "out": str(out_path), "v5_sha256": v5_sha, "model_sha256": model.sha256}


# 5. Проверка после прогона
def _ret(m: np.ndarray, kw: np.ndarray, above: np.ndarray) -> dict:
    n, passed, rejected = int(m.sum()), m & kw, m & ~kw

    def share(a, b):
        return rcv._r(a / b) if b else None
    return {"docs": n, "gate_kept": int(passed.sum()), "gate_share": share(passed.sum(), n),
            "classifier_kept": int((m & above).sum()), "classifier_share": share((m & above).sum(), n),
            "rejected_entering": int((rejected & above).sum()),
            "rejected_entering_share": share((rejected & above).sum(), rejected.sum()),
            "passed_dropping": int((passed & ~above).sum()),
            "passed_dropping_share": share((passed & ~above).sum(), passed.sum())}


def retention_table(layer: np.ndarray, kw: np.ndarray, words: np.ndarray, above: np.ndarray, mask: np.ndarray) -> dict:
    """Удержание классификатором против keyword-фильтра: по слоям, итог, вне 10-280 слов."""
    outside = mask & ((words < WORDS_RANGE[0]) | (words > WORDS_RANGE[1]))
    layers = sorted(set(layer[mask].tolist()))
    return {"layers": {lay: _ret(mask & (layer == lay), kw, above) for lay in layers},
            "total": _ret(mask, kw, above),
            "outside_words": {lay: _ret(outside & (layer == lay), kw, above) for lay in layers},
            "outside_words_total": _ret(outside, kw, above), "words_range": list(WORDS_RANGE)}


def verify(v5_path: Path, scored_path: Path, model: ScoringModel, reference: dict | None) -> dict:
    """
    Проверки файла после прогона; reference - v5_gate из диагностики (CI доли выше
    порога по слоям и итог, зафиксированы до прогона) или None. / Тексерулер.
    """
    checks: list[dict] = []

    def add(name: str, ok, detail) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    vs, ss = pio.read_schema(v5_path), pio.read_schema(scored_path)
    new = [f.name for f in NEW_FIELDS]
    add("columns", ss.names == vs.names + new,
        {"extra": [n for n in ss.names if n not in vs.names + new], "missing": [n for n in vs.names + new if n not in ss.names]})
    add("v5_fields", all(n in ss.names and ss.field(n).type == vs.field(n).type for n in vs.names), None)
    add("types", all(n in ss.names and ss.field(n).type == f.type for n, f in zip(new, NEW_FIELDS)),
        {n: str(ss.field(n).type) if n in ss.names else None for n in new})
    md = json.loads((ss.metadata or {}).get(METADATA_KEY, b"{}"))
    add("metadata", REQUIRED_META <= set(md) and md.get("calibration") == CALIBRATION_FLAG
        and md.get("model_sha256") == model.sha256 and md.get("threshold_p_on_topic") == model.threshold_p,
        {"missing": sorted(REQUIRED_META - set(md)), "commit": md.get("commit"), "code_clean": md.get("code_clean")})
    t = pio.read_table(scored_path, columns=[c for c in ("doc_id", "actor_type", "keyword_pass", "word_count",
                                                        "p_on_topic", "in_training") if c in ss.names])
    v_ids = pio.read_table(v5_path, columns=["doc_id"]).column("doc_id").to_pylist()
    s_ids = t.column("doc_id").to_pylist()
    add("rows", len(s_ids) == len(v_ids), {"scored": len(s_ids), "v5": len(v_ids)})
    add("doc_id_set", len(set(s_ids)) == len(s_ids) and set(s_ids) == set(v_ids),
        {"duplicates": len(s_ids) - len(set(s_ids)), "missing": len(set(v_ids) - set(s_ids)),
         "extra": len(set(s_ids) - set(v_ids))})
    p = np.asarray(t.column("p_on_topic").to_numpy(zero_copy_only=False), dtype=np.float64)
    add("p_range", bool(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()), {"nulls": t.column("p_on_topic").null_count})
    in_tr = np.asarray(t.column("in_training").to_pylist(), dtype=bool)
    expected_tr = len(set(model.training_doc_ids) & set(v_ids))
    add("in_training", int(in_tr.sum()) == expected_tr, {"flagged": int(in_tr.sum()), "expected": expected_tr})
    above = p.astype(np.float32) >= np.float32(model.threshold_p)
    layer = np.asarray(t.column("actor_type").to_pylist(), dtype=object)
    kw = np.asarray(t.column("keyword_pass").to_pylist(), dtype=bool)
    words = np.asarray(t.column("word_count").to_pylist(), dtype=float)
    non = ~in_tr
    shares = {lay: rcv._r(above[non & (layer == lay)].mean()) for lay in sorted(set(layer[non].tolist()))}
    total = rcv._r(above[non].mean()) if non.any() else None
    if reference is not None:
        for lay, r in reference["layers"].items():
            ci, s = r["share_above_ci"], shares.get(lay)
            add(f"share_above:{lay}", s is not None and ci[0] <= s <= ci[1], {"share": s, "ci": ci})
        ci = reference["total"]["share_above_ci"]
        add("share_above:total", total is not None and ci[0] <= total <= ci[1], {"share": total, "ci": ci})
    return {"checks": checks, "all_ok": all(c["ok"] for c in checks), "rows": len(s_ids),
            "threshold_raw": model.threshold_raw, "threshold_p_on_topic": model.threshold_p,
            "share_above": {"layers": shares, "total": total},
            "retention": retention_table(layer, kw, words, above, non), "scored_metadata": md}


def smoke_subset(v5_path: Path, out_path: Path, *, n: int = 100, n_parallel: int = 5, seed: int = rcv.SEED) -> dict:
    """n строк v5 (из них до n_parallel parallel) в исходном порядке, схема и метаданные v5."""
    t = pio.read_table(v5_path)
    lang = np.asarray(t.column("language").to_pylist(), dtype=object)
    rng = np.random.default_rng(seed)
    par, other = np.flatnonzero(lang == "parallel"), np.flatnonzero(lang != "parallel")
    k = min(n_parallel, len(par))
    pick = list(rng.choice(par, k, replace=False)) if k else []
    pick += list(rng.choice(other, min(n - k, len(other)), replace=False)) if n - k > 0 and len(other) else []
    idx = np.sort(np.asarray(pick, dtype=np.int64))
    sub = t.take(pa.array(idx))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    pio.write_table(sub, tmp)
    os.replace(tmp, out_path)
    return {"rows": int(len(idx)), "parallel": int(k), "seed": seed, "source_sha256": file_sha256(v5_path)}


# 6. Команды / Командалар
def score_command(v5_path: Path, model_dir: Path, parts_dir: Path, batch_docs: int, limit: int | None,
                  summary_path: Path) -> dict:
    import relevance_encoders as renc
    import torch

    identity = rv.run_identity()
    model = load_model(model_dir, identity)
    bad = preflight_parallel(v5_path)
    if bad:
        raise ValueError(f"parallel-документы без одной из половин: {len(bad)}, напр. {bad[:5]}")
    v5_sha = file_sha256(v5_path)
    torch.set_num_threads(4)
    if model.kind == "m2":
        import relevance_bilstm as rb

        tok = rb.load_tokenizer()
        encode = m2_unit_scorer(m2_network(model, rb.load_full_embeddings()), tok, model.kw)
    else:
        enc_name, long = model.info["encoder"], model.info["long_variant"]
        enc = renc.load_encoder(enc_name)

        def encode(texts):
            return renc.encode_units(enc, enc.tokenizer, enc_name, texts, long)[0]

    loaded_code = rdg.assert_no_new_loaded_code(None)  # неотслеживаемый код не загружен
    rows = pio.parquet_file(v5_path).metadata.num_rows
    with renc.MemorySampler(interval_s=1.0) as mem:
        t0 = time.time()
        stats = score_batches(v5_path, model, encode, parts_dir, batch_docs=batch_docs, identity=identity,
                              v5_sha=v5_sha, limit=limit)
        seconds = time.time() - t0
    per_doc = stats["seconds_computing"] / max(1, stats["docs"]) if stats["computed"] else None
    full_rows = pio.parquet_file(rv.V5_PATH).metadata.num_rows if rv.V5_PATH.is_file() else None
    summary = {"run_identity": identity, "v5_path": str(v5_path), "input_rows": rows, "full_v5_rows": full_rows,
               "v5_sha256": v5_sha,
               "model_sha256": model.sha256, "parts_dir": str(parts_dir), "batch_docs": batch_docs, "limit": limit,
               "parallel_preflight_failures": 0, "stats": stats, "seconds": round(seconds, 1),
               "seconds_per_doc": per_doc, "projected_hours_full_v5": round(per_doc * full_rows / 3600, 2) if per_doc and full_rows else None,
               "memory": {"run_window": mem.as_dict(), "process_end": renc.process_memory_mb()},
               "loaded_code": loaded_code}
    rv.write_summary(summary, summary_path)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Скоринг v5 классификатором релевантности v1")
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    t.add_argument("--summary", type=Path, default=TRAIN_SUMMARY)
    t.add_argument("--smoke", type=int, default=None, help="M2: N документов, 1 эпоха, только в отдельный --model-dir")
    s = sub.add_parser("score")
    s.add_argument("--v5", type=Path, default=rv.V5_PATH)
    s.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    s.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    s.add_argument("--batch-docs", type=int, default=BATCH_DOCS)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--summary", type=Path, default=SCORE_SUMMARY)
    f = sub.add_parser("finalize")
    f.add_argument("--v5", type=Path, default=rv.V5_PATH)
    f.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    f.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    f.add_argument("--out", type=Path, default=SCORED_PATH)
    f.add_argument("--summary", type=Path, default=FINALIZE_SUMMARY)
    v = sub.add_parser("verify")
    v.add_argument("--v5", type=Path, default=rv.V5_PATH)
    v.add_argument("--scored", type=Path, default=SCORED_PATH)
    v.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    v.add_argument("--diagnostics", type=Path, default=DIAGNOSTICS)
    v.add_argument("--no-share-check", action="store_true")
    v.add_argument("--summary", type=Path, default=VERIFY_SUMMARY)
    m = sub.add_parser("smoke-subset")
    m.add_argument("--v5", type=Path, default=rv.V5_PATH)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--n-parallel", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    if args.cmd == "train":
        s = train(args.model_dir, args.summary, smoke=args.smoke)
        logger.info("Модель {}: {} единиц, {} документов; сводка {}", s["selected"], s["sanity"]["units"],
                    s["sanity"]["docs"], args.summary)
    elif args.cmd == "score":
        s = score_command(args.v5, args.model_dir, args.parts_dir, args.batch_docs, args.limit, args.summary)
        logger.info("Скоринг: {}; сводка {}", s["stats"], args.summary)
    elif args.cmd == "finalize":
        identity = rv.run_identity()
        model = load_model(args.model_dir, identity)
        loaded_code = rdg.assert_no_new_loaded_code(None)
        s = finalize(args.v5, args.parts_dir, model, args.out, identity=identity)
        rv.write_summary({"run_identity": identity, **s, "loaded_code": loaded_code}, args.summary)
        logger.info("Файл: {} строк → {}", s["rows"], args.out)
    elif args.cmd == "verify":
        model = load_model(args.model_dir, require_current=False)
        ref = None if args.no_share_check else json.loads(args.diagnostics.read_text(encoding="utf-8"))["v5_gate"]
        s = verify(args.v5, args.scored, model, ref)
        rv.write_summary({"run_identity": rv.run_identity(), "scored": str(args.scored), **s}, args.summary)
        for c in s["checks"]:
            (logger.info if c["ok"] else logger.error)("{} {}: {}", "OK  " if c["ok"] else "FAIL", c["name"], c["detail"])
        logger.info("Проверка: {}; сводка {}", "все проверки пройдены" if s["all_ok"] else "ЕСТЬ ПРОВАЛЫ", args.summary)
        return 0 if s["all_ok"] else 1
    elif args.cmd == "smoke-subset":
        s = smoke_subset(args.v5, args.out, n=args.n, n_parallel=args.n_parallel)
        logger.info("Подвыборка: {} → {}", s, args.out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
