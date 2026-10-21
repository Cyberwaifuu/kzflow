from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from loguru import logger
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import relevance_cv as rcv
import relevance_encoders as renc
import relevance_v0 as rv

EMB_TENSOR: str = "roberta.embeddings.word_embeddings.weight"
EMB_DTYPE = torch.float16
PAD: int = 1  # <pad> токенизатора XLM-R (= padding_idx модели)
HIDDEN: int = 128
DROPOUT: float = 0.3
LR: float = 1e-3
BATCH_SIZE: int = 32
MAX_EPOCHS: int = 30
PATIENCE: int = 4
VAL_SPLITS: int = 7  # одна из 7 частей ~ 14 % обучающего фолда - валидация
SEED: int = 42
PARTS_DIR: Path = rv.TRAINING_DIR / "cv_m2_parts"
# Наборы ключевых признаков M2 (абляция "none" ревью п. 7 - только для M1 и M3).
M2_KW_SETS: tuple[str, ...] = ("self+parent", "self")
OOV_PER_LAYER: int = 1000


def load_tokenizer(*, local_files_only: bool = False):
    """Токенизатор xlm-roberta-base на закреплённой ревизии. / Токенизатор."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(rv.TOKENIZER_REPO, revision=rv.TOKENIZER_REVISION,
                                         local_files_only=local_files_only)


def tokenize(tokenizer, texts: list[str]) -> list[list[int]]:
    """id токенов XLM-R с обрезкой до rv.MAX_TOKENS. / Токен id-лері."""
    if not texts:
        return []
    return tokenizer(texts, truncation=True, max_length=rv.MAX_TOKENS, add_special_tokens=True)["input_ids"]


def load_full_embeddings(*, dtype=EMB_DTYPE, chunk_rows: int = 25_000,
                         local_files_only: bool = False) -> torch.Tensor:
    """Вся матрица входных эмбеддингов XLM-R (250 002 x 768) в dtype. Тензор читается"""
    import struct

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(rv.TOKENIZER_REPO, "model.safetensors", revision=rv.TOKENIZER_REVISION,
                           local_files_only=local_files_only)
    with open(path, "rb") as fh:
        n_header = struct.unpack("<Q", fh.read(8))[0]
        info = json.loads(fh.read(n_header))[EMB_TENSOR]
        if info["dtype"] != "F32" or len(info["shape"]) != 2:
            raise ValueError(f"{EMB_TENSOR}: {info['dtype']} {info['shape']}, ожидали F32, 2D")
        rows, dim = info["shape"]
        begin, end = info["data_offsets"]
        if end - begin != rows * dim * 4:
            raise ValueError(f"{EMB_TENSOR}: размер данных {end - begin} ≠ {rows}×{dim}×4")
        out = torch.empty((rows, dim), dtype=dtype)
        for start in range(0, rows, chunk_rows):
            k = min(chunk_rows, rows - start)
            fh.seek(8 + n_header + begin + start * dim * 4)
            chunk = np.frombuffer(fh.read(k * dim * 4), dtype="<f4").reshape(k, dim)
            out[start:start + k] = torch.from_numpy(chunk.copy()).to(dtype)
    return out


def oov_share(seqs: list[list[int]], vocab: set[int] | None) -> float:
    """Доля токенов вне словаря vocab (None - полная матрица: 0). / OOV үлесі."""
    total = sum(len(s) for s in seqs)
    if total == 0 or vocab is None:
        return 0.0
    return sum(t not in vocab for s in seqs for t in s) / total


class BiLSTMRelevance(nn.Module):
    """Замороженные эмбеддинги (float16) -> BiLSTM -> mean+max -> [+ признаки] -> логит."""

    def __init__(self, embeddings: torch.Tensor, n_extra: int, hidden: int = HIDDEN,
                 dropout: float = DROPOUT, pad_id: int = PAD):
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding.from_pretrained(embeddings, freeze=True, padding_idx=pad_id)
        self.lstm = nn.LSTM(embeddings.shape[1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * hidden + n_extra, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.emb(ids).float())
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
        mask = (ids != self.pad_id).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, -1e9).max(1).values
        return self.head(self.drop(torch.cat([mean, mx, extra], 1))).squeeze(-1)


def trainable_state(model: nn.Module) -> dict:
    """state_dict без замороженной матрицы эмбеддингов (её копия - сотни МБ)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("emb.")}


def restore(embeddings: torch.Tensor, n_extra: int, state: dict, hidden: int) -> BiLSTMRelevance:
    model = BiLSTMRelevance(embeddings, n_extra, hidden)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != {"emb.weight"} or unexpected:
        raise ValueError(f"состояние модели: нет {missing}, лишние {unexpected}")
    return model


def batches(seqs: list[list[int]], extra: np.ndarray, y: np.ndarray | None, batch_size: int,
            rng: np.random.Generator | None):
    """Батчи (ids, lengths, extra, y); rng - перемешивание, None - по порядку. / Батчтар."""
    order = rng.permutation(len(seqs)) if rng is not None else np.arange(len(seqs))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        lengths = torch.tensor([max(1, len(seqs[i])) for i in idx])
        ids = torch.full((len(idx), int(lengths.max())), PAD, dtype=torch.long)
        for row, i in enumerate(idx):
            ids[row, :len(seqs[i])] = torch.tensor(seqs[i], dtype=torch.long)
        yield (ids, lengths, torch.tensor(extra[idx], dtype=torch.float32),
               None if y is None else torch.tensor(y[idx], dtype=torch.float32))


def predict_logits(model: BiLSTMRelevance, seqs: list[list[int]], extra: np.ndarray) -> np.ndarray:
    """Логиты по порядку. / Логиттер."""
    model.eval()
    out = []
    with torch.no_grad():
        for ids, lengths, ex, _ in batches(seqs, extra, None, 128, None):
            out.append(model(ids, lengths, ex).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def make_loss(y: np.ndarray) -> nn.Module:
    """BCE с pos_weight = n_neg/n_pos обучающей части - единственный вес. / Шығын."""
    y = np.asarray(y, dtype=float)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / max(1.0, y.sum()),
                                                        dtype=torch.float32))


def fit(embeddings: torch.Tensor, train: tuple, val: tuple, *, max_epochs: int = MAX_EPOCHS,
        patience: int = PATIENCE, seed: int = SEED, hidden: int = HIDDEN,
        batch_size: int = BATCH_SIZE) -> tuple[dict, list[dict]]:
    """Обучение с ранней остановкой по валидационной потере. train/val = (seqs, extra, y)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seqs, extra, y = train
    model = BiLSTMRelevance(embeddings, extra.shape[1], hidden)
    loss_fn = make_loss(y)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    best, best_loss, bad, history = None, float("inf"), 0, []
    for epoch in range(max_epochs):
        t0 = time.time()
        model.train()
        for ids, lengths, ex, yb in batches(seqs, extra, y, batch_size, rng):
            opt.zero_grad()
            loss_fn(model(ids, lengths, ex), yb).backward()
            opt.step()
        val_logits = predict_logits(model, val[0], val[1])
        val_loss = float(loss_fn(torch.tensor(val_logits), torch.tensor(val[2], dtype=torch.float32)))
        history.append({"epoch": epoch, "val_loss": round(val_loss, 4), "seconds": round(time.time() - t0, 2)})
        if val_loss < best_loss - 1e-4:
            best_loss, bad = val_loss, 0
            best = trainable_state(model)
        else:
            bad += 1
            if bad >= patience:
                break
    return best, history


def validation_split(units: pd.DataFrame, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Валидационная часть обучающего фолда (~14 %), группы целы, стратификация по метке."""
    splitter = StratifiedGroupKFold(n_splits=VAL_SPLITS, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(units)), units["on_topic"], units["group"]))
    return train_idx, val_idx


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def cross_validate(units: pd.DataFrame, seqs: list[list[int]], extra: np.ndarray, embeddings: torch.Tensor, *,
                   sample_seqs: list[list[int]] | None = None, sample_extra: np.ndarray | None = None,
                   sample_ids: list[str] | None = None, hidden: int = HIDDEN, max_epochs: int = MAX_EPOCHS,
                   patience: int = PATIENCE, batch_size: int = BATCH_SIZE, seed: int = SEED,
                   parts_dir: Path | None = None, label: str = "",
                   identity: dict | None = None) -> tuple[rcv.CVResult, dict]:
    if parts_dir is not None and identity is None:
        identity = rv.run_identity()
    units = units.reset_index(drop=True)
    y = units["on_topic"].to_numpy(dtype=float)
    oof = np.full(len(units), np.nan)
    thresholds, platt, histories, sample_scores, sample_seconds = {}, {}, {}, {}, {}
    has_sample = sample_seqs is not None
    if has_sample and (sample_extra is None or sample_ids is None or len(sample_ids) != len(sample_seqs)):
        raise ValueError("выборке нужны sample_extra и sample_ids той же длины")
    for f in sorted(units["fold"].unique()):
        f = int(f)
        te_idx = np.flatnonzero((units["fold"] == f).to_numpy())
        test_ids = units["unit_id"].iloc[te_idx].astype(str).tolist()
        part = Path(parts_dir) / f"{label}_fold{f}.json" if parts_dir is not None else None
        saved = json.loads(part.read_text(encoding="utf-8")) if part is not None and part.is_file() else None
        if saved is not None and not rv.artifact_is_current(saved.get("run_identity"), identity):
            logger.warning("{}: записана коммитом {}, не переиспользуется, фолд обучается заново",
                           part.name, str((saved.get("run_identity") or {}).get("git_commit"))[:7])
            saved = None
        if saved is not None:
            if saved["unit_ids"] != test_ids:
                raise ValueError(f"{part.name}: другие единицы фолда — удалите части и запустите заново")
            if saved.get("sample_ids") != (list(sample_ids) if has_sample else None):
                raise ValueError(f"{part.name}: другая выборка v5 — удалите части и запустите заново")
            oof[te_idx] = saved["p_test"]
            thresholds[f] = saved["thresholds"]
            platt[f] = {k: tuple(v) for k, v in saved["platt"].items()}
            histories[f] = saved["history"]
            if has_sample:
                sample_scores[f] = np.asarray(saved["p_sample"])
                sample_seconds[f] = saved["sample_seconds"]
            continue
        tr_idx = np.flatnonzero(rcv.train_mask(units, f))
        u_tr = units.iloc[tr_idx].reset_index(drop=True)
        tr, va = validation_split(u_tr, seed)

        def pick(idx):
            return [seqs[tr_idx[i]] for i in idx]

        state, history = fit(embeddings, (pick(tr), extra[tr_idx[tr]], y[tr_idx[tr]]),
                             (pick(va), extra[tr_idx[va]], y[tr_idx[va]]),
                             max_epochs=max_epochs, patience=patience, seed=seed, hidden=hidden,
                             batch_size=batch_size)
        model = restore(embeddings, extra.shape[1], state, hidden)
        p_val = _sigmoid(predict_logits(model, pick(va), extra[tr_idx[va]]))
        thresholds[f], platt[f] = rcv.thresholds_and_platt(u_tr.iloc[va].reset_index(drop=True), p_val)
        oof[te_idx] = _sigmoid(predict_logits(model, [seqs[i] for i in te_idx], extra[te_idx]))
        histories[f] = history
        if has_sample:
            t0 = time.time()
            sample_scores[f] = _sigmoid(predict_logits(model, sample_seqs, sample_extra))
            sample_seconds[f] = round(time.time() - t0, 3)
        if part is not None:
            part.parent.mkdir(parents=True, exist_ok=True)
            _write_json(part, {"run_identity": identity, "fold": f, "unit_ids": test_ids,
                               "p_test": oof[te_idx].tolist(),
                               "thresholds": thresholds[f], "platt": platt[f], "history": history,
                               "train_units": int(len(tr)), "val_units": int(len(va)),
                               "sample_ids": list(sample_ids) if has_sample else None,
                               "p_sample": sample_scores[f].tolist() if has_sample else None,
                               "sample_seconds": sample_seconds.get(f)})
    if np.isnan(oof).any():
        raise ValueError("OOF: не все единицы получили прогноз")
    return rcv.CVResult(oof, thresholds, platt, sample_scores=sample_scores if has_sample else None,
                        sample_seconds=sample_seconds if has_sample else None), histories


# Команды / Командалар
def _smoke_units(units: pd.DataFrame, n_docs: int) -> pd.DataFrame:
    """n_docs документов (все их единицы), поровну по фолдам и меткам."""
    docs = units.drop_duplicates("doc_id_v3")
    per = max(1, n_docs // (docs["fold"].nunique() * 2))
    picked = docs.sample(frac=1.0, random_state=SEED).groupby(["fold", "on_topic"]).head(per)
    return units[units["doc_id_v3"].isin(picked["doc_id_v3"])].reset_index(drop=True)


def cv_command(out: Path, oof_out: Path, *, smoke: int | None, max_epochs: int, parts_dir: Path) -> dict:
    """
    CV M2 для наборов M2_KW_SETS, оценка обоих вариантов parallel, выборка v5 -
    финальной моделью каждого фолда; сводка out и OOF oof_out. / M2 командасы.
    """
    identity = rv.run_identity()
    torch.set_num_threads(4)
    t_start = time.time()
    system_before = renc.system_memory_mb()
    units, frames = rcv.build_training_units()
    sample, info = rcv.build_sample(units)
    if smoke:
        units = _smoke_units(units, smoke)
    tok = load_tokenizer()
    seqs = tokenize(tok, units["text"].tolist())
    sample_seqs = tokenize(tok, sample["text"].tolist())
    rcv.release_memory()
    with renc.MemorySampler() as load_mem:
        emb = load_full_embeddings()
    summary = {"run_identity": identity, "model": "M2", "smoke": smoke, "max_epochs": max_epochs,
               "sanity": rcv.sanity(units), "keyword_evidence": rcv.keyword_evidence(units), "v5_sample": info,
               "embedding": {"shape": list(emb.shape), "dtype": str(emb.dtype)},
               "units_truncated_at_256": int(sum(len(s) >= rv.MAX_TOKENS for s in seqs)),
               "memory": {"system_before": system_before, "load_window": load_mem.as_dict()}, "configs": {}}
    records = {}
    with renc.MemorySampler(interval_s=0.2) as run_mem:
        for kw in M2_KW_SETS:
            name = f"m2|kw={kw}"
            label = f"m2_{kw}" + (f"_smoke{smoke}" if smoke else "")
            t0 = time.time()
            res, hist = cross_validate(units, seqs, rcv.keyword_columns(units, kw), emb,
                                       sample_seqs=sample_seqs, sample_extra=rcv.keyword_columns(sample, kw),
                                       sample_ids=sample["unit_id"].tolist(),
                                       max_epochs=max_epochs, parts_dir=parts_dir, label=label,
                                       identity=identity)
            epochs = [h for fold in hist.values() for h in fold]
            sample_eval = (sample, info["v5_docs_by_cell"])
            summary["configs"][name] = {
                "config": name, "seconds": round(time.time() - t0, 1),
                "epochs_by_fold": {int(f): len(h) for f, h in hist.items()},
                "mean_epoch_s": round(float(np.mean([e["seconds"] for e in epochs])), 2) if epochs else None,
                "variants": {v: rcv.evaluate(units, res, v, frames, sample=sample_eval)
                             for v in rcv.PARALLEL_VARIANTS},
                "parallel_halves": (rcv.parallel_halves(units, res)
                                    if (units["half"] != "").any() else None),
                "unit_threshold_by_fold": {int(f): round(t["unit"], 4) for f, t in res.thresholds.items()},
                "v5_hours_estimate": round(rcv.v5_hours_from_sample(
                    float(np.mean(list(res.sample_seconds.values()))), sample, info), 3),
            }
            records[name] = rcv.oof_record(res, None)
            logger.info("{}: {} с", label, summary["configs"][name]["seconds"])
    summary["memory"]["run_window"] = run_mem.as_dict()
    summary["memory"]["process_end"] = renc.process_memory_mb()
    summary["seconds_total"] = round(time.time() - t_start, 1)
    rcv.write_oof(oof_out, identity, units, sample, records)
    rv.write_summary(summary, out)
    return summary


def oov_command(out: Path, per_layer: int = OOV_PER_LAYER) -> dict:
    tok = load_tokenizer()
    units = rcv.training_units()
    labelled_vocab = {t for s in tokenize(tok, units["text"].tolist()) for t in s}
    meta = pq.read_table(rv.V5_PATH, columns=["doc_id", "actor_type", "language"]).to_pandas()
    picked = meta.sample(frac=1.0, random_state=SEED).groupby("actor_type").head(per_layer)
    texts = pq.read_table(rv.V5_PATH, columns=["doc_id", "text"],
                          filters=pc.field("doc_id").isin(picked["doc_id"].tolist())).to_pandas()
    sample = renc.units_of(picked.merge(texts, on="doc_id", how="left"))
    sample_seqs = tokenize(tok, sample["text"].fillna("").tolist())
    by_layer = {}
    for layer, idx in sample.groupby("actor_type").groups.items():
        s = [sample_seqs[i] for i in sample.index.get_indexer(idx)]
        by_layer[layer] = {"units": len(s), "tokens": sum(map(len, s)),
                           "oov_before": round(oov_share(s, labelled_vocab), 4),
                           "oov_after": round(oov_share(s, None), 4)}
    unk = tok.unk_token_id
    total = sum(map(len, sample_seqs))
    summary = {
        "sanity": {"docs": len(picked), "units": len(sample), "null_text": int(sample["text"].isna().sum()),
                   "by_layer": picked["actor_type"].value_counts().to_dict(),
                   "by_language": picked["language"].value_counts().to_dict()},
        "labelled_vocab_tokens": len(labelled_vocab), "full_matrix_rows": len(tok),
        "tokens": total,
        "oov_before": round(oov_share(sample_seqs, labelled_vocab), 4),
        "oov_after": round(oov_share(sample_seqs, None), 4),
        "tokenizer_unk_share": round(sum(t == unk for s in sample_seqs for t in s) / max(1, total), 6),
        "docs_with_oov_before": round(float(np.mean([any(t not in labelled_vocab for t in s)
                                                     for s in sample_seqs])), 4),
        "by_layer": by_layer,
    }
    rv.write_summary(summary, out)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M2: BiLSTM")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("cv", help="кросс-валидация M2 (с продолжением после прерывания)")
    cv.add_argument("--smoke", type=int, default=None, help="только N документов (смоук)")
    cv.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    cv.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    cv.add_argument("--out", type=Path, default=None)
    oov = sub.add_parser("oov", help="доля OOV на выборке v5: до и после полной матрицы")
    oov.add_argument("--per-layer", type=int, default=OOV_PER_LAYER)
    oov.add_argument("--out", type=Path, default=rv.TRAINING_DIR / "oov_bilstm.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    if args.cmd == "cv":
        suffix = f"_smoke{args.smoke}" if args.smoke else ""
        out = args.out or rv.TRAINING_DIR / f"cv_m2{suffix}.json"
        cv_command(out, rv.TRAINING_DIR / f"oof_m2{suffix}.json", smoke=args.smoke, max_epochs=args.max_epochs,
                   parts_dir=args.parts_dir)
    else:
        out = args.out
        oov_command(out, args.per_layer)
    logger.info("Сводка: {}", out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
