from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from loguru import logger

import filter_and_annotate as fa
import relevance_v0 as rv

ENCODERS: dict[str, dict] = rv.MODEL_CONFIG["M3"]["encoders"]
SMOKE_SEED: int = 42
LONG_TOKENS: int = 512
CHUNK_TOKENS: int = rv.MAX_TOKENS
VARIANT_MAX: dict[str, int] = {"a": rv.MAX_TOKENS, "b": LONG_TOKENS}
VARIANTS: tuple[str, ...] = ("a", "b", "c")
BATCH_SIZE: int = 16
CACHE_DIR: Path = rv.PROJECT_ROOT / "models" / "relevance_v1" / "embeddings"
SELF_CHECK_TOL: float = 1e-4


# 1. Память (Windows API через ctypes; вне Windows - None) / Жад
class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64)]


PROCESS_MEMORY_KEYS: tuple[str, ...] = ("working_set_mb", "peak_working_set_mb", "private_mb", "peak_private_mb")


def process_memory_mb() -> dict[str, float | None]:
    """
    Рабочий набор (с файловыми страницами mmap) и private bytes (commit - то, что
    без RAM ушло бы в файл подкачки) процесса, текущие и пиковые за жизнь, МБ.
    """
    if sys.platform != "win32":
        return dict.fromkeys(PROCESS_MEMORY_KEYS)
    import ctypes.wintypes as wt

    # Явные типы: псевдо-дескриптор процесса (-1) иначе обрезается до 32 бит.
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    pmc = _ProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(pmc)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise OSError("GetProcessMemoryInfo не сработал")
    mb = 2 ** 20
    return {"working_set_mb": round(pmc.WorkingSetSize / mb, 1),
            "peak_working_set_mb": round(pmc.PeakWorkingSetSize / mb, 1),
            "private_mb": round(pmc.PagefileUsage / mb, 1),
            "peak_private_mb": round(pmc.PeakPagefileUsage / mb, 1)}


def system_memory_mb() -> dict[str, float]:
    """Вся и свободная физическая память, МБ; вне Windows - None. / Жүйе жады, МБ."""
    if sys.platform != "win32":
        return {"total_mb": None, "free_mb": None}
    ms = _MemoryStatusEx()
    ms.dwLength = ctypes.sizeof(ms)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        raise OSError("GlobalMemoryStatusEx не сработал")
    return {"total_mb": round(ms.ullTotalPhys / 2**20), "free_mb": round(ms.ullAvailPhys / 2**20)}


class MemorySampler:

    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self.peak_ws_mb: float | None = None
        self.peak_private_mb: float | None = None
        self.n_samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        m = process_memory_mb()
        if m["working_set_mb"] is None:
            self.n_samples += 1
            return
        self.peak_ws_mb = max(self.peak_ws_mb or 0.0, m["working_set_mb"])
        self.peak_private_mb = max(self.peak_private_mb or 0.0, m["private_mb"])
        self.n_samples += 1

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self) -> "MemorySampler":
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def as_dict(self) -> dict:
        return {"peak_working_set_mb": self.peak_ws_mb, "peak_private_mb": self.peak_private_mb,
                "samples": self.n_samples}


# 2. Энкодеры и варианты входа
def model_config(name: str, *, local_files_only: bool = False) -> dict:
    """config.json энкодера на закреплённой ревизии. / Энкодер конфигі."""
    from huggingface_hub import hf_hub_download

    spec = ENCODERS[name]
    path = hf_hub_download(spec["repo"], "config.json", revision=spec["revision"],
                           local_files_only=local_files_only)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def max_input_tokens(name: str, *, local_files_only: bool = False) -> int:
    """
    Предел входа модели в токенах со спецтокенами: max_position_embeddings, у
    XLM-R/RoBERTa минус 2 (позиции паддинга). / Модель кірісінің шегі.
    """
    cfg = model_config(name, local_files_only=local_files_only)
    offset = 2 if cfg["model_type"] in ("xlm-roberta", "roberta") else 0
    return int(cfg["max_position_embeddings"]) - offset


def st_default_max_seq_length(name: str, *, local_files_only: bool = False) -> int | None:
    """max_seq_length из sentence_bert_config.json (умолчание библиотеки, не предел модели)."""
    from huggingface_hub import hf_hub_download

    spec = ENCODERS[name]
    path = hf_hub_download(spec["repo"], "sentence_bert_config.json", revision=spec["revision"],
                           local_files_only=local_files_only)
    return json.loads(Path(path).read_text(encoding="utf-8")).get("max_seq_length")


def load_tokenizer(name: str, *, local_files_only: bool = False):
    from transformers import AutoTokenizer

    spec = ENCODERS[name]
    return AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"],
                                         local_files_only=local_files_only)


def load_encoder(name: str, *, local_files_only: bool = False):
    from sentence_transformers import SentenceTransformer

    spec = ENCODERS[name]
    model = SentenceTransformer(spec["repo"], revision=spec["revision"], device="cpu",
                                trust_remote_code=False, local_files_only=local_files_only,
                                model_kwargs={"use_safetensors": True})
    model.max_seq_length = max_input_tokens(name, local_files_only=local_files_only)
    model.eval()
    return model


def prefix_ids(tokenizer, name: str) -> list[int]:
    prefix = ENCODERS[name]["prefix"]
    return tokenizer(prefix, add_special_tokens=False)["input_ids"] if prefix else []


def full_ids(tokenizer, name: str, text: str) -> list[int]:
    """Все id: [CLS] + префикс + текст + [SEP], без обрезки. / Барлық id."""
    return tokenizer(ENCODERS[name]["prefix"] + text, add_special_tokens=True, truncation=False)["input_ids"]


def chunk_ids(full: list[int], n_prefix: int, max_tokens: int) -> list[list[int]]:
    """Куски <= max_tokens: каждый = [CLS] + префикс + следующая часть тела + [SEP];"""
    head, tail, body = full[:1 + n_prefix], full[-1:], full[1 + n_prefix:-1]
    step = max_tokens - len(head) - len(tail)
    if step < 1:
        raise ValueError(f"кусок {max_tokens} не вмещает спецтокены и префикс")
    return [head + body[i:i + step] + tail for i in range(0, max(len(body), 1), step)]


def variant_inputs(tokenizer, name: str, text: str, variant: str) -> list[list[int]]:
    """Входы модели для единицы: (a)/(b) - один обрезанный, (c) - куски. / Кірістер."""
    full = full_ids(tokenizer, name, text)
    if variant in VARIANT_MAX:
        limit = VARIANT_MAX[variant]
        return [full if len(full) <= limit else full[:limit - 1] + full[-1:]]
    if variant == "c":
        p = prefix_ids(tokenizer, name)
        if full[1:1 + len(p)] != p:
            raise ValueError("префикс карточки токенизирован не отдельно от текста")
        return chunk_ids(full, len(p), CHUNK_TOKENS)
    raise ValueError(f"неизвестный вариант: {variant}")


def batch_features(batch: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """input_ids с паддингом и маска внимания. / Паддинг және маска."""
    n = max(len(s) for s in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, s in enumerate(batch):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def encode_ids(model, inputs: list[list[int]], pad_id: int, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Нормированные эмбеддинги готовых списков id (модули SentenceTransformer:"""
    dim = model.get_embedding_dimension()
    out = np.zeros((len(inputs), dim), dtype=np.float32)
    order = np.argsort([-len(s) for s in inputs], kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            emb = model(batch_features([inputs[i] for i in idx], pad_id))["sentence_embedding"]
            out[idx] = torch.nn.functional.normalize(emb.float(), dim=1).numpy()
    return out


def pool_chunks(chunk_emb: np.ndarray, owner: np.ndarray, n_units: int) -> np.ndarray:
    """Среднее эмбеддингов кусков каждой единицы, затем L2-нормировка. / Орташа + норма."""
    owner = np.asarray(owner)
    counts = np.bincount(owner, minlength=n_units)
    if len(counts) != n_units or (counts == 0).any():
        raise ValueError("у единицы нет кусков или кусок чужой единицы")
    sums = np.zeros((n_units, chunk_emb.shape[1]))
    np.add.at(sums, owner, chunk_emb)
    mean = sums / counts[:, None]
    return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


def encode_units(model, tokenizer, name: str, texts: list[str], variant: str,
                 batch_size: int = BATCH_SIZE) -> tuple[np.ndarray, list[int], int]:
    """(эмбеддинги единиц, число входов на единицу, всего токенов во входах)."""
    per_unit = [variant_inputs(tokenizer, name, t, variant) for t in texts]
    flat = [ids for ins in per_unit for ids in ins]
    owner = np.repeat(np.arange(len(texts)), [len(ins) for ins in per_unit])
    emb = encode_ids(model, flat, tokenizer.pad_token_id, batch_size)
    return (pool_chunks(emb, owner, len(texts)) if len(texts) else emb,
            [len(ins) for ins in per_unit], int(sum(len(i) for i in flat)))


# 3. Кэш эмбеддингов (без pickle)
def _text_hashes(texts) -> list[str]:
    return [hashlib.sha256(str(t).encode("utf-8")).hexdigest()[:16] for t in texts]


def cache_paths(name: str, variant: str, cache_dir: Path | None = None) -> tuple[Path, Path]:
    d = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    return d / f"{name}_{variant}.npy", d / f"{name}_{variant}.json"


def cache_exists(name: str, variant: str, cache_dir: Path | None = None) -> bool:
    return all(p.is_file() for p in cache_paths(name, variant, cache_dir))


def save_cached(name: str, variant: str, emb: np.ndarray, units: pd.DataFrame, extra: dict,
                cache_dir: Path | None = None, *, identity: dict) -> None:
    """Эмбеддинги .npy (allow_pickle=False) + JSON: единицы, хэши текстов, модель, коммит записи."""
    npy, meta = cache_paths(name, variant, cache_dir)
    npy.parent.mkdir(parents=True, exist_ok=True)
    spec = ENCODERS[name]
    info = {"encoder": name, "repo": spec["repo"], "revision": spec["revision"], "prefix": spec["prefix"],
            "variant": variant, "shape": list(emb.shape), "unit_ids": units["unit_id"].astype(str).tolist(),
            "text_sha256_16": _text_hashes(units["text"]), "run_identity": identity, **extra}
    tmp = npy.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(emb, dtype=np.float32), allow_pickle=False)
    os.replace(tmp, npy)
    tmp = meta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, meta)


def load_cached(name: str, variant: str, units: pd.DataFrame, cache_dir: Path | None = None, *,
                current: dict | None = None) -> tuple[np.ndarray, dict]:
    """
    Кэш для этих единиц в этом порядке с этими текстами, записанный коммитом HEAD при
    чистом коде (rv.require_current) - иначе ошибка, а не тихое переиспользование.
    """
    npy, meta = cache_paths(name, variant, cache_dir)
    info = json.loads(meta.read_text(encoding="utf-8"))
    rv.require_current(info.get("run_identity"), f"кэш эмбеддингов {name}/{variant}",
                       f"venv\\Scripts\\python scripts\\relevance_encoders.py encode --encoder {name}", current=current)
    if info["unit_ids"] != units["unit_id"].astype(str).tolist():
        raise ValueError(f"кэш {name}/{variant}: другие единицы или порядок")
    if info["text_sha256_16"] != _text_hashes(units["text"]):
        raise ValueError(f"кэш {name}/{variant}: тексты изменились")
    emb = np.load(npy, allow_pickle=False)
    if list(emb.shape) != info["shape"]:
        raise ValueError(f"кэш {name}/{variant}: форма {emb.shape} ≠ {info['shape']}")
    return emb, info


# 4. Кодирование размеченных единиц
def self_check(model, tokenizer, name: str, texts: list[str]) -> float:
    """max |encode_ids(a) - SentenceTransformer.encode| на выборке; > допуска - ошибка."""
    saved = model.max_seq_length
    model.max_seq_length = rv.MAX_TOKENS
    try:
        ref = model.encode([ENCODERS[name]["prefix"] + t for t in texts], normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    finally:
        model.max_seq_length = saved
    got = encode_ids(model, [variant_inputs(tokenizer, name, t, "a")[0] for t in texts], tokenizer.pad_token_id)
    diff = float(np.abs(got - ref).max())
    if diff > SELF_CHECK_TOL:
        raise AssertionError(f"{name}: encode_ids ≠ SentenceTransformer.encode ({diff:.2e})")
    return diff


def encode_variant(model, tokenizer, name: str, texts: list[str], variant: str, batch_size: int,
                   groups: np.ndarray, long: np.ndarray, base: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """Эмбеддинги единиц вариантом variant с временем по ячейке и части. (a) кодирует"""
    groups, long = np.asarray(groups), np.asarray(long, dtype=bool)
    if variant == "a":
        emb = np.zeros((len(texts), model.get_embedding_dimension()), dtype=np.float32)
    else:
        if base is None:
            raise ValueError(f"({variant}) строится на эмбеддингах (a)")
        emb = base.copy()
    timing = {}
    for g in sorted(pd.unique(groups)):
        parts = (("short", ~long), ("long", long)) if variant == "a" else (("long", long),)
        for part, mask in parts:
            idx = np.flatnonzero((groups == g) & mask)
            if not len(idx):
                continue
            t0 = time.time()
            e, n_in, n_tok = encode_units(model, tokenizer, name, [texts[i] for i in idx], variant, batch_size)
            emb[idx] = e
            timing[f"{g}|{part}"] = {"units": int(len(idx)), "inputs": int(sum(n_in)), "tokens": n_tok,
                                     "seconds": round(time.time() - t0, 3)}
    return emb, timing


def v5_hours(timing: dict, variant: str, sample_units: dict, v5_units: dict) -> float:
    """Часы скоринга всего v5 вариантом variant по времени выборки, постстратифицированно:"""
    missing = sorted(set(v5_units) - set(sample_units))
    if missing:
        raise ValueError(f"ячейки v5 без единиц в выборке: {missing}")
    total = 0.0
    for cell, n_v5 in v5_units.items():
        short = timing["a"].get(f"{cell}|short", {}).get("seconds", 0.0)
        long = timing[variant].get(f"{cell}|long", {}).get("seconds", 0.0)
        total += n_v5 / sample_units[cell] * (short + long)
    return total / 3600


def encode_labelled(name: str, variants: list[str], batch_size: int, out: Path) -> dict:
    import relevance_cv as rcv

    identity = rv.run_identity()
    torch.set_num_threads(4)
    system_before = system_memory_mb()
    units = rcv.training_units()
    sample, sample_info = rcv.build_sample(units)
    sets = {"labelled": (units, np.array(["labelled"] * len(units))), "v5sample": (sample, sample["cell"].to_numpy())}
    rcv.release_memory()
    before_load = process_memory_mb()  # база: Python + torch + единицы + выборка
    t0 = time.time()
    with MemorySampler() as load_mem:
        model = load_encoder(name)
        tokenizer = model.tokenizer
    load_s = time.time() - t0
    after_load = process_memory_mb()
    tokens = {k: np.array([len(full_ids(tokenizer, name, t)) for t in u["text"]]) for k, (u, _) in sets.items()}
    lab_texts = units["text"].tolist()
    check_idx = list(range(6)) + [int(np.argmax(tokens["labelled"]))]
    diff = self_check(model, tokenizer, name, [lab_texts[i] for i in check_idx])
    embs = {k: {} for k in sets}
    per_variant = {}
    for v in ["a"] + [v for v in variants if v != "a"]:  # (a) - основа для (b) и (c)
        timing = {}
        with MemorySampler() as mem:
            t0 = time.time()
            for k, (u, groups) in sets.items():
                embs[k][v], timing[k] = encode_variant(model, tokenizer, name, u["text"].tolist(), v, batch_size,
                                                       groups, tokens[k] > rv.MAX_TOKENS, embs[k].get("a"))
            seconds = time.time() - t0
        save_cached(name, v, embs["labelled"][v], units, {"tokens": tokens["labelled"].tolist(),
                                                          "batch_size": batch_size}, identity=identity)
        save_cached(name, f"{v}_v5sample", embs["v5sample"][v], sample, {"tokens": tokens["v5sample"].tolist(),
                                                                         "batch_size": batch_size}, identity=identity)
        per_variant[v] = {"seconds": round(seconds, 2), "timing": timing, "steady_memory_window": mem.as_dict(),
                          "embedding_finite": bool(all(np.isfinite(embs[k][v]).all() for k in sets)),
                          "labelled_units_differing_from_a": int(
                              (np.abs(embs["labelled"][v] - embs["labelled"]["a"]).max(axis=1) > 1e-6).sum())}
        logger.info("{} ({}): {} с", name, v, round(seconds, 1))
    sample_units_by_cell = sample["cell"].value_counts().astype(int).to_dict()
    sample_timing = {v: rec["timing"]["v5sample"] for v, rec in per_variant.items()}
    v5 = {"method": "sample seconds per cell, post-stratified to v5 units per cell",
          "hours": {v: round(v5_hours(sample_timing, v, sample_units_by_cell, sample_info["v5_units_by_cell"]), 2)
                    for v in per_variant}}
    docs = units.drop_duplicates("doc_id_v3")
    lab_tokens = tokens["labelled"]
    long = lab_tokens > rv.MAX_TOKENS
    summary = {
        "run_identity": identity,
        "encoder": name, **{k: ENCODERS[name][k] for k in ("repo", "revision", "prefix")},
        "max_input_tokens": max_input_tokens(name),
        "model_config": {k: model_config(name).get(k) for k in ("model_type", "max_position_embeddings")},
        "st_default_max_seq_length": st_default_max_seq_length(name),
        "batch_size": batch_size, "threads": torch.get_num_threads(),
        "sanity": {"units": len(units), "docs": len(docs), "null_text": int(units["text"].isna().sum()),
                   "units_by_layer": units["actor_type"].value_counts().to_dict(),
                   "units_by_lang_v5": units["lang_v5"].value_counts().to_dict(),
                   "units_over_256": int(long.sum()), "units_over_512": int((lab_tokens > LONG_TOKENS).sum()),
                   "long_by_layer": units[long]["actor_type"].value_counts().to_dict(),
                   "long_on_topic": int(units.loc[long, "on_topic"].sum()),
                   "max_tokens": int(lab_tokens.max()),
                   "max_tokens_unit": units.loc[int(np.argmax(lab_tokens)), "unit_id"]},
        "v5_sample": {**sample_info, "units_by_cell": sample_units_by_cell,
                      "units_over_256": int((tokens["v5sample"] > rv.MAX_TOKENS).sum()),
                      "null_text": int(sample["text"].isna().sum()),
                      "by_lang_v5": sample.drop_duplicates("doc_id_v3")["lang_v5"].value_counts().to_dict()},
        "self_check_max_abs_diff": diff,
        "memory": {"system_before": system_before, "before_load": before_load, "load_window": load_mem.as_dict(),
                   "after_load": after_load, "process_end": process_memory_mb()},
        "load_s": round(load_s, 1), "variants": per_variant, "v5_estimate": v5,
    }
    rv.write_summary(summary, out)
    return summary


# 5. Смоук-замер checkpoint 1
def encode(model, texts: list[str], name: str, batch_size: int = 32) -> np.ndarray:
    """Нормированные эмбеддинги float32 с префиксом карточки (SentenceTransformer)."""
    prefix = ENCODERS[name]["prefix"]
    emb = model.encode([prefix + t for t in texts], batch_size=batch_size,
                       normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return emb.astype(np.float32)


def token_counts(model, texts: list[str], name: str) -> np.ndarray:
    """Число токенов с префиксом и спецтокенами, без обрезки. / Токен саны."""
    prefix = ENCODERS[name]["prefix"]
    enc = model.tokenizer([prefix + t for t in texts], add_special_tokens=True, truncation=False)
    return np.array([len(ids) for ids in enc["input_ids"]])


def smoke_sample(n: int) -> pd.DataFrame:
    """
    n документов v5, по n/10 из каждого дециля word_count (по рангу): распределение
    длины как у v5. Тексты читаются только для выбранных doc_id.
    """
    meta = pq.read_table(rv.V5_PATH, columns=["doc_id", "word_count", "language", "actor_type"]).to_pandas()
    decile = (meta["word_count"].rank(method="first") * 10 / (len(meta) + 1)).astype(int)
    picked = (meta.groupby(decile, group_keys=False)
              .apply(lambda g: g.sample(n=max(1, n // 10), random_state=SMOKE_SEED)))
    texts = pq.read_table(rv.V5_PATH, columns=["doc_id", "text"],
                          filters=pc.field("doc_id").isin(picked["doc_id"].tolist())).to_pandas()
    return picked.merge(texts, on="doc_id", how="left")


def units_of(df: pd.DataFrame) -> pd.DataFrame:
    """Единицы кодирования: parallel -> две половины. / Кодтау бірліктері."""
    rows = []
    for _, r in df.iterrows():
        if r["language"] == "parallel":
            kz, ru = fa.split_parallel(r["text"])
            rows += [{**r.to_dict(), "text": kz, "half": "kz"}, {**r.to_dict(), "text": ru, "half": "ru"}]
        else:
            rows.append({**r.to_dict(), "half": ""})
    return pd.DataFrame(rows)


def v5_token_estimate(ratio: dict[str, float]) -> pd.DataFrame:
    """
    Оценка токенов каждого документа v5 по word_count x (токенов на слово для языка),
    у parallel - две половины по половине слов. Только колонки word_count, language,
    """
    meta = pq.read_table(rv.V5_PATH, columns=["word_count", "language", "actor_type"]).to_pandas()
    r = meta["language"].map(lambda lang: ratio.get(lang, ratio["_all"]))
    par = meta["language"] == "parallel"
    raw = np.where(par, r * meta["word_count"] / 2, r * meta["word_count"]) + 2
    meta["units"] = np.where(par, 2, 1)
    meta["tokens_raw"] = raw
    meta["tokens_used"] = np.minimum(raw, rv.MAX_TOKENS) * meta["units"]
    meta["truncated_units"] = np.where(raw > rv.MAX_TOKENS, meta["units"], 0)
    return meta


def labelled_truncation(model, name: str) -> dict:
    """Обрезка > MAX_TOKENS среди 645 единиц размеченных, по слою. / 620 құжаттың қиылуы."""
    import training_labels as TL

    joined = rv.join_v5(TL.load_training_labels())
    units = rv.expand_parallel(joined.assign(fold=0, group=joined["doc_id_v3"]))
    n_tok = token_counts(model, units["text"].tolist(), name)
    units = units.assign(tokens=n_tok, truncated=n_tok > rv.MAX_TOKENS)
    by_layer = units.groupby("layer")["truncated"].agg(["sum", "size"])
    return {"units": len(units), "truncated": int(units["truncated"].sum()),
            "by_layer": {k: {"truncated": int(v["sum"]), "units": int(v["size"])} for k, v in by_layer.iterrows()},
            "max_tokens_unit": units.loc[units["tokens"].idxmax(), "unit_id"],
            "max_tokens": int(units["tokens"].max())}


def smoke(name: str, n: int, out: Path) -> dict:
    """Замер одного энкодера на n документах v5 (256 токенов); пишет сводку out."""
    mem0 = {**system_memory_mb(), **process_memory_mb()}
    sample = smoke_sample(n)
    units = units_of(sample)
    t0 = time.time()
    model = load_encoder(name)
    model.max_seq_length = rv.MAX_TOKENS
    load_s = time.time() - t0
    mem_loaded = process_memory_mb()
    n_tok = token_counts(model, units["text"].tolist(), name)
    units = units.assign(tokens=n_tok, words=units["text"].str.split().str.len())
    t0 = time.time()
    emb = encode(model, units["text"].tolist(), name)
    enc_s = time.time() - t0
    mem_enc = process_memory_mb()
    used = np.minimum(n_tok, rv.MAX_TOKENS)
    ratio = {"_all": float(units["tokens"].sum() / max(1, units["words"].sum()))}
    for lang, g in units.groupby("language"):
        if g["words"].sum() >= 200:
            ratio[lang] = float(g["tokens"].sum() / g["words"].sum())
    est = v5_token_estimate(ratio)
    tok_per_s = float(used.sum() / enc_s)
    units_per_s = len(units) / enc_s
    summary = {
        "encoder": name, **{k: ENCODERS[name][k] for k in ("repo", "revision", "prefix")},
        "max_tokens": rv.MAX_TOKENS,
        "sanity": {"rows_in": len(sample), "units": len(units),
                   "null_text": int(sample["text"].isna().sum()),
                   "by_layer": sample["actor_type"].value_counts().to_dict(),
                   "by_language": sample["language"].value_counts().to_dict(),
                   "embedding_shape": list(emb.shape),
                   "embedding_finite": bool(np.isfinite(emb).all())},
        "memory": {"system_before": mem0, "after_load": mem_loaded, "after_encode": mem_enc},
        "timing": {"load_s": round(load_s, 1), "encode_s": round(enc_s, 2),
                   "tokens_used": int(used.sum()), "tokens_per_s": round(tok_per_s, 1),
                   "units_per_s": round(units_per_s, 2),
                   "sample_truncated_units": int((n_tok > rv.MAX_TOKENS).sum())},
        "tokens_per_word": {k: round(v, 3) for k, v in ratio.items()},
        "v5_estimate": {
            "docs": len(est), "units": int(est["units"].sum()),
            "tokens_used": int(est["tokens_used"].sum()),
            "hours_by_tokens": round(est["tokens_used"].sum() / tok_per_s / 3600, 2),
            "hours_by_units": round(est["units"].sum() / units_per_s / 3600, 2),
            "truncated_units_by_layer": est.groupby("actor_type")["truncated_units"].sum().astype(int).to_dict(),
            "units_by_layer": est.groupby("actor_type")["units"].sum().astype(int).to_dict(),
        },
        "labelled_truncation": labelled_truncation(model, name),
    }
    rv.write_summary(summary, out)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M3: энкодеры предложений")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("smoke", help="замер памяти и времени на n документах v5 (checkpoint 1)")
    sm.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    sm.add_argument("--n", type=int, default=100)
    sm.add_argument("--out", type=Path, default=None)
    en = sub.add_parser("encode", help="кодирование 645 размеченных единиц вариантами a/b/c в кэш")
    en.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    en.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    en.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    en.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "smoke":
        out = args.out or rv.TRAINING_DIR / f"smoke_{args.encoder}.json"
        smoke(args.encoder, args.n, out)
    else:
        out = args.out or rv.TRAINING_DIR / f"encode_{args.encoder}.json"
        encode_labelled(args.encoder, args.variants, args.batch_size, out)
    logger.info("Сводка: {}", out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
