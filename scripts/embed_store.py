from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from loguru import logger

import relevance_cv as rcv
import relevance_diagnostics as rdg
import relevance_score as rs
import relevance_v0 as rv
import stage_done as sd
import parquet_io as pio

STORE_DIR: Path = rv.PROJECT_ROOT / "models" / "embeddings_v5"
PARTS_DIR: Path = STORE_DIR / "parts"
KZ_PART = "halves_kz.parquet"
STORE_PATH: Path = STORE_DIR / "v5_e5-small_b.parquet"
SUMMARY_DIR: Path = rv.PROJECT_ROOT / "logs" / "embed_store"
# verify воспроизводит p модели v0 (M3 на e5), не rs.MODEL_DIR (relevance v1, M2)
V0_MODEL_DIR: Path = rv.PROJECT_ROOT / "models" / "relevance_v0" / "final"
V0_SCORED_PATH: Path = rv.PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored.parquet"
ENCODER: str = "e5-small"
LONG_VARIANT: str = "b"
PARALLEL_HALF: str = "ru"
BATCH_DOCS: int = rs.BATCH_DOCS
METADATA_KEY: bytes = b"embedding_store"
READ_COLUMNS: tuple[str, ...] = ("doc_id", "language", "text")
KW_COLUMNS: tuple[str, ...] = ("doc_id", "language", "actor_type", "n_keywords_self", "parent_keyword_pass")
STORE_COLUMNS: tuple[str, ...] = ("doc_id", "unit", "emb")
# Допуски заданы до прогона. float16 округляет к ближайшему: |x16 - x| <= 2^-11*|x|
HALF_REL: float = 2.0 ** -11
ABS_FLOOR: float = 1e-5
NORM_TOL: float = 2e-3
P_TOL: float = 1e-2
FRESH_P_TOL: float = 1e-4
FRESH_N: int = 200
FRESH_PARALLEL: int = 10
CHUNK_ROWS: int = 20_000


# 1. Конфигурация и единицы
def store_config(dim: int | None = None) -> dict:
    """
    Конфигурация кодирования: энкодер и его ревизия, префикс, вариант длинных
    текстов, предел токенов, половина parallel, тип и размерность. dim=None -
    """
    import relevance_encoders as renc

    spec = renc.ENCODERS[ENCODER]
    if dim is None:
        dim = int(renc.model_config(ENCODER)["hidden_size"])
    return {"encoder": ENCODER, "repo": spec["repo"], "revision": spec["revision"], "prefix": spec["prefix"],
            "long_variant": LONG_VARIANT, "max_tokens": renc.VARIANT_MAX[LONG_VARIANT],
            "parallel_half": PARALLEL_HALF, "dtype": "float16", "normalised": True, "dim": int(dim)}


def doc_units(docs: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Тексты кодирования документов (порядок docs) и их единица: "" - весь текст,
    "ru" - русская половина parallel, нарезанная как у скоринга (rv.expand_parallel).
    """
    if docs.empty:
        return [], []
    no_text = docs.loc[~docs["text"].map(lambda t: isinstance(t, str)), "doc_id"].astype(str).tolist()
    if no_text:
        raise ValueError(f"документы без текста: {len(no_text)}, напр. {no_text[:5]}")
    units = rv.expand_parallel(docs.rename(columns=rs.V5_RENAME))
    units = units[units["half"] != "kz"]
    if units["doc_id_v3"].astype(str).tolist() != docs["doc_id"].astype(str).tolist():
        raise ValueError("единицы кодирования не совпадают с документами батча")
    return units["text"].tolist(), units["half"].tolist()


# 2. Части
def emb_array(emb: np.ndarray, dim: int) -> pa.FixedSizeListArray:
    """float32 [n, dim] -> fixed_size_list<halffloat>[dim] (округление к ближайшему)."""
    e = np.asarray(emb, dtype=np.float32).reshape(-1, dim)
    e16 = np.ascontiguousarray(e.astype(np.float16))
    return pa.FixedSizeListArray.from_arrays(pa.array(e16.reshape(-1), pa.float16()), dim)


def emb_matrix(column, dim: int) -> np.ndarray:
    """Колонка emb -> float16 [n, dim]. / emb бағаны -> матрица."""
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    return arr.flatten().to_numpy(zero_copy_only=False).reshape(-1, dim)


def store_schema(dim: int) -> pa.Schema:
    return pa.schema([("doc_id", pa.large_string()), ("unit", pa.string()), ("emb", pa.list_(pa.float16(), dim))])


def _table(ids: list[str], units: list[str], emb: np.ndarray, dim: int) -> pa.Table:
    return pa.Table.from_arrays([pa.array(ids, pa.large_string()), pa.array(units, pa.string()), emb_array(emb, dim)],
                                schema=store_schema(dim))


def write_part(part: Path, ids: list[str], units: list[str], emb: np.ndarray, meta: dict) -> None:
    dim = meta["config"]["dim"]
    if len(emb) != len(ids) or (len(emb) and np.asarray(emb).shape[1] != dim):
        raise ValueError(f"эмбеддинги {np.asarray(emb).shape} ≠ документам {len(ids)} × {dim}")
    table = _table(ids, units, emb, dim)
    table = table.replace_schema_metadata({METADATA_KEY: json.dumps(meta, ensure_ascii=False).encode("utf-8")})
    tmp = part.with_name(part.name + ".tmp")
    pio.write_table(table, tmp)
    os.replace(tmp, part)


def _part_meta(path: Path) -> dict:
    return json.loads((pio.read_schema(path).metadata or {})[METADATA_KEY])


def part_is_reusable(part: Path, meta: dict) -> bool:
    """Часть того же коммита (чистый код), конфигурации, v5, батча и документов."""
    if not part.is_file():
        return False
    try:
        md = _part_meta(part)
    except (KeyError, ValueError, OSError, pa.ArrowException):
        return False
    return (rv.artifact_is_current(md.get("run_identity"), meta["run_identity"])
            and all(md.get(k) == meta[k] for k in ("config", "v5_sha256", "doc_ids_sha256", "batch")))


def labelled_kz_ids() -> list[str]:
    """Документы с kz-половиной среди единиц CV тональности (решение G), отсортировано."""
    import sentiment_run as sr

    units = sr.build_data()[0]
    return sorted(units.loc[units["half"] == "kz", "doc_id_v3"].astype(str).unique().tolist())


def store_machine() -> dict:
    """Машина хранилища в форме, которую сверяет sentiment_run.e5_inputs."""
    import sentiment_run as sr

    return sr.machine_of(sr.environment("cpu"))


def _kz_texts(v5_path: Path, kz_ids: list[str]) -> list[str]:
    """Казахские половины документов kz_ids (нарезка как у CV); нет документа или не parallel - ValueError."""
    docs = pio.read_table(v5_path, columns=list(READ_COLUMNS), filters=pc.field("doc_id").isin(
        pa.array(kz_ids, pio.read_schema(v5_path).field("doc_id").type))).to_pandas()
    docs = docs.set_index("doc_id", drop=False)
    missing = [i for i in kz_ids if i not in docs.index]
    if missing:
        raise ValueError(f"kz-половины: нет в v5 {len(missing)}, напр. {missing[:5]}")
    docs = docs.loc[kz_ids]
    wrong = docs.loc[docs["language"] != "parallel", "doc_id"].tolist()
    if wrong:
        raise ValueError(f"kz-половины: не parallel {len(wrong)}, напр. {wrong[:5]}")
    units = rv.expand_parallel(docs.reset_index(drop=True).rename(columns=rs.V5_RENAME))
    return units.loc[units["half"] == "kz", "text"].tolist()


def encode_kz_halves(v5_path: Path, encode, parts_dir: Path, *, kz_ids: list[str], identity: dict, v5_sha: str,
                     config: dict) -> dict:
    """kz-половины -> parts_dir/halves_kz.parquet; текущая часть не пересчитывается; пустой список - части нет."""
    if not kz_ids:
        return {"kz_halves": 0, "computed": 0, "reused": 0}
    parts_dir = Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    meta = {"run_identity": identity, "config": config, "v5_sha256": v5_sha, "doc_ids_sha256": rs._ids_sha(kz_ids),
            "batch": "kz"}
    part = parts_dir / KZ_PART
    if part_is_reusable(part, meta):
        return {"kz_halves": len(kz_ids), "computed": 0, "reused": 1}
    emb = np.asarray(encode(_kz_texts(v5_path, kz_ids)), dtype=np.float32)
    write_part(part, list(kz_ids), ["kz"] * len(kz_ids), emb, meta)
    return {"kz_halves": len(kz_ids), "computed": 1, "reused": 0}


def encode_batches(v5_path: Path, encode, parts_dir: Path, *, batch_docs: int = BATCH_DOCS, identity: dict,
                   v5_sha: str, config: dict, limit: int | None = None) -> dict:
    """v5 батчами по batch_docs документов -> part_<i>.parquet (doc_id, unit, emb;"""
    parts_dir = Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    pf = pio.parquet_file(v5_path)
    stats = {"batches": 0, "computed": 0, "reused": 0, "docs": 0, "parallel_ru_units": 0, "seconds_computing": 0.0}
    for i, batch in enumerate(pf.iter_batches(batch_size=batch_docs, columns=list(READ_COLUMNS))):
        docs = batch.to_pandas()
        if limit is not None:
            docs = docs.iloc[:max(0, limit - stats["docs"])]
        if docs.empty:
            break
        ids = docs["doc_id"].astype(str).tolist()
        meta = {"run_identity": identity, "config": config, "v5_sha256": v5_sha, "doc_ids_sha256": rs._ids_sha(ids),
                "batch": i}
        part = parts_dir / f"part_{i:05d}.parquet"
        if part_is_reusable(part, meta):
            stats["reused"] += 1
            status = "готовая часть"
        else:
            t0 = time.time()
            texts, units = doc_units(docs)
            emb = np.asarray(encode(texts), dtype=np.float32)
            write_part(part, ids, units, emb, meta)
            stats["computed"] += 1
            stats["seconds_computing"] += time.time() - t0
            status = f"{time.time() - t0:.0f} с"
        stats["batches"] += 1
        stats["docs"] += len(ids)
        stats["parallel_ru_units"] += int((docs["language"] == "parallel").sum())
        logger.info("батч {}: {} док. ({}), всего {}", i, len(ids), status, stats["docs"])
    stats["seconds_computing"] = round(stats["seconds_computing"], 1)
    return stats


# 3. Сборка хранилища
def assemble(v5_path: Path, parts_dir: Path, out_path: Path, *, identity: dict, config: dict,
             require_clean: bool = True, kz_ids=(), machine: dict | None = None) -> dict:
    """Части -> out_path в порядке v5, затем kz-половины kz_ids, атомарно. Отказ: часть другой конфигурации,"""
    v5_sha = rs.file_sha256(v5_path)
    dim = config["dim"]
    tables, part_ids = [], []

    def checked(part: Path) -> pa.Table:
        t = pio.read_table(part)
        md = json.loads((t.schema.metadata or {}).get(METADATA_KEY, b"{}"))
        rec = md.get("run_identity") or {}
        if md.get("config") != config:
            raise rv.StaleArtifact(f"{part.name}: другая конфигурация кодирования — пересчитать (encode)")
        if md.get("v5_sha256") != v5_sha:
            raise rv.StaleArtifact(f"{part.name}: v5 изменился после кодирования — пересчитать (encode)")
        if require_clean and not rv.artifact_is_current(rec, identity):
            raise rv.StaleArtifact(f"{part.name}: записана другим коммитом или незакоммиченным кодом — пересчитать (encode)")
        if not require_clean and rec.get("git_commit") != identity.get("git_commit"):
            raise rv.StaleArtifact(f"{part.name}: записана другим коммитом — пересчитать (encode)")
        part_ids.append(rec)
        return t.replace_schema_metadata(None)

    for part in sorted(Path(parts_dir).glob("part_*.parquet")):
        tables.append(checked(part))
    kz_ids = list(kz_ids)
    kz_table = None
    if kz_ids:
        part = Path(parts_dir) / KZ_PART
        if not part.is_file():
            raise rv.StaleArtifact(f"{part.name}: нет части kz-половин — досчитать (encode)")
        kz_table = checked(part)
        if kz_table.column("doc_id").to_pylist() != kz_ids or set(kz_table.column("unit").to_pylist()) != {"kz"}:
            raise rv.StaleArtifact(f"{part.name}: другой список kz-половин — пересчитать (encode)")
    table = pa.concat_tables(tables) if tables else _table([], [], np.zeros((0, dim), np.float32), dim)
    ids = table.column("doc_id").to_pylist()
    dup = len(ids) - len(set(ids))
    if dup:
        raise ValueError(f"дубли doc_id в частях: {dup}")
    v5_ids = pio.read_table(v5_path, columns=["doc_id"]).column("doc_id").to_pylist()
    missing, extra = set(v5_ids) - set(ids), set(ids) - set(v5_ids)
    if missing or extra:
        raise ValueError(f"нет эмбеддингов для {len(missing)} документов v5, лишних {len(extra)} — досчитать (encode)")
    pos = pd.Index(ids).get_indexer(v5_ids)
    table = table.take(pa.array(pos, pa.int64()))
    if kz_table is not None:
        table = pa.concat_tables([table, kz_table])
    emb16 = emb_matrix(table.column("emb"), dim)
    clean = bool(identity.get("code_clean") is True and all(r.get("code_clean") is True for r in part_ids))
    meta = {"run_identity": identity, "config": config, "v5_sha256": v5_sha, "rows": table.num_rows,
            "v5_rows": len(v5_ids), "kz_halves": {"n": len(kz_ids), "doc_ids_sha256": rs._ids_sha(kz_ids)},
            "machine": machine, "emb_sha256": hashlib.sha256(np.ascontiguousarray(emb16).tobytes()).hexdigest(),
            "code_clean": clean, "smoke": not require_clean, "parts": len(tables)}
    table = table.replace_schema_metadata({METADATA_KEY: json.dumps(meta, ensure_ascii=False).encode("utf-8")})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        pio.write_table(table, tmp)
        back = pio.read_schema(tmp)
        expected = store_schema(dim)
        if (back.names != expected.names or any(back.field(f.name).type != f.type for f in expected)
                or pio.parquet_file(tmp).metadata.num_rows != meta["rows"]):
            raise ValueError("записанный файл не совпадает со схемой хранилища")
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"out": str(out_path), **{k: meta[k] for k in ("rows", "parts", "code_clean", "smoke", "emb_sha256",
                                                           "v5_sha256")}}


def load_store(path: Path, *, require_clean: bool = True, config: dict | None = None
               ) -> tuple[list[str], list[str], np.ndarray, dict]:
    """(doc_id, unit, эмбеддинги float16 [n, dim], метаданные). Хранилище смоука или"""
    t = pio.read_table(path)
    md = json.loads((t.schema.metadata or {}).get(METADATA_KEY, b"{}"))
    if require_clean and md.get("code_clean") is not True:
        raise rv.StaleArtifact(f"{Path(path).name}: хранилище смоука или незакоммиченного кода")
    if config is not None and md.get("config") != config:
        raise rv.StaleArtifact(f"{Path(path).name}: другая конфигурация кодирования")
    return (t.column("doc_id").to_pylist(), t.column("unit").to_pylist(),
            emb_matrix(t.column("emb"), md["config"]["dim"]), md)


# 4. Проверка / Тексеру
def reproduce_p(emb: np.ndarray, kw: pd.DataFrame, model: rs.ScoringModel, chunk: int = CHUNK_ROWS) -> np.ndarray:
    """p_on_topic v0 из эмбеддингов (одна строка на документ) и ключевых колонок v5:"""
    if model.kind != "m3" or model.head is None:
        raise ValueError(f"p воспроизводится только моделью M3 (голова на эмбеддингах), модель — {model.kind}")
    if model.variant != PARALLEL_HALF:
        raise ValueError(f"хранилище держит половину {PARALLEL_HALF}, вариант модели — {model.variant}")
    if len(emb) != len(kw):
        raise ValueError(f"эмбеддингов {len(emb)} ≠ строк {len(kw)}")
    # feature_frame требует text; ключевые колонки M3 его не читают.
    kw = kw[["n_keywords_self", "parent_keyword_pass"]].assign(text="")
    out = np.empty(len(emb), dtype=np.float64)
    for s in range(0, len(emb), chunk):
        X = rcv.m3_inputs(np.asarray(emb[s:s + chunk], dtype=np.float32), kw.iloc[s:s + chunk], model.kw)
        out[s:s + chunk] = rcv.platt_apply(model.raw(X), *model.platt)
    return out


def fresh_sample(lang: np.ndarray, n: int, n_parallel: int, seed: int) -> np.ndarray:
    """Позиции контрольной выборки: до n_parallel parallel и остальные, по возрастанию."""
    rng = np.random.default_rng(seed)
    par, other = np.flatnonzero(lang == "parallel"), np.flatnonzero(lang != "parallel")
    k = min(n_parallel, len(par), n)
    pick = list(rng.choice(par, k, replace=False)) if k else []
    m = min(n - k, len(other))
    pick += list(rng.choice(other, m, replace=False)) if m > 0 else []
    return np.sort(np.asarray(pick, dtype=np.int64))


def _stat(d: np.ndarray) -> dict:
    if not len(d):
        return {"n": 0, "max_abs_diff": None}
    return {"n": int(len(d)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
            "p99_abs_diff": float(np.quantile(d, 0.99))}


def verify(v5_path: Path, store_path: Path, scored_path: Path, model: rs.ScoringModel, *, encode=None,
           n_fresh: int = FRESH_N, n_parallel: int = FRESH_PARALLEL, seed: int = rcv.SEED,
           require_clean: bool = True, kz_ids=()) -> dict:
    """
    Проверки хранилища; encode - функция кодирования для контроля float32 (None -
    без него). require_clean=False - смоук: незакоммиченный код не провал, но
    """
    checks: list[dict] = []

    def add(name: str, ok, detail) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    ss = pio.read_schema(store_path)
    md = json.loads((ss.metadata or {}).get(METADATA_KEY, b"{}"))
    cfg = md.get("config") or {}
    dim = cfg.get("dim")
    expected = store_schema(dim) if isinstance(dim, int) else None
    add("schema", expected is not None and ss.names == expected.names
        and all(ss.field(f.name).type == f.type for f in expected), {n: str(ss.field(n).type) for n in ss.names})
    add("code_clean", md.get("code_clean") is True or not require_clean,
        {"code_clean": md.get("code_clean"), "smoke": md.get("smoke"), "commit": (md.get("run_identity") or {}).get("git_commit")})
    info = model.info
    want = {"repo": info.get("repo"), "revision": info.get("revision"), "prefix": info.get("prefix"),
            "long_variant": info.get("long_variant"), "parallel_half": model.variant, "encoder": info.get("encoder")}
    got = {k: cfg.get(k) for k in want}
    add("config_vs_model", got == want, {"store": got, "model": want})
    if expected is None:
        return {"checks": checks, "all_ok": False, "store_metadata": md}
    t = pio.read_table(store_path)
    v5 = pio.read_table(v5_path, columns=list(KW_COLUMNS)).to_pandas()
    ids, units = t.column("doc_id").to_pylist(), np.asarray(t.column("unit").to_pylist(), dtype=object)
    v5_ids = v5["doc_id"].astype(str).tolist()
    kz_ids = list(kz_ids)
    add("machine", isinstance(md.get("machine"), dict) and bool(md["machine"]), {"machine": md.get("machine")})
    add("rows", len(ids) == len(v5_ids) + len(kz_ids), {"store": len(ids), "v5": len(v5_ids), "kz_halves": len(kz_ids)})
    kz_got, kz_units = ids[len(v5_ids):], units[len(v5_ids):].tolist()
    add("kz_halves", kz_got == kz_ids and set(kz_units) <= {"kz"}, {"store": len(kz_got), "expected": len(kz_ids),
                                                                    "units": sorted(set(kz_units))})
    ids, units, all_emb_rows = ids[:len(v5_ids)], units[:len(v5_ids)], len(kz_got)
    add("doc_id_order", ids == v5_ids, {"duplicates": len(ids) - len(set(ids)), "missing": len(set(v5_ids) - set(ids)),
                                        "extra": len(set(ids) - set(v5_ids))})
    if ids != v5_ids:
        return {"checks": checks, "all_ok": False, "store_metadata": md}
    lang = v5["language"].to_numpy(dtype=object)
    want_unit = np.where(lang == "parallel", PARALLEL_HALF, "")
    add("unit", bool((units == want_unit).all()), {"wrong": int((units != want_unit).sum()),
                                                   "ru_units": int((units == PARALLEL_HALF).sum())})
    emb_all = emb_matrix(t.column("emb"), dim)
    emb, emb_kz = emb_all[:len(ids)], emb_all[len(ids):len(ids) + all_emb_rows]
    add("finite", bool(np.isfinite(emb_all).all()), {"nonfinite_rows": int((~np.isfinite(emb_all)).any(axis=1).sum())})
    norm_dev = np.abs(np.linalg.norm(emb_all.astype(np.float32), axis=1) - 1.0) if len(emb_all) else np.zeros(0)
    add("norms", bool((norm_dev <= NORM_TOL).all()), {"max_norm_deviation": float(norm_dev.max()) if len(emb_all) else None,
                                                     "tol": NORM_TOL})
    id_type = pio.read_schema(scored_path).field("doc_id").type
    sc = pio.read_table(scored_path, columns=["doc_id", "p_on_topic"],
                       filters=pc.field("doc_id").isin(pa.array(ids, id_type))).to_pandas()
    sc_p = sc.set_index("doc_id")["p_on_topic"].reindex(ids)
    add("scored_docs", not sc_p.isna().any(), {"missing_in_scored": int(sc_p.isna().sum())})
    p = reproduce_p(emb, v5, model)
    scored = sc_p.to_numpy(dtype=np.float64)
    ok_rows = ~np.isnan(scored)
    diff = np.abs(p - scored)[ok_rows]
    layer = v5["actor_type"].to_numpy(dtype=object)
    thr = np.float32(model.threshold_p)
    flips = int(((p[ok_rows].astype(np.float32) >= thr) != (scored[ok_rows].astype(np.float32) >= thr)).sum())
    add("p_on_topic_reproduced", len(diff) == 0 or float(diff.max()) <= P_TOL,
        {**_stat(diff), "tol": P_TOL, "threshold_p": float(model.threshold_p), "threshold_flips": flips,
         "by_layer": {lay: _stat(np.abs(p - scored)[ok_rows & (layer == lay)]) for lay in sorted(set(layer.tolist()))}})
    fresh = None
    if encode is not None and n_fresh > 0 and len(ids):
        idx = fresh_sample(lang, n_fresh, n_parallel, seed)
        pick = [ids[i] for i in idx]
        docs = pio.read_table(v5_path, columns=list(READ_COLUMNS),
                             filters=pc.field("doc_id").isin(pa.array(pick, pio.read_schema(v5_path).field("doc_id").type))
                             ).to_pandas().set_index("doc_id").reindex(pick).reset_index()
        texts, _ = doc_units(docs)
        f32 = np.asarray(encode(texts), dtype=np.float32)
        stored = emb[idx].astype(np.float32)
        bound = HALF_REL * np.abs(f32) + ABS_FLOOR
        add("fresh_vs_store", bool((np.abs(stored - f32) <= bound).all()),
            {"n": int(len(idx)), "parallel": int((lang[idx] == "parallel").sum()),
             "max_abs_diff": float(np.abs(stored - f32).max()), "violations": int((np.abs(stored - f32) > bound).sum())})
        pf = reproduce_p(f32, v5.iloc[idx], model)
        d = np.abs(pf - scored[idx])
        add("fresh_p_vs_scored", bool(np.nanmax(d) <= FRESH_P_TOL), {**_stat(d[~np.isnan(d)]), "tol": FRESH_P_TOL})
        fresh = {"positions_sha256": hashlib.sha256(np.asarray(idx).tobytes()).hexdigest(), "seed": seed}
    if encode is not None and kz_ids and len(emb_kz) == len(kz_ids):
        f32 = np.asarray(encode(_kz_texts(v5_path, kz_ids)), dtype=np.float32)
        stored = emb_kz.astype(np.float32)
        bound = HALF_REL * np.abs(f32) + ABS_FLOOR
        add("kz_fresh_vs_store", bool((np.abs(stored - f32) <= bound).all()),
            {"n": len(kz_ids), "max_abs_diff": float(np.abs(stored - f32).max()),
             "violations": int((np.abs(stored - f32) > bound).sum())})
    sanity = {"rows": len(ids), "by_layer": v5["actor_type"].value_counts().to_dict(),
              "by_language": v5["language"].value_counts().to_dict(),
              "null_n_keywords_self": int(v5["n_keywords_self"].isna().sum())}
    return {"checks": checks, "all_ok": all(c["ok"] for c in checks), "sanity": sanity, "fresh": fresh,
            "store_metadata": md}


# 5. Команды / Командалар
def _encoder():
    import relevance_encoders as renc
    import torch

    torch.set_num_threads(4)
    enc = renc.load_encoder(ENCODER)

    def encode(texts):
        return renc.encode_units(enc, enc.tokenizer, ENCODER, texts, LONG_VARIANT)[0]
    return enc, encode


def _loaded_code(smoke: bool) -> dict:
    """Загруженный код вне коммита: в смоуке записывается, в полном прогоне - отказ."""
    return rdg.new_loaded_code(None) if smoke else rdg.assert_no_new_loaded_code(None)


def encode_command(v5_path: Path, parts_dir: Path, batch_docs: int, limit: int | None, summary_path: Path,
                   smoke: bool) -> dict:
    import relevance_encoders as renc

    identity = rv.run_identity()
    if not identity["code_clean"] and not smoke:
        raise rv.StaleArtifact("код в scripts/ или tests/ не закоммичен — части полного прогона assemble не примет; "
                               "смоук — с --smoke")
    bad = rs.preflight_parallel(v5_path)
    if bad:
        raise ValueError(f"parallel-документы без одной из половин: {len(bad)}, напр. {bad[:5]}")
    v5_sha = rs.file_sha256(v5_path)
    config = store_config()
    t0 = time.time()
    enc, encode = _encoder()
    load_s = time.time() - t0
    if enc.get_embedding_dimension() != config["dim"]:
        raise ValueError(f"размерность энкодера {enc.get_embedding_dimension()} ≠ hidden_size {config['dim']}")
    loaded_code = _loaded_code(smoke)
    rows = pio.parquet_file(v5_path).metadata.num_rows
    with renc.MemorySampler(interval_s=1.0) as mem:
        t0 = time.time()
        stats = encode_batches(v5_path, encode, parts_dir, batch_docs=batch_docs, identity=identity, v5_sha=v5_sha,
                               config=config, limit=limit)
        stats["kz"] = encode_kz_halves(v5_path, encode, parts_dir, kz_ids=[] if limit is not None else labelled_kz_ids(),
                                       identity=identity, v5_sha=v5_sha, config=config)
        seconds = time.time() - t0
    per_doc = stats["seconds_computing"] / max(1, stats["docs"]) if stats["computed"] else None
    full_rows = pio.parquet_file(rv.V5_PATH).metadata.num_rows if rv.V5_PATH.is_file() else None
    summary = {"run_identity": identity, "smoke": smoke, "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
               "v5_path": str(v5_path), "input_rows": rows, "full_v5_rows": full_rows, "v5_sha256": v5_sha,
               "config": config, "parts_dir": str(parts_dir), "batch_docs": batch_docs, "limit": limit,
               "parallel_preflight_failures": 0, "stats": stats, "load_s": round(load_s, 1), "seconds": round(seconds, 1),
               "seconds_per_doc": per_doc,
               "projected_hours_full_v5": round(per_doc * full_rows / 3600, 2) if per_doc and full_rows else None,
               "memory": {"run_window": mem.as_dict(), "process_end": renc.process_memory_mb(),
                          "system_end": renc.system_memory_mb()},
               "loaded_code": loaded_code}
    rv.write_summary(summary, summary_path)
    return summary


def assemble_command(v5_path: Path, parts_dir: Path, out: Path, summary_path: Path, smoke: bool) -> dict:
    identity = rv.run_identity()
    loaded_code = _loaded_code(smoke)
    s = assemble(v5_path, parts_dir, out, identity=identity, config=store_config(), require_clean=not smoke,
                 kz_ids=labelled_kz_ids(), machine=store_machine())
    v5 = pio.read_table(v5_path, columns=["actor_type", "language"]).to_pandas()
    summary = {"run_identity": identity, **s, "sanity": {"rows_in_v5": len(v5), "rows_out": s["rows"],
                                                         "by_layer": v5["actor_type"].value_counts().to_dict(),
                                                         "by_language": v5["language"].value_counts().to_dict()},
               "size_mb": round(Path(out).stat().st_size / 2 ** 20, 1), "loaded_code": loaded_code}
    rv.write_summary(summary, summary_path)
    return summary


def verify_command(v5_path: Path, store: Path, scored: Path, model_dir: Path, n_fresh: int, summary_path: Path,
                   smoke: bool) -> dict:
    model = rs.load_model(model_dir, require_current=False)
    encode = _encoder()[1] if n_fresh > 0 else None
    s = verify(v5_path, store, scored, model, encode=encode, n_fresh=n_fresh, require_clean=not smoke,
               kz_ids=labelled_kz_ids())
    rv.write_summary({"run_identity": rv.run_identity(), "smoke": smoke, "store": str(store), "scored": str(scored),
                      "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), **s}, summary_path)
    return s


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Хранилище эмбеддингов v5 (e5-small, вариант b, parallel → ru)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--v5", type=Path, default=rv.V5_PATH)
    e.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    e.add_argument("--batch-docs", type=int, default=BATCH_DOCS)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--summary", type=Path, default=SUMMARY_DIR / "encode.json")
    e.add_argument("--smoke", action="store_true")
    a = sub.add_parser("assemble")
    a.add_argument("--v5", type=Path, default=rv.V5_PATH)
    a.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    a.add_argument("--out", type=Path, default=STORE_PATH)
    a.add_argument("--summary", type=Path, default=SUMMARY_DIR / "assemble.json")
    a.add_argument("--smoke", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--v5", type=Path, default=rv.V5_PATH)
    v.add_argument("--store", type=Path, default=STORE_PATH)
    v.add_argument("--scored", type=Path, default=V0_SCORED_PATH)
    v.add_argument("--model-dir", type=Path, default=V0_MODEL_DIR)
    v.add_argument("--n-fresh", type=int, default=FRESH_N)
    v.add_argument("--summary", type=Path, default=SUMMARY_DIR / "verify.json")
    v.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    if args.cmd == "encode":
        s = encode_command(args.v5, args.parts_dir, args.batch_docs, args.limit, args.summary, args.smoke)
        logger.info("Кодирование: {}; сводка {}", s["stats"], args.summary)
        sd.verified("e5 encode", [] if s["stats"]["docs"] == s["input_rows"] or args.limit is not None
                    else [f"документов {s['stats']['docs']}, в v5 {s['input_rows']}"])
    elif args.cmd == "assemble":
        s = assemble_command(args.v5, args.parts_dir, args.out, args.summary, args.smoke)
        logger.info("Хранилище: {} строк → {} ({} МБ)", s["rows"], s["out"], s["size_mb"])
        sd.verified("e5 assemble", [] if pio.read_metadata(s["out"]).num_rows == s["rows"]
                    else [f"строк в файле ≠ {s['rows']}"])
    elif args.cmd == "verify":
        s = verify_command(args.v5, args.store, args.scored, args.model_dir, args.n_fresh, args.summary, args.smoke)
        for c in s["checks"]:
            (logger.info if c["ok"] else logger.error)("{} {}: {}", "OK  " if c["ok"] else "FAIL", c["name"], c["detail"])
        logger.info("Проверка: {}; сводка {}", "все проверки пройдены" if s["all_ok"] else "ЕСТЬ ПРОВАЛЫ", args.summary)
        if s["all_ok"]:
            sd.verified("e5 verify", [])
        return 0 if s["all_ok"] else 1
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
