# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import config as cfg  # noqa: E402
import filter_and_annotate as fa  # noqa: E402
import parquet_io as pio  # noqa: E402

RAW = ROOT / "data" / "raw" / "telegram"
OUT_DIR = Path.home() / "Projects" / "diss" / "explore_outputs" / "news_scores"
REPORT = ROOT / "data" / "filtered" / "all_documents_v5_report.json"
REL_DIR = ROOT / "models" / "relevance_v1" / "final"
REL_MODEL_SHA = "2415477ba0a94dde4f024631f0918a4db1736dc1643b298f29ac2315c881b668"
REL_STATE_SHA = "d8216a112efc9fc83e29f39375e8ea3ae48489ce7d1d3ff78f10ee11cfbda46f"
XLMR_DIR = Path.home() / "Projects" / "diss" / "cv_pinned" / "models" / "sentiment_v1" / "final" / "xlmr_ft"
XLMR_FINAL_SHA = "e435a17e32855a37829e754377885118eeb06f6b358889dc6c3c7da3c2b7c2c4"
WINDOW = ("2025-12-01", "2026-08-31")
BRANCH = "explore/2026-11"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def in_window(day: str) -> bool:
    return WINDOW[0] <= day <= WINDOW[1]


def news_files() -> list[Path]:
    files = sorted(RAW.glob("*_news_posts.parquet"))
    rows = {f["file"]: f["rows"] for f in json.loads(REPORT.read_text(encoding="utf-8"))["run_identity"]["input_files"]
            if f.get("kind") == "news_posts"}
    if sorted(p.name for p in files) != sorted(rows):
        raise SystemExit("news_posts files ≠ the v5 report's input inventory")
    for p in files:
        n = pio.parquet_file(p).metadata.num_rows
        if n != rows[p.name]:
            raise SystemExit(f"{p.name}: {n} rows ≠ {rows[p.name]} in the v5 report")
    return files


def in_window_ids(path: Path) -> tuple[list[int], dict]:
    """ids of in-window posts from the id and date columns only; counts before / in / after the window."""
    t = pio.read_table(path, columns=["id", "date"]).to_pandas()
    ts = pd.to_datetime(t["date"], utc=True, errors="coerce")
    day = [None if pd.isna(x) else cfg.local_day(x.to_pydatetime()) for x in ts]
    keep = [d is not None and in_window(d) for d in day]
    after = sum(d is not None and d > WINDOW[1] for d in day)
    before = sum(d is not None and d < WINDOW[0] for d in day)
    return t.loc[keep, "id"].astype(int).tolist(), {"rows": len(t), "in_window": sum(keep), "after": after,
                                                     "before": before, "bad_date": sum(d is None for d in day)}


def read_in_window(path: Path, ids: list[int]) -> pd.DataFrame:
    """Rows of the in-window ids only (row filter); every returned row is re-checked against the window."""
    id_type = pio.read_schema(path).field("id").type
    tbl = pio.read_table(path, columns=["channel", "id", "date", "actor_type", "text", "views", "forwards",
                                                      "replies_count"],
                        filters=pc.field("id").isin(pa.array(ids, type=id_type)))
    df = tbl.to_pandas()
    days = [cfg.local_day(x.to_pydatetime()) for x in pd.to_datetime(df["date"], utc=True)]
    if not all(in_window(d) for d in days):
        raise SystemExit(f"{path.name}: a row outside the window came through the filter")
    return df.assign(local_day=days)


def _count(x):
    """Stored counter as int; a missing counter stays missing (the v5 build's int(x or 0) fails on NaN)."""
    return None if x is None or pd.isna(x) else int(x)


def build_docs(df: pd.DataFrame, rx_ru, rx_kz) -> tuple[pd.DataFrame, int]:
    """v5 build steps for posts: minimum length, truncation, keywords, language, word count, doc_id."""
    rows, short = [], 0
    for r in df.itertuples(index=False):
        if fa._is_missing(r.text) or len(str(r.text).strip()) < fa.MIN_CHARS:
            short += 1
            continue
        raw = str(r.text)
        text = raw[:fa.MAX_CHARS]
        ru, kz = fa.matched_keywords(text, rx_ru), fa.matched_keywords(text, rx_kz)
        lang, cs = fa.detect_language(text, comment=False)
        source_id = f"{r.channel}:{r.id}"
        rows.append({"doc_id": fa.make_doc_id("telegram_post", source_id), "source": "telegram_post",
                     "source_id": source_id, "channel_or_portal": str(r.channel), "actor_type": str(r.actor_type),
                     "date": str(r.date), "local_day": r.local_day, "text": text, "language": lang,
                     "is_codeswitched": cs, "n_keywords_self": len(set(ru) | set(kz)), "parent_keyword_pass": None,
                     "keyword_pass": bool(ru or kz), "word_count": len(text.split()), "build_run_id": "explore_news",
                     "char_length_original": len(raw), "views": _count(r.views), "forwards": _count(r.forwards),
                     "replies_count": _count(r.replies_count)})
    return pd.DataFrame(rows), short


def score_relevance(docs: pd.DataFrame) -> np.ndarray:
    import relevance_bilstm as rb
    import relevance_score as rs
    if sha256(REL_DIR / "model.json") != REL_MODEL_SHA or sha256(REL_DIR / "state.npz") != REL_STATE_SHA:
        raise SystemExit("relevance v1 model files ≠ record (map rows 216, 217)")
    model = rs.load_model(REL_DIR, require_current=False)
    encode = rs.m2_unit_scorer(rs.m2_network(model, rb.load_full_embeddings()), rb.load_tokenizer(), model.kw)
    cols = ["doc_id", "actor_type", "source", "language", "text", "word_count", "n_keywords_self",
            "parent_keyword_pass", "keyword_pass", "build_run_id"]
    _, p = rs.score_docs(docs[cols], model, encode)
    return p


def score_xlmr(docs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    import sentiment_final as sfin
    import sentiment_run as sr
    if sha256(XLMR_DIR / "final.json") != XLMR_FINAL_SHA:
        raise SystemExit("xlmr_ft final.json ≠ record (map row 226)")
    head = json.loads((XLMR_DIR / "final.json").read_text(encoding="utf-8"))
    env = sr.environment(head["device"], None)
    machine_ok = sr.machine_of(env) == head["machine"] and env["device"] == head["device"]
    if not machine_ok:
        raise SystemExit(f"machine/device {sr.machine_of(env)}/{env['device']} ≠ final model {head['machine']}/{head['device']}")
    builder = sfin.default_builder("xlmr_ft", head["settings"], env["device"], sr.E5_STORE, sr.machine_of(env))
    _, fitted = sfin.load_final(XLMR_DIR, builder)
    units = sfin.v5_units(docs[["doc_id", "text", "language", "actor_type"]])
    p, q = sfin.score_units(builder, fitted, units, docs["doc_id"].tolist())
    return p, q, {"device": env["device"], "machine": sr.machine_of(env)}


def branch() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "branch", "--show-current"], capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if branch() != BRANCH:
        raise SystemExit(f"branch is not {BRANCH}")
    tag = f"_smoke{a.limit}" if a.limit else ""
    out_pq, out_js = OUT_DIR / f"news_scores{tag}.parquet", OUT_DIR / f"news_scores{tag}.json"
    if out_pq.exists() or out_js.exists():
        raise SystemExit("output exists; outputs are never overwritten")
    t0 = time.time()
    rx_ru, rx_kz = (fa.build_matcher(k) for k in fa.load_keywords())
    frames, counts, file_sha = [], {}, {}
    for path in news_files():
        ids, c = in_window_ids(path)
        file_sha[path.name] = sha256(path)
        df = read_in_window(path, ids)
        docs, short = build_docs(df, rx_ru, rx_kz)
        counts[path.name] = {**c, "too_short": short, "docs": len(docs)}
        frames.append(docs)
        if a.limit and sum(len(f) for f in frames) >= a.limit:
            break
    docs = pd.concat(frames, ignore_index=True)
    if a.limit:
        docs = docs.iloc[:a.limit].copy()
    t_build = time.time() - t0
    t1 = time.time()
    docs["p_on_topic"] = score_relevance(docs).astype(np.float32)
    t_rel = time.time() - t1
    t2 = time.time()
    p, q, dev = score_xlmr(docs)
    docs["S"] = (p[:, 2] - p[:, 0]).astype(np.float32)
    for i, c in enumerate(("m1", "0", "p1")):
        docs[f"p_{c}"], docs[f"q_{c}"] = p[:, i].astype(np.float32), q[:, i].astype(np.float32)
    t_x = time.time() - t2
    assert all(in_window(d) for d in docs["local_day"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pio.to_parquet(docs.drop(columns=["text"]), out_pq, index=False)
    summary = {"label": "post hoc; inference only; item 1.2 news-post scores", "branch": BRANCH,
               "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               "window": WINDOW, "limit": a.limit, "inputs": {"news_posts_sha256": file_sha, "relevance_model_json": REL_MODEL_SHA,
                                                              "relevance_state": REL_STATE_SHA, "xlmr_final_json": XLMR_FINAL_SHA},
               "per_file": counts, "rows_out": len(docs), "nulls": {k: int(v) for k, v in docs.isna().sum().items() if v},
               "by_language": docs["language"].value_counts().to_dict(),
               "above_threshold": int((docs["p_on_topic"] >= 0.1861023650264916).sum()), "device": dev,
               "seconds": {"build": round(t_build, 1), "relevance": round(t_rel, 1), "xlmr_ft": round(t_x, 1)},
               "output_sha256": sha256(out_pq)}
    out_js.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows_out", "by_language", "above_threshold", "seconds", "output_sha256")},
                     ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
