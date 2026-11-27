# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import parquet_io as pio  # noqa: E402

OUTS = Path.home() / "Projects" / "diss" / "explore_outputs" / "topics"
WINDOW = ("2025-12-01", "2026-08-31")
LANGUAGE = "multilingual"   # D19: the default "english" makes c-TF-IDF drop every non-Latin character (term lists only)
PACKAGES = ("bertopic", "umap-learn", "hdbscan", "numba", "scikit-learn", "numpy", "pandas", "pyarrow", "scipy")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def identity() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    br = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"branch": br, "commit": head, "clean_tree": not st, "status": st.splitlines()}


def vocabulary(fit_texts: list[str], *, per_document: bool = True) -> list[str] | None:
    """
    D17: the spec's «min_df 5» as a document-frequency filter: word unigrams (CountVectorizer defaults, no stop-word
    list) kept if they occur in >= 5 fit documents. per_document=False returns None, i.e. min_df applied by BERTopic to
    """
    from sklearn.feature_extraction.text import CountVectorizer
    if not per_document:
        return None
    return sorted(CountVectorizer(ngram_range=(1, 1), min_df=5).fit(fit_texts).vocabulary_)


def build(vocab: list[str] | None = None, seed_umap: int = 42):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed_umap)
    hdb = HDBSCAN(min_cluster_size=50, metric="euclidean", cluster_selection_method="eom", prediction_data=True)
    vec = (CountVectorizer(ngram_range=(1, 1), min_df=5) if vocab is None
           else CountVectorizer(ngram_range=(1, 1), vocabulary=vocab, min_df=1))      # D17
    model = BERTopic(umap_model=umap_model, hdbscan_model=hdb, vectorizer_model=vec, top_n_words=10, min_topic_size=50,
                     nr_topics=None, calculate_probabilities=False, low_memory=False, embedding_model=None,
                     language=LANGUAGE)                                                # D19
    kept = model._preprocess_text(np.array(["курс тенге 2026 Kaspi"]))[0]
    if kept != "курс тенге 2026 Kaspi":
        raise SystemExit(f"c-TF-IDF preprocessing drops Cyrillic: {kept!r} (D19)")
    return model, umap_model, hdb, vec


def dump(obj) -> dict:
    return {k: repr(v) for k, v in obj.get_params().items()} if hasattr(obj, "get_params") else {k: repr(v) for k, v in vars(obj).items() if not k.startswith("_")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="posts_only → ~/Projects/diss/explore_outputs/topics_posts_only/ (D18)")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    base = OUTS.parent / f"topics_{a.name}" if a.name else OUTS
    a.input = a.input or base / "input"
    smoke = a.out is not None
    out = a.out or base
    ident = identity()
    if not smoke and (ident["branch"] != "explore/2026-11" or not ident["clean_tree"]):
        raise SystemExit(f"full run needs a clean explore/2026-11 tree: {ident}")
    targets = [out / "doc_topics.parquet", out / "topic_list.json", out / "model"]
    if any(t.exists() for t in targets):
        raise SystemExit(f"{out} already holds outputs; never overwritten")
    inp = a.input / "topic_input.parquet"
    summ = json.loads((a.input / "topic_input_summary.json").read_text(encoding="utf-8"))
    if sha(inp) != summ["output_sha256"]:
        raise SystemExit("topic_input.parquet: SHA-256 ≠ its summary")
    t0 = time.time()
    tbl = pio.read_table(inp)
    d = tbl.drop(["emb"]).to_pandas()
    E = np.asarray(tbl.column("emb").combine_chunks().flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(len(d), -1)
    assert d["local_day"].min() >= WINDOW[0] and d["local_day"].max() <= WINDOW[1]
    assert not d.loc[d["is_fit"], "agreement"].any()
    fit = d["is_fit"].to_numpy()
    vocab = vocabulary(d.loc[fit, "text_unit"].tolist())
    model, umap_model, hdb, vec = build(vocab)
    t1 = time.time()
    fit_topics, _ = model.fit_transform(d.loc[fit, "text_unit"].tolist(), embeddings=E[fit])
    t_fit = time.time() - t1
    t2 = time.time()
    all_topics, _ = model.transform(d["text_unit"].tolist(), embeddings=E)
    t_assign = time.time() - t2
    d["topic"] = np.asarray(all_topics, dtype=int)
    d["fit_topic"] = pd.array([None] * len(d), dtype="Int64")
    d.loc[fit, "fit_topic"] = np.asarray(fit_topics, dtype=int)
    info = model.get_topic_info()
    topics = {}
    for t in sorted(d["topic"].unique()):
        sub = d[d["topic"] == t]
        terms = model.get_topic(int(t)) or []
        topics[int(t)] = {"size_assigned": int(len(sub)), "size_fit": int((d["fit_topic"] == t).sum()),
                          "top_terms": [[w, float(s)] for w, s in terms],
                          "by_layer": sub["layer"].value_counts().to_dict(),
                          "by_language": sub["language"].value_counts().to_dict(),
                          "by_layer_language": {f"{x}|{y}": int(v) for (x, y), v in sub.groupby(["layer", "language"]).size().items()},
                          "days_with_documents_by_layer": sub.groupby("layer")["local_day"].nunique().to_dict()}
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "model"), serialization="pickle", save_ctfidf=True)
    doc = d[["doc_id", "layer", "source", "language", "local_day", "group", "agreement", "is_fit", "fit_topic", "topic"]]
    pio.to_parquet(doc, out / "doc_topics.parquet", index=False)
    daily = d.groupby(["topic", "layer", "local_day"]).size().rename("documents").reset_index()
    pio.to_parquet(daily, out / "daily_counts.parquet", index=False)
    params = {"umap": dump(umap_model), "hdbscan": dump(hdb), "vectorizer": dump(vec),
              "bertopic": {k: repr(v) for k, v in model.__dict__.items() if not k.startswith("_") and
                           k in ("top_n_words", "min_topic_size", "nr_topics", "calculate_probabilities", "low_memory",
                                 "language", "n_gram_range", "zeroshot_topic_list", "seed_topic_list")},
              "packages": versions, "python": sys.version}
    (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    res = {"label": "R2 frozen topic model (main spec §3.1); descriptive", "run": ident, "smoke": smoke,
           "input_sha256": summ["output_sha256"], "fit_n": int(fit.sum()), "assigned_n": int(len(d)),
           "vocabulary_size_D17": len(vocab), "vocabulary_rule": "word unigrams in ≥ 5 fit documents (D17)",
           "topics_excluding_outlier": int((info["Topic"] != -1).sum()),
           "outlier_share_fit": float(np.mean(np.asarray(fit_topics) == -1)),
           "outlier_share_assigned": float(np.mean(d["topic"] == -1)),
           "fit_vs_assigned_agreement_on_fit_rows": float(np.mean(d.loc[fit, "fit_topic"].astype(int).to_numpy() == d.loc[fit, "topic"].to_numpy())),
           "assigned_by_layer": d["layer"].value_counts().to_dict(), "assigned_by_language": d["language"].value_counts().to_dict(),
           "fit_by_layer": d.loc[fit, "layer"].value_counts().to_dict(), "fit_by_language": d.loc[fit, "language"].value_counts().to_dict(),
           "packages": versions, "seconds_fit": round(t_fit, 1), "seconds_assign": round(t_assign, 1),
           "seconds_total": round(time.time() - t0, 1), "topics": topics}
    (out / "topic_list.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file() and "input" not in p.relative_to(out).parts)
    print(json.dumps({k: v for k, v in res.items() if k not in ("topics", "run")}, ensure_ascii=False, default=str))
    for p in files:
        print(p.relative_to(out), sha(p))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
