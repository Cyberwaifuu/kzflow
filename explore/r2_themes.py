# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parquet_io as pio  # noqa: E402

OUTS = Path.home() / "Projects" / "diss" / "explore_outputs"
WINDOW = ("2025-12-01", "2026-08-31")
N_DAYS = 274
MIN_SHARE = 0.30
NAMED = ("exchange rate", "oil and fuel", "tariffs and utilities", "inflation and prices", "base rate", "taxes",
         "wages and pensions")
TRIGGER = 4
LAYERS_RECORD = ("government", "blogger", "mass")
# Record-fit mapping (2026-11-27, by the mapping rules); every other topic, and -1, is «other»
RECORD_MAPPING = {"exchange rate": [10, 37, 61], "oil and fuel": [6, 14, 19], "tariffs and utilities": [75],
                  "inflation and prices": [78, 29, 60], "base rate": [], "taxes": [17], "wages and pensions": [18]}
# Posts-only mapping (2026-11-27): 4 in exchange rate as record topic 10; 29 (gas) and 22 (vacancies) to «other»
POSTS_ONLY_MAPPING = {"exchange rate": [4, 37], "oil and fuel": [5, 11], "tariffs and utilities": [54],
                      "inflation and prices": [21], "base rate": [], "taxes": [9], "wages and pensions": [10]}
SECONDARY_RECORD = {"exchange rate": [10, 37, 61, 33, 63]}           # rule c: exchange-trading digests back in
RECORD_DOC_TOPICS = OUTS / "topics" / "doc_topics.parquet"
RECORD_DOC_TOPICS_SHA = "dc75c593f2c18a5cc9719bad1ab529c580cc1d8dca3825f65f322a6b6ff505ef"


def theme_of(topics: pd.Series, mapping: dict) -> pd.Series:
    inv = {t: th for th, ts in mapping.items() for t in ts}
    return topics.map(inv).fillna("other")


def panel_check(d: pd.DataFrame, layers=LAYERS_RECORD, *, by_days: bool = True) -> dict:
    """d: one row per document with theme, layer, local_day. Per named theme x layer: days with documents, share of"""
    out = {"themes": {}, "min_share": MIN_SHARE, "days": N_DAYS}
    fails = []
    for th in NAMED:
        row = {}
        for ly in layers:
            s = d[(d["theme"] == th) & (d["layer"] == ly)]
            if by_days:
                share = s["local_day"].nunique() / N_DAYS
            else:
                share = len(s) / max(1, int((d["layer"] == ly).sum()))
            row[ly] = {"documents": int(len(s)), "days": int(s["local_day"].nunique()), "share": float(share),
                       "pass": bool(share >= MIN_SHARE)}
        row["fails_in"] = [ly for ly in layers if not row[ly]["pass"]]
        if row["fails_in"]:
            fails.append(th)
        out["themes"][th] = row
    out["themes_failing_in_any_layer"] = fails
    out["n_failing"] = len(fails)
    out["triggers"] = len(fails) >= TRIGGER
    return out


def size_table(d: pd.DataFrame, layers) -> dict:
    out = {}
    for th in (*NAMED, "other"):
        row = {}
        for ly in layers:
            s = d[(d["theme"] == th) & (d["layer"] == ly)]
            row[ly] = {"documents": int(len(s)), "kz_share": float((s["language"] == "kz").mean()) if len(s) else None,
                       "parallel_share": float((s["language"] == "parallel").mean()) if len(s) else None}
        out[th] = row
    return out


def kazakh_placement(d: pd.DataFrame, topic_col: str = "topic") -> dict:
    """Where Kazakh and Russian posts (government + blogger) fall: named themes, other topics, outliers."""
    p = d[d["layer"].isin(["government", "blogger"])]
    out = {}
    for lg in ("kz", "ru", "parallel"):
        s = p[p["language"] == lg]
        if not len(s):
            continue
        out[lg] = {"posts": int(len(s)), "named_theme": float(s["theme"].isin(NAMED).mean()),
                   "other_topic": float(((s["theme"] == "other") & (s[topic_col] != -1)).mean()),
                   "outlier": float((s[topic_col] == -1).mean())}
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=("record", "posts_only"), required=True)
    ap.add_argument("--mapping", type=Path)
    ap.add_argument("--smoke-base", type=Path, help="smoke: posts-only fit dir (doc_topics) with input/ inside; prints only")
    a = ap.parse_args(argv)
    out = OUTS / "topics_checks" / f"{a.version}_coverage.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if a.version == "record":
        if sha(RECORD_DOC_TOPICS) != RECORD_DOC_TOPICS_SHA:
            raise SystemExit("doc_topics.parquet: SHA-256 ≠ record")
        d = pio.read_parquet(RECORD_DOC_TOPICS)
        mapping, layers, inputs = RECORD_MAPPING, LAYERS_RECORD, {"doc_topics": RECORD_DOC_TOPICS_SHA}
    else:
        import r2_posts_input as rp
        d = (rp.coverage_frame(a.smoke_base / "fit", a.smoke_base, smoke_ok=True) if a.smoke_base
             else rp.coverage_frame())
        if a.mapping:
            mapping = json.loads(a.mapping.read_text(encoding="utf-8"))
            mapping = {k: [int(t) for t in v] for k, v in mapping.items() if k in NAMED}
        else:
            mapping = POSTS_ONLY_MAPPING
        layers = LAYERS_RECORD
        mp = {"mapping": sha(a.mapping)} if a.mapping else {"mapping": "POSTS_ONLY_MAPPING (r2_themes.py)"}
        inputs = mp if a.smoke_base else {**mp, **rp.coverage_inputs()}
    assert d["local_day"].min() >= WINDOW[0] and d["local_day"].max() <= WINDOW[1]
    d["theme"] = theme_of(d["topic"], mapping)
    res = {"label": f"R2 theme coverage, {a.version} version; coverage only, no series", "inputs_sha256": inputs,
           "mapping": mapping, "panel_check": panel_check(d, layers), "size_table": size_table(d, (*layers, "news")),
           "kazakh_placement": kazakh_placement(d),
           "comments_dropped_parent_without_document": d.attrs.get("comments_dropped_parent_without_document")}
    if a.smoke_base:
        print(json.dumps({"smoke": "ok", "rows": len(d), "by_layer": d["layer"].value_counts().to_dict(),
                          "panel_keys": list(res["panel_check"]["themes"]), "triggers_type": type(res["panel_check"]["triggers"]).__name__}))
        return 0
    if a.version == "record":
        d2 = d.assign(theme=theme_of(d["topic"], {**RECORD_MAPPING, **SECONDARY_RECORD}))
        res["secondary_exchange_digests_in"] = {"exchange rate": panel_check(d2, layers)["themes"]["exchange rate"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, sha(out))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
