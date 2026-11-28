# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOPICS = ("currency", "inflation", "tariffs", "fuel", "policy_rate", "taxes", "wages", "pensions")
LAYERS = ("government", "blogger", "mass")


def topics_of(v) -> list:
    if isinstance(v, (list, tuple)):
        return list(v)
    if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
        return []
    try:
        x = json.loads(v)
        return x if isinstance(x, list) else [x]
    except (TypeError, ValueError):
        return [v]


def neg_share(sent, w=None, *, weighted: bool = True) -> float | None:
    s = np.asarray(sent, dtype=float)
    if not len(s):
        return None
    if w is None or not weighted:
        return float(np.mean(s == -1))
    w = np.asarray(w, dtype=float)
    return float(np.sum(w * (s == -1)) / np.sum(w))


def table(e: pd.DataFrame, weighted: bool) -> dict:
    out = {}
    for t in TOPICS:
        d = e[e["topic"] == t]
        row = {"n": int(len(d)), "interpreted": t not in ("fuel", "policy_rate")}
        for ly in LAYERS:
            x = d[d["layer"] == ly]["label_sentiment"].astype(int)
            row[ly] = {str(k): int((x == k).sum()) for k in (-1, 0, 1)}
        m, gb = d[d["layer"] == "mass"], d[d["layer"].isin(["government", "blogger"])]
        row["neg_share_mass"] = neg_share(m["label_sentiment"])
        row["neg_share_gov_blog"] = neg_share(gb["label_sentiment"])
        row["n_mass"], row["n_gov_blog"] = int(len(m)), int(len(gb))
        if weighted:
            row["neg_share_mass_weighted"] = neg_share(m["label_sentiment"], m["w"])
            row["neg_share_gov_blog_weighted"] = neg_share(gb["label_sentiment"], gb["w"])
        out[t] = row
    return out


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import parquet_io as pio
    import relevance_v0 as rv
    import training_labels as TL
    out = Path.home() / "Projects" / "diss" / "explore_outputs" / "human_topics" / "human_topic_table.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    lab = TL.load_training_labels()
    lab = lab[lab["label_source"].isin(["gold", "wave2"])].copy()
    v5 = pio.read_parquet(rv.V5_PATH, columns=["doc_id", "actor_type"]).set_index("doc_id")["actor_type"]
    lab["layer"] = lab["doc_id_v3"].map(v5)
    if lab["layer"].isna().any():
        raise SystemExit("labelled documents without a v5 layer")
    lab["w"] = lab["design_weight"]
    e = lab.assign(topic=lab["label_topic"].map(topics_of)).explode("topic")
    e = e[e["topic"].isin(TOPICS)]
    res = {"label": "human §4 topic labels × layer × sentiment; descriptive, post hoc; no tests, nothing fitted",
           "documents": lab["label_source"].value_counts().to_dict(),
           "note_gold": "gold set unweighted: labelled with the channel visible; its frame-G weights (1/π) reach 165",
           "gold": table(e[e["label_source"] == "gold"], False),
           "wave2": table(e[e["label_source"] == "wave2"], True),
           "pooled_unweighted": table(e, False)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
