# -*- coding: utf-8 -*-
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import r3_pairs as r3  # noqa: E402
import run_1_2 as r12  # noqa: E402
import run_r_block as rb  # noqa: E402

AGREE = ns.ROOT / "data" / "annotation" / "agreement_v13" / "agreement_v13_doc_ids.txt"
AGREE_SHA = "ee13fce3f1d56202c41455749abda15d883365b0501f402ebc92378895051d1a"
EXPECT = {"total": 80289, "government": 10472, "blogger": 25658, "mass": 44159}
OUT_DIR = rb.OUTS / "topics" / "input"


def groups(texts: list[str]) -> tuple[np.ndarray, int]:
    import build_wave2_sample as bws
    import coordination_flag as cf
    sets = [bws.shingle_set(t) for t in texts]
    has = np.array([len(a) > 0 for a in sets])
    idx = np.flatnonzero(has)
    sig = cf.signatures([set(sets[i]) for i in idx])
    pairs = [(idx[i], idx[j]) for i, j in cf.candidate_pairs(sig)
             if bws._jaccard_at_least(len(sets[idx[i]] & sets[idx[j]]), len(sets[idx[i]] | sets[idx[j]]), bws.NEAR_DUP_JACCARD)]
    return cf.components(len(texts), pairs), len(pairs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    out_dir = a.out or OUT_DIR
    if a.limit and not a.out:
        raise SystemExit("--limit needs --out (smoke output never goes under explore_outputs/topics)")
    out = out_dir / "topic_input.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (r3.STORE, r3.STORE_SHA), (AGREE, AGREE_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    import embed_store as es
    t0 = time.time()
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "actor_type", "language", "local_day", "p_on_topic", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    on = v5[v5["p_on_topic"] >= rb.THR].sort_values("doc_id", kind="stable").reset_index(drop=True)
    counts = {"total": int(len(on)), **{k: int(v) for k, v in on["actor_type"].value_counts().items()}}
    if {k: counts.get(k) for k in EXPECT} != EXPECT:
        raise SystemExit(f"on-topic counts ≠ spec: {counts}")
    if a.limit:                                                  # smoke: seeded sample across layers
        on = on.sample(n=a.limit, random_state=20261127).sort_values("doc_id", kind="stable").reset_index(drop=True)
    agree = set(AGREE.read_text(encoding="utf-8").split())
    comp, n_pairs = groups(on["text"].tolist())
    on["group"] = comp
    on["agreement"] = on["doc_id"].isin(agree)
    elig = on[~on["agreement"]]
    rep = elig.groupby("group")["doc_id"].min()
    on["is_fit"] = on["doc_id"].isin(set(rep))
    texts, halves = es.doc_units(on[["doc_id", "language", "text"]])
    store = r3.store_rows(on["doc_id"].tolist())
    if store.index.duplicated().any() or len(store) != len(on):
        raise SystemExit(f"store rows: {len(store)} for {len(on)} documents")
    E = np.stack(store.reindex(on["doc_id"]).to_numpy()).astype(np.float32)
    tbl = pd.DataFrame({"doc_id": on["doc_id"], "layer": on["actor_type"], "source": on["source"], "language": on["language"],
                        "local_day": on["local_day"], "p_on_topic": on["p_on_topic"], "group": on["group"],
                        "agreement": on["agreement"], "is_fit": on["is_fit"], "unit": halves, "text_unit": texts})
    import pyarrow as pa
    table = pa.Table.from_pandas(tbl, preserve_index=False).append_column(
        "emb", pa.FixedSizeListArray.from_arrays(pa.array(E.reshape(-1), pa.float32()), E.shape[1]))
    out_dir.mkdir(parents=True, exist_ok=True)
    rb.pio.write_table(table, out)
    g = on.groupby("group").size()
    summary = {"label": "R2 topic input (stage A); on-topic v5, near-duplicate groups by the D4 route, fit set",
               "run": r12.identity(), "smoke_limit": a.limit,
               "inputs_sha256": {"v5_scored_v1": rb.V5_SHA, "store": r3.STORE_SHA, "agreement_doc_ids": AGREE_SHA},
               "on_topic_counts_full": counts, "rows": int(len(on)), "near_dup_pairs": n_pairs,
               "groups": int(g.size), "groups_with_2plus": int((g >= 2).sum()), "largest_group": int(g.max()),
               "agreement_docs_in_on_topic": int(on["agreement"].sum()),
               "groups_only_agreement_docs": int(on.groupby("group")["agreement"].all().sum()),
               "fit_n": int(on["is_fit"].sum()), "assigned_n": int(len(on)),
               "fit_by_layer": on[on["is_fit"]]["actor_type"].value_counts().to_dict(),
               "fit_by_language": on[on["is_fit"]]["language"].value_counts().to_dict(),
               "all_by_layer_language": {f"{x}|{y}": int(v) for (x, y), v in on.groupby(["actor_type", "language"]).size().items()},
               "units": pd.Series(halves).value_counts().to_dict(), "emb_dim": int(E.shape[1]),
               "nulls": tbl.drop(columns=["text_unit"]).isna().sum().to_dict(),
               "seconds": round(time.time() - t0, 1)}
    summary["output_sha256"] = ns.sha256(out)
    f = out_dir / "topic_input_summary.json"
    f.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, ensure_ascii=False, default=str))
    print(out, summary["output_sha256"], f, hashlib.sha256(f.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
