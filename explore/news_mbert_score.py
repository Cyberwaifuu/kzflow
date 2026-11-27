# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_e5_score as ne  # noqa: E402
import news_score as ns  # noqa: E402
import run_1_2 as r12  # noqa: E402
import run_r_block as rb  # noqa: E402

MODEL = "mbert_ft"
FINAL_ROOT = ns.ROOT / "models" / "sentiment_v1" / "robustness"
REC = ns.ROOT / "logs" / "scores_robustness" / "all_documents_v5_sentiment_v1_mbert_ft.parquet"
REC_SHA = "e10cfa4d3ed438ec067bb40f7bc5f057b90621e033ddf4b46bed0c0d60456b05"
OUT_DIR = rb.OUTS / "news_scores_mbert_ft"
OUT = OUT_DIR / "news_mbert_ft.parquet"
SEED = 20261128
N_GUARD = 300
TOL = 1e-4
BATCH = 512


def scorer():
    import relevance_v0 as rv
    import sentiment_final as sf
    import sentiment_run as sr
    d = FINAL_ROOT / MODEL
    head = json.loads((d / "final.json").read_text(encoding="utf-8"))
    env = sr.environment(head["device"], None)
    problems = sf.provenance_problems({"environment_machine": head["machine"], "fold_devices": {"0": head["device"]},
                                       "settings": head["settings"]}, identity=rv.run_identity(),
                                      machine=sr.machine_of(env), device=env["device"],
                                      changed=sf.changed_since(head["oof_commit"], sf.cv_modules()))
    if problems:
        raise SystemExit("provenance: " + "; ".join(problems))
    builder = sf.default_builder(MODEL, head["settings"], env["device"], Path(sr.E5_STORE), sr.machine_of(env))
    rec, fitted = sf.load_final(d, builder)

    def score(docs: pd.DataFrame) -> pd.DataFrame:
        frames = []
        for i in range(0, len(docs), BATCH):
            part = docs.iloc[i:i + BATCH][["doc_id", "language", "text"]].reset_index(drop=True)
            units = sf.v5_units(part)
            p, _ = sf.score_units(builder, fitted, units, part["doc_id"].tolist())
            frames.append(pd.DataFrame({"doc_id": part["doc_id"].to_numpy(), "p_neg": p[:, 0], "p_neu": p[:, 1],
                                        "p_pos": p[:, 2], "S": p[:, 2] - p[:, 0]}))
        return pd.concat(frames, ignore_index=True)
    return rec, head, env, score


def guard(score) -> dict:
    rng = np.random.default_rng(SEED)
    rec = rb.pio.read_parquet(REC, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "language", "text", "local_day"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    v5 = v5[v5["text"].map(lambda t: isinstance(t, str))]
    pick = v5.iloc[rng.choice(len(v5), size=N_GUARD, replace=False)].reset_index(drop=True)
    s = score(pick).set_index("doc_id")["S"]
    dS = np.abs(s - rec.reindex(s.index))
    out = {"v5_docs": N_GUARD, "max_abs_dS_vs_recorded": float(dS.max()), "median_abs_dS": float(dS.median()),
           "tolerance": TOL, "by_source": pick["source"].value_counts().to_dict(),
           "by_language": pick["language"].value_counts().to_dict()}
    if not out["max_abs_dS_vs_recorded"] <= TOL:
        raise SystemExit(f"guard failed: {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not a.limit and OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (REC, REC_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    t0 = time.time()
    rec, head, env, score = scorer()
    tg = time.time()
    g = guard(score)
    g["seconds"] = round(time.time() - tg, 1)
    docs, counts = ne.needed_news_posts()
    if a.limit:
        docs = docs.iloc[:a.limit]
    t1 = time.time()
    out = score(docs)
    t_sc = time.time() - t1
    summary = {"label": "mbert_ft scores of news posts hosting 1.2 pairs; inference only, nothing trained",
               "run": r12.identity(), "final_model": {"dir": str((FINAL_ROOT / MODEL).relative_to(ns.ROOT)),
                                                      "files": rec["files"], "device": env["device"],
                                                      "final_commit": rec.get("run_identity", {}).get("git_commit")},
               "guard": g, **counts, "scored": int(len(out)), "nulls_S": int(out["S"].isna().sum()),
               "seconds_score": round(t_sc, 1), "seconds_per_post": round(t_sc / max(len(docs), 1), 4),
               "seconds_total": round(time.time() - t0, 1)}
    if a.limit:
        print(json.dumps({k: v for k, v in summary.items() if k not in ("run", "final_model")}, ensure_ascii=False, default=str))
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rb.pio.to_parquet(out, OUT, index=False)
    summary["output_sha256"] = ns.sha256(OUT)
    f = OUT_DIR / "news_mbert_ft_summary.json"
    f.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, summary["output_sha256"], f, ns.sha256(f))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
