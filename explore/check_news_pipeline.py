# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402

pio = ns.pio
V5_SCORED = ns.ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
V5_SCORED_SHA = "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb"
SENT = Path.home() / "Projects" / "diss" / "cv_pinned" / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet"
SENT_SHA = "051cc1e0de1df057f8e19205f0f2195fb7297966566707777c5cc6e1ee6a42ac"
RAW_FILES = ("tengenomika_posts.parquet", "aqorda_resmi_posts.parquet")   # one blogger, one government file
OUT_DIR = ns.OUT_DIR.parent / "news_check"


def check_file(name: str, n: int, v5, st_all) -> dict:
    path = ns.RAW / name
    ids, counts = ns.in_window_ids(path)
    df = ns.read_in_window(path, ids)
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    docs, short = ns.build_docs(df, rx_ru, rx_kz)
    docs = docs[docs["doc_id"].isin(v5.index)].iloc[:n].reset_index(drop=True)
    ref = v5.loc[docs["doc_id"]]
    same_text = float((ref["text"].to_numpy() == docs["text"].to_numpy()).mean())
    same_lang = float((ref["language"].to_numpy() == docs["language"].to_numpy()).mean())
    same_kw = float((ref["n_keywords_self"].to_numpy() == docs["n_keywords_self"].to_numpy()).mean())
    p = ns.score_relevance(docs)
    pv, _, dev = ns.score_xlmr(docs)
    S = pv[:, 2] - pv[:, 0]
    st = st_all.loc[docs["doc_id"]].to_numpy(dtype=float)
    dp = np.abs(p - ref["p_on_topic"].to_numpy(dtype=float))
    dS = np.abs(S - st)
    rng = np.random.default_rng(0)
    dS_shuffled = np.abs(S - rng.permutation(st))
    out = {"file": name, "n": len(docs), "window_counts": counts, "same_text": same_text,
           "same_language": same_lang, "same_n_keywords": same_kw,
           "max_abs_diff_p_on_topic": float(dp.max()), "max_abs_diff_S": float(dS.max()),
           "negative_control_max_abs_diff_S_shuffled": float(dS_shuffled.max()), "device": dev}
    out["ok"] = bool(same_text == 1 and same_lang == 1 and same_kw == 1 and dp.max() < 1e-4 and dS.max() < 1e-3
                     and dS_shuffled.max() > 1e-3)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--files", nargs="+", default=list(RAW_FILES))
    a = ap.parse_args(argv)
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    out_path = OUT_DIR / f"check_news_pipeline_n{a.n}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; outputs are never overwritten")
    for p, h in ((V5_SCORED, V5_SCORED_SHA), (SENT, SENT_SHA)):
        if ns.sha256(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 ≠ record")
    v5 = pio.read_parquet(V5_SCORED, columns=["doc_id", "local_day", "language", "n_keywords_self", "text", "p_on_topic"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    v5 = v5.set_index("doc_id")
    st_all = pio.read_parquet(SENT, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    per_file = [check_file(f, a.n, v5, st_all) for f in a.files]
    res = {"label": "check of the news scoring path on v5 posts (raw blogger and government files); not a result",
           "inputs_sha256": {V5_SCORED.name: V5_SCORED_SHA, SENT.name: SENT_SHA},
           "head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ns.ROOT).stdout.strip(),
           "files": per_file, "ok": all(f["ok"] for f in per_file)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print(out_path, ns.sha256(out_path))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
