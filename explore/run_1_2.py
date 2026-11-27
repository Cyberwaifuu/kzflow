# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import pc_pairs as pp  # noqa: E402
import r_models as rm  # noqa: E402
import run_r_block as rb  # noqa: E402

SMOKE = "--smoke" in sys.argv
B_PERM, SEED_PERM = (9 if SMOKE else 1000), 20261126
OUT_DIR = rb.OUTS / "1_2" / "discovery"
ANALYSES = ("counts", "f3_main", "robustness", "heterogeneity")
CLANGS = ("kz", "mixed", "other")                      # comment language, Russian = reference
R8_FULL = rb.OUTS / "r_block" / "followup" / "r8_full.json"
R8_FULL_SHA = "09ffb5f9354a7a7bb77f774f58bda1f2e64cb687fc8a8104142a33882460dde9"
CODE = ("explore/run_1_2.py", "explore/pc_pairs.py", "explore/run_r_block.py", "explore/r_models.py")


def identity() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ns.ROOT).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ns.ROOT).stdout.strip()
    return {"branch": ns.branch(), "commit": head, "clean_tree": not status, "status": status.splitlines(),
            "code_sha256": {f: hashlib.sha256((ns.ROOT / f).read_bytes()).hexdigest() for f in CODE}, "smoke": SMOKE}


def pairs_table(posts: pd.DataFrame, com: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "local_day", "language", "p_on_topic",
                                             "char_length_original"], filters=[("source", "==", "telegram_comment")])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    sent = rb.pio.read_parquet(rb.SENT, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    v5 = v5.assign(S_c=v5["doc_id"].map(sent)).set_index("source_id")
    c = com[com["in_v5"]].copy()
    sid = c["channel"] + ":" + c["id"].astype(str)
    for a, b in (("S_c", "S_c"), ("p_c", "p_on_topic"), ("len_c", "char_length_original"), ("lang_c", "language"),
                 ("day_c", "local_day")):
        c[a] = sid.map(v5[b]).to_numpy()
    pk = posts.set_index(["channel", "id"])
    idx = pd.MultiIndex.from_tuples(c["key"])
    for a, b in (("S_p", "S"), ("p_p", "p_on_topic"), ("lang_p", "language"), ("host", "host"), ("cell", "chday"),
                 ("part", "part"), ("day_p", "local_day")):
        c[a] = pk[b].reindex(idx).to_numpy()
    c["post"] = [f"{a}:{b}" for a, b in c["key"]]
    assert c["day_p"].min() >= ns.WINDOW[0] and c["day_p"].max() <= ns.WINDOW[1]      # parent posts in the window
    n = {"v5_comments": int(len(v5)), "with_in_window_parent": int(len(c)),
         "by_host": c["host"].value_counts().to_dict()}
    n["government_hosted_descriptive_only"] = int((c["host"] == "government").sum())
    c = c[c["host"].isin(["blogger", "news"])]
    excl = c["day_p"].map(rb.excluded)
    n["capture_excluded_by_post_day"] = int(excl.sum())
    c = c[~excl]
    n["missing_S_post"], n["missing_S_comment"] = int(c["S_p"].isna().sum()), int(c["S_c"].isna().sum())
    c = c[c["S_p"].notna() & c["S_c"].notna()].copy()
    c["hour_c"] = c["ts"].dt.tz_convert("Etc/GMT-5").dt.hour
    c["delay_h"] = c["dh"]
    n["pairs_blogger_news"] = int(len(c))
    n["by_part_host"] = {f"{a}|{b}": int(v) for (a, b), v in c.groupby(["part", "host"]).size().items()}
    return c, n


def design(c: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = {"S_p": c["S_p"].to_numpy(float), "log_len_c": np.log(c["len_c"].to_numpy(float))}
    for lg in CLANGS:
        cols[f"lang_c_{lg}"] = (c["lang_c"] == lg).to_numpy(float)
    for h in range(1, 24):
        cols[f"hour_{h}"] = (c["hour_c"] == h).to_numpy(float)
    names = list(cols)
    return np.column_stack([cols[k] for k in names]), names


def fit(c: pd.DataFrame, label: str, *, weights: bool = False, perm: bool = False) -> dict:
    X, names = design(c)
    keep = rm.full_rank_columns(X, np.ones(len(c)), c["cell"].to_numpy())     # D7 rule within cells, S_p first
    if not keep[0]:
        return {"pairs": int(len(c)), "note": "S_p has no variation within cells: not estimable"}
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    w = (c["p_p"] * c["p_c"]).to_numpy(float) if weights else None
    f = pp.fe_ols(c["S_c"].to_numpy(float), X, c["cell"].to_numpy(), w=w)
    V, G = pp.cluster_vcov(f, c["post"].to_numpy())
    V2, info2 = pp.twoway_vcov(f, c["post"].to_numpy(), c["day_c"].to_numpy())
    b, se, se2 = float(f["beta"][0]), float(np.sqrt(V[0, 0])), float(np.sqrt(max(V2[0, 0], 0)))
    out = {"pairs": int(len(c)), "posts": int(c["post"].nunique()), "cells": f["groups"], "channels": int(c["channel"].nunique()),
           "weighted": weights, "columns_dropped_rank": [n for n, k in zip(design(c.head(1))[1], keep) if not k],
           "b": b, "se_post": se, "ci95_post": [b - 1.96 * se, b + 1.96 * se], "clusters_post": G,
           "se_twoway": se2, "ci95_twoway": [b - 1.96 * se2, b + 1.96 * se2], "clusters_twoway": info2,
           "by_host": c["host"].value_counts().to_dict(), "by_post_language": c["lang_p"].value_counts().to_dict(),
           "by_comment_language": c["lang_c"].value_counts().to_dict()}
    if perm:
        Z = X[:, 1:]
        r = pp.block_perm_p(c["S_c"].to_numpy(float), X[:, 0], Z, c["cell"].to_numpy(), c["post"].to_numpy(),
                            B=B_PERM, seed=SEED_PERM)
        if abs(r["b"] - b) > 1e-9:
            raise SystemExit("permutation b differs from the fitted b")
        out.update({"p_perm": r["p"], "B_perm": r["B"], "cells_permuted": r["cells_permuted"], "perm_draws_sd": r["draws_sd"]})
    if SMOKE:
        print(json.dumps({"fit": label, **{k: v for k, v in out.items() if k in ("pairs", "posts", "cells", "channels",
                                                                                "clusters_post", "clusters_twoway",
                                                                                "columns_dropped_rank", "cells_permuted")}}), flush=True)
    return out


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not SMOKE:
        there = [a for a in ANALYSES if (OUT_DIR / f"{a}.json").exists()]
        if there:
            raise SystemExit(f"{OUT_DIR} already holds {there}; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (R8_FULL, R8_FULL_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    ident = identity()
    posts, com, _ = rb.load()
    c, counts = pairs_table(posts, com)
    disc = c[c["part"] == "discovery"]
    main_s = disc[(disc["p_p"] >= rb.THR) & (disc["p_c"] >= rb.THR)]
    r8 = json.loads(R8_FULL.read_text(encoding="utf-8"))
    lang_err = {k: {m: v[m] for m in ("n", "kappa_argmax_q", "mse_S")} for k, v in r8["by_language"].items()}

    def save(name: str, obj: dict) -> None:
        if SMOKE:
            return
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        f = OUT_DIR / f"{name}.json"
        f.write_text(json.dumps({"label": "1.2 post–comment pairs, discovery part; exploratory, post hoc", "run": ident,
                                 **obj}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f, ns.sha256(f), flush=True)

    counts.update({"discovery_all_pairs": int(len(disc)), "discovery_main_on_topic_both": int(len(main_s)),
                   "main_by_host": main_s["host"].value_counts().to_dict(),
                   "main_by_language_pair": {f"{a}>{b}": int(v) for (a, b), v in main_s.groupby(["lang_p", "lang_c"]).size().items()},
                   "nulls_main": main_s[["S_p", "S_c", "p_p", "p_c", "len_c", "lang_c", "hour_c"]].isna().sum().to_dict()})
    save("counts", counts)
    t = time.time()
    save("f3_main", {"F3": fit(main_s, "F3_main", perm=True), "seconds": round(time.time() - t, 1),
                     "shared_scorer_error": "not run: final mbert_ft and e5_lr models do not exist (only xlmr_ft in "
                                            "cv_pinned/models/sentiment_v1/final/); the reading rule's second step "
                                            "cannot be applied",
                     "wording": "a same-day message-level association; commenters select themselves; not influence"})
    save("robustness", {"weighted_p_post_x_p_comment_all_pairs": fit(disc, "weighted_all", weights=True),
                        "all_pairs_unweighted": fit(disc, "all_unweighted")})
    het = {"delay": {}, "host": {}, "language_same_or_different": {}, "post_x_comment_language": {}}
    for lo, hi in ((0, 1), (1, 6), (6, 24), (24, np.inf)):
        s = main_s[(main_s["delay_h"] > lo) & (main_s["delay_h"] <= hi)] if lo > 0 else main_s[main_s["delay_h"] <= hi]
        het["delay"][f"{lo}-{hi}h"] = fit(s, f"delay {lo}-{hi}")
    for h in ("blogger", "news"):
        het["host"][h] = fit(main_s[main_s["host"] == h], f"host {h}")
    same = main_s["lang_p"] == main_s["lang_c"]
    het["language_same_or_different"] = {"same": fit(main_s[same], "same language"),
                                         "different": fit(main_s[~same], "different language")}
    for a in ("ru", "kz"):
        for b in ("ru", "kz"):
            s = main_s[(main_s["lang_p"] == a) & (main_s["lang_c"] == b)]
            het["post_x_comment_language"][f"{a}>{b}"] = fit(s, f"{a}>{b}") if s["post"].nunique() >= 30 else {"pairs": int(len(s)), "posts": int(s["post"].nunique()), "note": "under 30 posts: not fitted"}
    het["per_language_model_error"] = {"note": rb.PER_LANG_NOTE, "R8_by_language": lang_err}
    save("heterogeneity", het)
    if SMOKE:
        print(json.dumps({"smoke": "ok", "counts": {k: v for k, v in counts.items() if not isinstance(v, dict)}}), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
