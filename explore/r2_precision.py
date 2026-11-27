# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUTS = Path.home() / "Projects" / "diss" / "explore_outputs" / "topics_checks"
ORIG = OUTS / "keyword_precision_sample.csv"
ORIG_SHA = "7a358200757449c89941054e1d00ba6fb5da9c4a0345ce7da0acb873ec0c1c20"
MARKED = OUTS / "keyword_precision_sample_marked.csv"
MIN_PRECISION = 0.70


def weighted(prec: dict, shares: dict, *, by_share: bool = True) -> float | None:
    """prec, shares: language -> value. Weighted by the languages' shares among the theme's matched posts."""
    langs = [lg for lg in prec if prec[lg] is not None]
    if not langs:
        return None
    if not by_share:
        return sum(prec[lg] for lg in langs) / len(langs)
    tot = sum(shares.get(lg, 0) for lg in langs)
    return sum(prec[lg] * shares.get(lg, 0) for lg in langs) / tot if tot else None


def entry(w_all: float | None, w_gov: float | None) -> dict:
    """Rule 4c/4d: F5 needs the overall weighted precision >= .70; F4 needs that and the government-weighted >= .70."""
    ok_all = w_all is not None and w_all >= MIN_PRECISION
    ok_gov = w_gov is not None and w_gov >= MIN_PRECISION
    return {"enters_F5_by_precision": bool(ok_all), "enters_F4_by_precision": bool(ok_all and ok_gov)}


def check(orig: pd.DataFrame, marked: pd.DataFrame, still: pd.Series) -> list[str]:
    """Problems with the marked file; still: sample_id -> bool (the post still matches its theme)."""
    probs = []
    if list(orig.columns) != list(marked.columns):
        probs.append(f"columns differ: {list(marked.columns)}")
        return probs
    o, m = orig.set_index("sample_id"), marked.set_index("sample_id")
    if sorted(o.index) != sorted(m.index):
        probs.append("sample_id sets differ")
        return probs
    m = m.loc[o.index]
    for c in o.columns:
        if c == "correct":
            continue
        diff = (o[c].fillna("") != m[c].fillna(""))
        if diff.any():
            probs.append(f"column {c} changed in rows {list(o.index[diff])[:10]}")
    bad = [i for i in o.index if still.get(i, False) and m.loc[i, "correct"] not in ("0", "1")]
    if bad:
        probs.append(f"rows still matching without 0/1: {bad[:20]}")
    return probs


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    import news_score as ns
    import r2_keywords as rk
    import run_r_block as rb
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--marked", type=Path, default=MARKED)
    ap.add_argument("--out", type=Path, help="smoke: scratch directory")
    a = ap.parse_args(argv)
    out = (a.out or OUTS) / "keyword_precision.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if sha(ORIG) != ORIG_SHA:
        raise SystemExit("original sample: SHA-256 ≠ record")
    orig = pd.read_csv(ORIG, dtype=str, keep_default_na=False)
    marked = pd.read_csv(a.marked, dtype=str, keep_default_na=False)
    cov = json.loads(a.coverage.read_text(encoding="utf-8"))
    ids = set(orig["doc_id"])
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "local_day", "text"], filters=[("doc_id", "in", sorted(ids))])
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    texts = dict(zip(v5["doc_id"], v5["text"]))
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        texts.update({d: t for d, t in zip(dn["doc_id"], dn["text"]) if d in ids})
    still = {int(r["sample_id"]): r["theme"] in rk.match(texts.get(r["doc_id"])) for _, r in orig.iterrows()}
    gov = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "actor_type", "language", "local_day", "p_on_topic", "text"],
                              filters=[("actor_type", "==", "government"), ("source", "==", "telegram_post")])
    assert gov["local_day"].min() >= ns.WINDOW[0] and gov["local_day"].max() <= ns.WINDOW[1]
    gov = gov[gov["p_on_topic"] >= rb.THR]
    gov_themes = [rk.match(t) for t in gov["text"]]
    orig["sample_id"] = orig["sample_id"].astype(int)
    marked["sample_id"] = marked["sample_id"].astype(int)
    probs = check(orig, marked, pd.Series(still))
    if probs:
        raise SystemExit("marked file: " + "; ".join(probs))
    m = marked.assign(still=marked["sample_id"].map(still))
    m = m[m["still"]].assign(correct=lambda x: x["correct"].astype(int))
    res = {"label": "R2 keyword precision from the owner's marks", "inputs_sha256": {"sample": ORIG_SHA, "marked": sha(a.marked),
           "coverage": sha(a.coverage)}, "rows_no_longer_matching": sorted(k for k, v in still.items() if not v), "themes": {}}
    for t, g in m.groupby("theme"):
        prec = {lg: (float(x["correct"].mean()) if len(x) else None) for lg, x in ((lg, g[g["language"] == lg]) for lg in ("ru", "kz"))}
        n = {lg: int((g["language"] == lg).sum()) for lg in ("ru", "kz")}
        pools = cov["matched_posts_by_language"][t]
        shares = {lg: pools[lg] / max(1, pools["ru"] + pools["kz"]) for lg in ("ru", "kz")}
        w = weighted(prec, shares)
        gl = gov["language"][[t in d for d in gov_themes]].value_counts()
        gpool = {lg: int(gl.get(lg, 0)) for lg in ("ru", "kz", "parallel")}
        gshares = {lg: gpool[lg] / max(1, gpool["ru"] + gpool["kz"]) for lg in ("ru", "kz")}
        wg = weighted(prec, gshares)
        mis = g[g["correct"] == 0]
        by_term = {}
        for _, r in mis.iterrows():
            for term in r["matched_terms"].split("; "):
                by_term.setdefault(term, []).append({"sample_id": int(r["sample_id"]), "layer": r["layer"], "language": r["language"]})
        res["themes"][t] = {"precision": prec, "marked_n": n, "matched_posts": pools, "weights": shares, "weighted_precision": w,
                            "government_matched_posts": gpool, "government_weights": gshares, "government_weighted_precision": wg,
                            **entry(w, wg), "misread_by_term": by_term}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, sha(out))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
