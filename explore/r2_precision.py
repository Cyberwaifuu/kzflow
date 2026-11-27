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


def pools(languages, themes, theme: str, *, parallel: bool = True) -> dict:
    """Russian and Kazakh weight pools of a theme over matched posts (languages, themes: per post)."""
    import r2_keywords as rk
    out = {"ru": 0.0, "kz": 0.0}
    for lg, d in zip(languages, themes):
        if theme not in d:
            continue
        if lg in ("ru", "kz"):
            out[lg] += 1
        elif lg == "parallel" and parallel:
            ls = rk.lists_of(theme, d[theme])
            for x in ls:
                out[x] += 1 / len(ls)
    return out


def shares_of(pool: dict) -> dict:
    tot = pool["ru"] + pool["kz"]
    return {lg: (pool[lg] / tot if tot else 0.0) for lg in ("ru", "kz")}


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
    ap.add_argument("--weights-only", action="store_true", help="weights before/after the parallel rule; no marks")
    a = ap.parse_args(argv)
    out = (a.out or OUTS) / ("keyword_weights.json" if a.weights_only else "keyword_precision.json")
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if sha(ORIG) != ORIG_SHA:
        raise SystemExit("original sample: SHA-256 ≠ record")
    orig = pd.read_csv(ORIG, dtype=str, keep_default_na=False)
    cov = json.loads(a.coverage.read_text(encoding="utf-8"))
    ids = set(orig["doc_id"])
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "actor_type", "language", "local_day", "p_on_topic", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    texts = dict(zip(v5.loc[v5["doc_id"].isin(ids), "doc_id"], v5.loc[v5["doc_id"].isin(ids), "text"]))
    pon = rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "p_on_topic"]).set_index("doc_id")["p_on_topic"]
    news = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        assert dn["local_day"].min() >= ns.WINDOW[0] and dn["local_day"].max() <= ns.WINDOW[1]
        texts.update({d: t for d, t in zip(dn["doc_id"], dn["text"]) if d in ids})
        news.append(dn.loc[dn["doc_id"].map(pon) >= rb.THR, ["doc_id", "language", "text"]].assign(actor_type="news"))
    on = v5[(v5["p_on_topic"] >= rb.THR) & (v5["source"] == "telegram_post")][["doc_id", "language", "actor_type", "text"]]
    allp = pd.concat([on] + news, ignore_index=True)
    allp["themes"] = [rk.match(t) for t in allp["text"]]
    gv = allp[allp["actor_type"] == "government"]
    import r2_themes as th
    wts = {}
    for t in th.NAMED:
        po_b, po_a = pools(allp["language"], allp["themes"], t, parallel=False), pools(allp["language"], allp["themes"], t)
        pg_b, pg_a = pools(gv["language"], gv["themes"], t, parallel=False), pools(gv["language"], gv["themes"], t)
        wts[t] = {"overall_pool_before": po_b, "overall_pool_after": po_a, "overall_weights_before": shares_of(po_b),
                  "overall_weights_after": shares_of(po_a), "government_pool_before": pg_b, "government_pool_after": pg_a,
                  "government_weights_before": shares_of(pg_b), "government_weights_after": shares_of(pg_a)}
    bad = {t: (wts[t]["overall_pool_before"], cov["matched_posts_by_language"][t]) for t in th.NAMED
           if {k: int(v) for k, v in wts[t]["overall_pool_before"].items()} != cov["matched_posts_by_language"][t]}
    if bad:
        raise SystemExit(f"pools before the parallel rule ≠ coverage file: {bad}")
    if a.weights_only:
        res = {"label": "R2 keyword precision weights before/after the parallel rule (rule 4d note); no marks",
               "inputs_sha256": {"coverage": sha(a.coverage)}, "weights": wts}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(out, sha(out))
        return 0
    marked = pd.read_csv(a.marked, dtype=str, keep_default_na=False)
    still = {int(r["sample_id"]): r["theme"] in rk.match(texts.get(r["doc_id"])) for _, r in orig.iterrows()}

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
        shares, gshares = wts[t]["overall_weights_after"], wts[t]["government_weights_after"]
        w, wg = weighted(prec, shares), weighted(prec, gshares)
        mis = g[g["correct"] == 0]
        by_term = {}
        for _, r in mis.iterrows():
            for term in r["matched_terms"].split("; "):
                by_term.setdefault(term, []).append({"sample_id": int(r["sample_id"]), "layer": r["layer"], "language": r["language"]})
        res["themes"][t] = {"precision": prec, "marked_n": n, **wts[t], "weighted_precision": w, "government_weighted_precision": wg,
                            **entry(w, wg), "misread_by_term": by_term}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, sha(out))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
