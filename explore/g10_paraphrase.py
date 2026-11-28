# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SMOKE = "--smoke" in sys.argv
WINDOW_H = 48
NULL_GAP_D = 30
Q = 99.5
N_NULL = 2_000_000
SEED_NULL = 20261209


def mnn_edges(E: np.ndarray, ts_h: np.ndarray, chan: np.ndarray, thr: float, *, window_h: float = WINDOW_H,
              mutual: bool = True, block: int = 512) -> list[tuple[int, int, float]]:
    """E rows normalised, ts_h sorted ascending (hours), chan codes. Cross-channel nearest neighbours within the window."""
    n = len(E)
    nn = np.full(n, -1)
    best = np.full(n, -np.inf)
    for s in range(0, n, block):
        e = min(n, s + block)
        lo = np.searchsorted(ts_h, ts_h[s] - window_h, "left")
        hi = np.searchsorted(ts_h, ts_h[e - 1] + window_h, "right")
        S = E[s:e] @ E[lo:hi].T
        dt = np.abs(ts_h[s:e, None] - ts_h[None, lo:hi])
        S[(dt > window_h) | (chan[s:e, None] == chan[None, lo:hi])] = -np.inf
        j = S.argmax(1)
        v = S[np.arange(e - s), j]
        nn[s:e] = np.where(np.isfinite(v), j + lo, -1)
        best[s:e] = v
    out = []
    for i in range(n):
        j = nn[i]
        if j >= 0 and best[i] >= thr and (not mutual or nn[j] == i) and (not mutual or i < j):
            out.append((i, int(j), float(best[i])))
    return out


def null_threshold(E: np.ndarray, ts_h: np.ndarray, chan: np.ndarray, *, n: int = N_NULL, seed: int = SEED_NULL) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(E), n), rng.integers(0, len(E), n)
    ok = (np.abs(ts_h[i] - ts_h[j]) > NULL_GAP_D * 24) & (chan[i] != chan[j])
    i, j = i[ok], j[ok]
    c = np.einsum("ij,ij->i", E[i], E[j])
    return float(np.percentile(c, Q)), int(len(c))


def components(n: int, pairs) -> np.ndarray:
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in pairs:
        ra, rb_ = find(a), find(b)
        if ra != rb_:
            parent[rb_] = ra
    return np.array([find(a) for a in range(n)])


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import g1_breadth as g1
    import news_score as ns
    import r3_pairs as r3
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    if SMOKE:
        rb.B_SCORE = 9
    od = rb.OUTS / "g10"
    if not SMOKE and (od / "g10_discovery.json").exists():
        raise SystemExit("G10 output exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA), (r3.STORE, r3.STORE_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    mem_f = rb.OUTS / "g1" / "story_membership.parquet"
    if ns.sha256(mem_f) != "4a7ba07bd0eca3c49ed59cc886128ae5e9020ebcd0fc4c7469483b6e3d7709a7":
        raise SystemExit("G1 membership: SHA-256 ≠ record")
    mem = rb.pio.read_parquet(mem_f)
    mem["ts"] = pd.to_datetime(mem["ts"], utc=True)
    if SMOKE:
        mem = mem[mem["local_day"] <= "2026-01-20"]
    mem = mem.sort_values("ts").reset_index(drop=True)
    news_ids = set(rb.pio.read_parquet(rb.NEWS, columns=["doc_id"])["doc_id"])
    is_news = mem["doc_id"].isin(news_ids).to_numpy()
    E = np.zeros((len(mem), 384), dtype=np.float32)
    st = r3.store_rows(mem.loc[~is_news, "doc_id"].tolist())
    if len(st) != int((~is_news).sum()):
        raise SystemExit("store rows missing for v5 posts")
    E[~is_news] = np.stack(st.reindex(mem.loc[~is_news, "doc_id"]).to_numpy())
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    fr = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        assert dn["local_day"].min() >= ns.WINDOW[0] and dn["local_day"].max() <= ns.WINDOW[1]
        fr.append(dn[dn["doc_id"].isin(set(mem.loc[is_news, "doc_id"]))][["doc_id", "language", "text"]])
    nd = pd.concat(fr, ignore_index=True).set_index("doc_id").loc[mem.loc[is_news, "doc_id"]].reset_index()
    E[is_news] = r3.encode_docs(nd)
    v5p = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "language", "text"], filters=[("source", "==", "telegram_post")])
    pick = v5p.iloc[np.random.default_rng(SEED_NULL).choice(len(v5p), size=r3.N_CONTROL, replace=False)]
    ctl = r3.control(pick, r3.store_rows(pick["doc_id"].tolist()), np.random.default_rng(SEED_NULL + 1))
    if ctl["share_within_store_tolerance"] < 1.0:
        raise SystemExit(f"encoder control failed: {ctl}")
    E = r3.norm(E.astype(np.float32))
    ts_h = ((mem["ts"] - mem["ts"].min()).dt.total_seconds() / 3600).to_numpy()
    chan = pd.factorize(mem["channel"])[0]
    thr, n_null = null_threshold(E, ts_h, chan)
    links = mnn_edges(E, ts_h, chan, thr)
    copy_comp = pd.factorize(mem["story"])[0]
    cross = [(i, j, c) for i, j, c in links if copy_comp[i] != copy_comp[j]]
    pairs = [(i, j) for i, j, _ in links]
    by_copy = pd.Series(np.arange(len(mem))).groupby(copy_comp).first()
    pairs += [(i, int(by_copy[copy_comp[i]])) for i in range(len(mem))]
    comp = components(len(mem), pairs)
    mem["story2"] = comp
    para = set(comp[[i for i, j, _ in cross]])
    rows = []
    for s, g in mem.groupby("story2"):
        t0 = g["ts"].min()
        first = g[g["ts"] == t0]
        rows.append({"story": s, "breadth": g1.breadth(g), "first_layer": g1.first_layer(g), "posts": int(len(g)),
                     "kind": "paraphrase" if s in para else "copy", "day": first["local_day"].iloc[0],
                     "first_channel": sorted(first["channel"])[0]})
    C = pd.DataFrame(rows)
    C["gov_first"] = C["first_layer"].str.split("+").map(lambda x: "government" in x).astype(float)
    C["part"] = [rb.part(d) for d in C["day"]]
    res = {"label": "G10 spread including paraphrases, discovery part; primary (BH family)", "run": r12.identity(),
           "posts": int(len(mem)), "news_posts_encoded": int(is_news.sum()), "encoder_control": ctl,
           "threshold_cosine": thr, "null_pairs": n_null, "links": len(links), "links_joining_copy_components": len(cross),
           "stories": int(len(C)), "by_kind": C["kind"].value_counts().to_dict(),
           "by_first_layer": {k: {"stories": int(len(v)), "mean_breadth": float(v["breadth"].mean()),
                                  "share_breadth_2_plus": float((v["breadth"] >= 2).mean())} for k, v in C.groupby("first_layer")},
           "by_kind_and_first_layer": {f"{a}|{b}": {"stories": int(len(v)), "mean_breadth": float(v["breadth"].mean()),
                                                     "share_breadth_2_plus": float((v["breadth"] >= 2).mean())}
                                       for (a, b), v in C.groupby(["kind", "first_layer"])}}

    def ppml(D: pd.DataFrame, label: str, boot: bool) -> dict:
        X = D[["gov_first"]].to_numpy(float)
        y, g, cl = D["breadth"].to_numpy(float), D["day"].to_numpy(), D["first_channel"].to_numpy()
        sep = rm.separated_rows(X, y, g)
        X, y, g, cl = X[~sep], y[~sep], g[~sep], cl[~sep]
        f = rm.ppml_fe(y, X, g)
        V = rm.cluster_vcov(f, cl)
        b, se = float(f["beta"][0]), float(np.sqrt(V[0, 0]))
        r = {"stories": int(len(D)), "n_used": f["n_used"], "converged": f["converged"], "estimate": b, "rate_ratio": float(np.exp(b)),
             "ci95_cr1": [b - 1.96 * se, b + 1.96 * se], "rate_ratio_ci95_cr1": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))]}
        if boot:
            r["p"] = rm.score_boot_p(y, X, g, cl, 0, B=rb.B_SCORE, seed=rb.SEED_SCORE)["p"]
            if not SMOKE:
                ci = rm.score_boot_ci(y, X, g, cl, 0, b, se, B=rb.B_SCORE, seed=rb.SEED_SCORE)
                r["ci95_score_inverted"] = ci["ci"]
                r["rate_ratio_ci95_score_inverted"] = [None if v is None else float(np.exp(v)) for v in ci["ci"]]
        if SMOKE:
            print(json.dumps({"fit": label, **{k: v for k, v in r.items() if k in ("stories", "n_used", "converged")}}), flush=True)
        return r
    disc = C[C["part"] == "discovery"]
    res["G10_main"] = ppml(disc, "G10_main", True)
    res["secondary_copy_stories"] = ppml(disc[disc["kind"] == "copy"], "copy", False)
    res["secondary_paraphrase_stories"] = ppml(disc[disc["kind"] == "paraphrase"], "paraphrase", False)
    if SMOKE:
        print(json.dumps({"smoke": "ok", **{k: v for k, v in res.items() if k in ("posts", "news_posts_encoded", "threshold_cosine", "links", "links_joining_copy_components", "stories", "by_kind")}}, default=str))
        return 0
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(mem["doc_id"][i], mem["doc_id"][j], c) for i, j, c in links], columns=["doc_a", "doc_b", "cosine"]).pipe(
        lambda x: rb.pio.to_parquet(x, od / "links.parquet", index=False))
    res["links_sha256"] = hashlib.sha256((od / "links.parquet").read_bytes()).hexdigest()
    (od / "g10_discovery.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(od / "g10_discovery.json", hashlib.sha256((od / "g10_discovery.json").read_bytes()).hexdigest(), res["links_sha256"])
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
