# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import checks_2026_12 as ck  # noqa: E402

CUT = 0.92
SAME_LANGUAGE = ("ru-ru", "kz-kz")
BOOT_STREAM = 8
OUT = ck.OUT / "sensitivity" / "language_pair_threshold.json"
CHECK2 = (ck.OUT / "check2.json", "003c62964fe0f3d2770ccbcea512fb34888ec64467e68f2a681025930fb753ac")
LANGS = (ck.OUT / "followup" / "languages.json", "3a9a2815fb32936eaeb3cb95225e7081a9f298365af5e0b0a465a8e439d3be58")
D24_SHA = "e2ce8de3fbbff318d62be20fa4ebf440eb2a3c397c700943d9cc51583a4f2462"


def boot_rng():
    return np.random.default_rng(np.random.SeedSequence(ck.SEED).spawn(BOOT_STREAM + 1)[BOOT_STREAM])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def keep_mask(lang_pair: np.ndarray, cosine: np.ndarray, discovery: np.ndarray, *, cut: float = CUT,
              same_language_only: bool = True) -> np.ndarray:
    """True for the links the variant keeps. same_language_only=False (kz-ru and mixed links cut too) is the planted"""
    hit = np.isin(lang_pair, SAME_LANGUAGE) if same_language_only else np.ones(len(cosine), bool)
    return ~(discovery & hit & (cosine < cut))


def story_ids(mem: pd.DataFrame, links: pd.DataFrame, *, with_copies: bool = True) -> np.ndarray:
    """Story id per post of mem (G1 posts sorted by time) as h_stories.story_posts builds it, for any link set."""
    import g10_paraphrase as g10
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    pairs = list(zip(pos[links["doc_a"]].to_numpy(), pos[links["doc_b"]].to_numpy()))
    if with_copies:
        cc = pd.factorize(mem["story"])[0]
        first = pd.Series(np.arange(len(mem))).groupby(cc).first()
        pairs += [(i, int(first[cc[i]])) for i in range(len(mem))]
    return g10.components(len(mem), pairs)


def median_ci(x: np.ndarray, rng, b: int = ck.B) -> list:
    med = np.array([np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(b)])
    return [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]


def discovery_numbers(m: pd.DataFrame, C: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Check 2 and D24 numbers of the discovery part for story posts m (hstory, key, in_span, language)."""
    import d24_h1_availability as d24
    import h1_mass_first as h1
    import h_stories as hs
    import run_r_block as rb
    S, c = hs.story_table(m, C)
    P = m.assign(t0=m.groupby("hstory")["ts"].transform("min"))
    P = P[P["ts"] <= P["t0"] + hs.H48]
    kz_ru = P.groupby("hstory")["language"].agg(lambda s: {"kz", "ru"} <= set(s))
    S = S.assign(kz_ru=kz_ru.reindex(S.index).to_numpy(), part=S["day0"].map(rb.part),
                 open=d24.first_had_comments(P).reindex(S.index).astype(bool).to_numpy())
    S = S[~S["excl"] & (S["part"] == "discovery")]
    T = hs.h1_shares(S, c)
    T = T[T["comments"] > 0]
    G = T[h1.gov_or_news_first(T["first_layer"])].assign(open=lambda d: S.loc[d.index, "open"].to_numpy())
    x = G["share_before_first_blogger"].to_numpy(float)
    out = {"stories_2plus_posts": int((S["n_posts"] >= 2).sum()), "stories_kz_and_ru": int(S["kz_ru"].sum()),
           "stories_news_and_blogger": int((S["has_news"] & S["has_blogger"]).sum()), "stories_h1": int(len(G)),
           "comments_in_h1_stories": int(G["comments"].sum()), "median_share": float(np.median(x)),
           "stories_with_positive_share": int((x > 0).sum()), "share_of_stories_positive": float((x > 0).mean()),
           "by_first_channel_comments": {}}
    for flag, name in ((True, "open"), (False, "closed")):
        g = G[G["open"] == flag]
        y = g["share_before_first_blogger"].to_numpy(float)
        out["by_first_channel_comments"][name] = {
            "stories": int(len(g)), "median_share": float(np.median(y)) if len(y) else None,
            "share_of_stories_positive": float((y > 0).mean()) if len(y) else None,
            "median_share_under_blogger": float(g["share_under_blogger"].median()) if len(y) else None}
    return out, G


def recorded() -> dict:
    import run_r_block as rb
    c2 = json.loads(CHECK2[0].read_text(encoding="utf-8"))["parts"]["discovery"]["B_recorded"]
    h1r = json.loads((rb.OUTS / "h" / "h1_discovery.json").read_text(encoding="utf-8"))["H1_primary"]
    d = json.loads((rb.OUTS / "h" / "d24_h1_availability.json").read_text(encoding="utf-8"))["groups"]
    grp = {"open": d["first_channel_had_comments"], "closed": d["first_channel_had_no_comments"]}
    return {"stories_2plus_posts": c2["stories_2plus_posts"], "stories_kz_and_ru": c2["stories_kz_and_ru"],
            "stories_news_and_blogger": c2["stories_news_and_blogger"], "stories_h1": c2["stories_h1"],
            "comments_in_h1_stories": c2["comments_in_h1_stories"], "median_share": h1r["median_share"],
            "stories_with_positive_share": h1r["stories_with_positive_share"],
            "share_of_stories_positive": h1r["share_of_stories_positive"],
            "by_first_channel_comments": {k: {"stories": g["stories"], "median_share": g["median_share"],
                                              "share_of_stories_positive": g["share_of_stories_positive"],
                                              "median_share_under_blogger": g["median_share_under_blogger"]}
                                          for k, g in grp.items()}}


def same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < 1e-12
    return a == b


def main() -> int:
    import d24_h1_availability as d24
    import h_stories as hs
    import news_score as ns
    import run_r_block as rb
    guard_only = "--guard-only" in sys.argv
    idt = ck.identity(guard_only)
    if not guard_only:
        ck.require_clean(idt)
        if OUT.exists():
            raise SystemExit(f"{OUT} exists; never overwritten")
    lp, mp = rb.OUTS / "g10" / "links.parquet", rb.OUTS / "g1" / "story_membership.parquet"
    pins = {rb.V5: rb.V5_SHA, rb.NEWS: rb.NEWS_SHA, rb.SENT: rb.SENT_SHA, lp: ck.LINKS_SHA, mp: hs.MEM_SHA,
            rb.OUTS / "h" / "h1_discovery.json": d24.H1_SHA, rb.OUTS / "h" / "d24_h1_availability.json": D24_SHA,
            CHECK2[0]: CHECK2[1], LANGS[0]: LANGS[1]}
    for p, h in pins.items():
        if sha(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 differs from the record")
    inputs = {p.name: h for p, h in pins.items()}
    rec = recorded()

    posts, com, _ = rb.load()
    g1 = ck.load_mem(rb)
    lk = rb.pio.read_parquet(lp)
    ref = hs.story_posts(rb)
    ids = story_ids(g1, lk)
    if not (ref["doc_id"].to_numpy() == g1["doc_id"].to_numpy()).all() or not (ref["hstory"].to_numpy() == ids).all():
        raise SystemExit("story_ids does not reproduce h_stories.story_posts with the recorded links")

    pos = pd.Series(np.arange(len(g1)), index=g1["doc_id"])
    ia, ib = pos[lk["doc_a"]].to_numpy(), pos[lk["doc_b"]].to_numpy()
    day = g1["local_day"].to_numpy()
    disc = np.minimum(day[ia], day[ib]) <= rb.DISC_END
    lang = ck.languages(rb, g1["doc_id"]).to_numpy()
    pair = np.array(["-".join(sorted((str(x), str(y)))) for x, y in zip(lang[ia], lang[ib])])
    cos = lk["cosine"].to_numpy()
    keep = keep_mask(pair, cos, disc)
    lg = json.loads(LANGS[0].read_text(encoding="utf-8"))["cells"]
    s3 = lg["S3|Y"]["by_language_pair"]
    dropped = {lp_: int((disc & (pair == lp_) & ~keep).sum()) for lp_ in SAME_LANGUAGE}
    pop = {"discovery_links": int(disc.sum()), "dropped": dropped}
    if pop["discovery_links"] != sum(lg[f"{s}|{c}"]["population"] for s in ck.LINKED for c in "XY") \
            or dropped != {lp_: s3[lp_]["population"] for lp_ in SAME_LANGUAGE} or (~keep & ~disc).any():
        raise SystemExit(f"link populations differ from languages.json: {pop}")

    pk = posts.dropna(subset=["doc_id"]).set_index("doc_id")

    def story_posts_for(h: np.ndarray) -> pd.DataFrame:
        m = g1.assign(hstory=h)[["doc_id", "hstory", "channel", "host", "ts", "local_day"]]
        m = m[m["doc_id"].isin(pk.index)].copy()
        m["key"] = list(zip(pk.loc[m["doc_id"], "channel"], pk.loc[m["doc_id"], "id"]))
        m["in_span"] = pk.loc[m["doc_id"], "in_span"].to_numpy()
        m["language"] = pk.loc[m["doc_id"], "language"].to_numpy()
        return m

    C = com[["key", "ts", "channel"]]
    base, _ = discovery_numbers(story_posts_for(ids), C)
    if base["stories_2plus_posts"] != 12_795 or base["stories_h1"] != 1_286 or not same(base, rec):
        raise SystemExit(f"recorded discovery numbers not reproduced: {base}")
    guard = {"story_ids_equal_h_stories": True, "links": pop, "recorded_reproduced": True,
             "stories_2plus_posts": base["stories_2plus_posts"], "stories_h1": base["stories_h1"]}
    print(json.dumps(guard, indent=1))
    if guard_only:
        return 0

    var, G = discovery_numbers(story_posts_for(story_ids(g1, lk[keep])), C)
    var["ci95_median"] = median_ci(G["share_before_first_blogger"].to_numpy(float), boot_rng())
    rec["ci95_median"] = json.loads((rb.OUTS / "h" / "h1_discovery.json").read_text(encoding="utf-8"))["H1_primary"]["ci95_median"]
    res = {"label": "D31 language-pair threshold for the paraphrase links: descriptive, post hoc, discovery part only",
           "run": idt, "inputs_sha256": inputs,
           "rule": {"cut_same_language": CUT, "same_language_pairs": list(SAME_LANGUAGE), "tau_record": ck.TAU_RECORD,
                    "applies_to": "links whose earlier post is in the discovery part (first day <= 2026-05-31)"},
           "bootstrap": {"B": ck.B, "stream": f"SeedSequence({ck.SEED}).spawn({BOOT_STREAM + 1})[{BOOT_STREAM}]",
                         "recorded_interval": "h1_discovery.json (seed 20261213)"},
           "guard": guard,
           "links_kept": {"recorded": pop["discovery_links"], "variant": int((keep & disc).sum())},
           "recorded": rec, "variant": var,
           "note": "descriptive and post hoc; no test; the check part is not computed"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("links_kept", "recorded", "variant")}, ensure_ascii=False, indent=1))
    print(OUT, sha(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
