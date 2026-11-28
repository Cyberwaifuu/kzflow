# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

R7_STORIES = 1972


def breadth(g: pd.DataFrame, window_h: float | None = 48.0) -> int:
    """g: the posts of one component with ts and channel."""
    t0 = g["ts"].min()
    s = g if window_h is None else g[g["ts"] <= t0 + pd.Timedelta(hours=window_h)]
    return int(s["channel"].nunique())


def first_layer(g: pd.DataFrame) -> str:
    t0 = g["ts"].min()
    return "+".join(sorted(set(g.loc[g["ts"] == t0, "host"])))


def summarise(c: pd.DataFrame) -> dict:
    b = c["breadth"]
    return {"components": int(len(c)), "mean_breadth": float(b.mean()), "median_breadth": float(b.median()),
            "share_breadth_2_plus": float((b >= 2).mean()), "share_breadth_3_plus": float((b >= 3).mean())}


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    d_out = rb.OUTS / "g1"
    if (d_out / "g1_breadth.json").exists() or (d_out / "story_membership.parquet").exists():
        raise SystemExit("G1 outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, _, _ = rb.load()
    d = rb.r7(posts, members=True)
    multi = d.groupby("story")["channel"].nunique()
    if int((multi >= 2).sum()) != R7_STORIES:
        raise SystemExit(f"components with ≥ 2 channels: {int((multi >= 2).sum())} ≠ {R7_STORIES}")
    rows = []
    for s, g in d.groupby("story"):
        t0 = g["ts"].min()
        rows.append({"story": s, "breadth": breadth(g), "breadth_any_time": int(g["channel"].nunique()),
                     "first_layer": first_layer(g), "posts": int(len(g)), "part": rb.part(g.loc[g["ts"] == t0, "local_day"].iloc[0])})
    C = pd.DataFrame(rows)
    res = {"label": "G1 story breadth (near-identical texts within 48 h), descriptive, outside BH", "run": r12.identity(),
           "posts": int(len(d)), "components": int(len(C)), "components_2plus_channels_any_time": R7_STORIES,
           "components_breadth_2plus_48h": int((C["breadth"] >= 2).sum()),
           "by_first_layer": {k: summarise(v) for k, v in C.groupby("first_layer")},
           "by_first_layer_and_part": {f"{a}|{b}": summarise(v) for (a, b), v in C.groupby(["first_layer", "part"])}}
    gov = C[C["first_layer"] == "government"]["breadth"].mean()
    oth = C[C["first_layer"] != "government"]["breadth"].mean()
    res["mean_breadth_ratio_government_first_vs_other"] = float(gov / oth)
    if "--smoke" in sys.argv:
        print(json.dumps({"smoke": "ok", "components": res["components"], "posts": res["posts"],
                          "first_layers": sorted(res["by_first_layer"])}))
        return 0
    d_out.mkdir(parents=True, exist_ok=True)
    mem = d[["doc_id", "story", "channel", "host", "ts", "local_day"]].assign(ts=d["ts"].astype(str))
    rb.pio.to_parquet(mem, d_out / "story_membership.parquet", index=False)
    res["membership_sha256"] = hashlib.sha256((d_out / "story_membership.parquet").read_bytes()).hexdigest()
    (d_out / "g1_breadth.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(d_out / "g1_breadth.json", hashlib.sha256((d_out / "g1_breadth.json").read_bytes()).hexdigest(), res["membership_sha256"])
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
