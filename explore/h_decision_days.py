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

SEED, B = 20261217, 9999
LAYERS = ("government", "blogger", "news", "mass")


def perm_p(obs: np.ndarray, comp: np.ndarray, *, rng, B: int = B, greater: bool = True) -> float:
    k = len(obs)
    m = obs.mean()
    draws = np.array([comp[rng.choice(len(comp), size=k, replace=False)].mean() for _ in range(B)])
    hits = (draws >= m) if greater else (np.abs(draws - comp.mean()) >= abs(m - comp.mean()))
    return float((1 + hits.sum()) / (B + 1))


def main() -> int:
    import news_score as ns
    import r2_base_rate as br
    import r2_keywords as rk
    import r3_pairs as r3
    import run_1_2 as r12
    import run_r_block as rb
    od = rb.OUTS / "h"
    out, fig = od / "decision_days.json", od / "decision_days.png"
    if out.exists() or fig.exists():
        raise SystemExit("outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    dec = sorted({x["date"] for x in br.decisions()})
    if len(dec) != 5:
        raise SystemExit(f"{len(dec)} decision days, not 5")
    posts, com, _ = rb.load()
    loc = lambda s: pd.to_datetime(s, utc=True).dt.tz_convert("Etc/GMT-5")   # noqa: E731
    docs = pd.concat([pd.DataFrame({"layer": posts["host"], "t": loc(posts["ts"])}),
                      pd.DataFrame({"layer": "mass", "t": loc(com["ts"])})], ignore_index=True)
    docs["day"] = docs["t"].dt.strftime("%Y-%m-%d")
    docs = docs[docs["day"].between(*ns.WINDOW)]
    win = docs[(docs["t"].dt.hour == 12) & (docs["t"].dt.minute < 10)]
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1])
    comp = [d.strftime("%Y-%m-%d") for d in days if d.dayofweek < 5 and not rb.excluded(d.strftime("%Y-%m-%d"))
            and d.strftime("%Y-%m-%d") not in dec]
    cnt = win.groupby(["layer", "day"]).size()
    rng = np.random.default_rng(SEED)
    res = {"label": "decision-day figure (descriptive, no test in BH)", "run": r12.identity(), "decision_days": dec,
           "comparison_days": len(comp), "window": "12:00–12:10 Almaty", "layers": {}}
    for ly in LAYERS:
        o = np.array([cnt.get((ly, d), 0) for d in dec], float)
        c = np.array([cnt.get((ly, d), 0) for d in comp], float)
        res["layers"][ly] = {"decision_days": dict(zip(dec, o.astype(int).tolist())), "decision_mean": float(o.mean()),
                             "comparison_mean": float(c.mean()), "comparison_p90": float(np.percentile(c, 90)),
                             "ratio": float(o.mean() / c.mean()) if c.mean() > 0 else None, "perm_p": perm_p(o, c, rng=rng)}
    # comments under base-rate news/government posts before the first blogger base-rate post (decision days)
    sel = {"base rate": rk.PATTERNS["base rate"]}
    v5 = rb.pio.read_parquet(rb.V5, columns=["source_id", "local_day", "text"], filters=[("source", "==", "telegram_post")])
    v5 = v5[v5["local_day"].isin(dec)]
    assert v5["local_day"].between(*ns.WINDOW).all()
    nw = r3.news_posts(None)
    nw = nw[nw["local_day"].isin(dec)]
    assert nw["local_day"].between(*ns.WINDOW).all()
    text = pd.concat([v5.set_index("source_id")["text"], nw.set_index("source_id")["text"]])
    p = posts[posts["local_day"].isin(dec)].copy()
    p["base_rate"] = p["source_id"].map(lambda s: "base rate" in rk.match(text.get(s), sel))
    p["t"] = loc(p["ts"])
    before = {}
    for d in dec:
        noon = pd.Timestamp(f"{d} 12:00", tz="Etc/GMT-5")
        bl = p[(p["local_day"] == d) & (p["host"] == "blogger") & p["base_rate"] & (p["t"] >= noon)]
        first_b = bl["t"].min() if len(bl) else None
        hp = p[(p["local_day"] == d) & p["host"].isin(["news", "government"]) & p["base_rate"]]
        keys = set(zip(hp["channel"], hp["id"]))
        cc = com[[k in keys for k in com["key"]]]
        ct = loc(cc["ts"])
        cc = cc[(ct >= noon) & (ct.dt.strftime("%Y-%m-%d") == d)]
        ct = loc(cc["ts"])
        before[d] = {"base_rate_posts": {h: int((hp["host"] == h).sum()) for h in ("news", "government")},
                     "blogger_base_rate_posts_after_noon": int(len(bl)),
                     "first_blogger_post": None if first_b is None else first_b.strftime("%H:%M"),
                     "comments_from_noon": int(len(cc)),
                     "share_before_first_blogger": (None if first_b is None or len(cc) == 0 else float((ct < first_b).mean()))}
    res["comments_before_first_blogger_post"] = before
    res["keyword_precision_note"] = "base-rate keyword list, weighted precision .80"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(LAYERS))
    ax.bar(x - 0.2, [res["layers"][ly]["decision_mean"] for ly in LAYERS], 0.4, color="#2f5d8a", label="decision days (5)")
    ax.bar(x + 0.2, [res["layers"][ly]["comparison_mean"] for ly in LAYERS], 0.4, color="#9db4cc", label=f"other working days ({len(comp)})")
    ax.set_xticks(x, ["government posts", "blogger posts", "news posts", "comments"])
    ax.set_ylabel("documents in 12:00–12:10 (mean per day)")
    ax.set_yscale("log")
    ax.set_title("Base-rate decision days, 12:00–12:10 Almaty (post hoc, descriptive)")
    ax.legend(frameon=False, fontsize=8)
    f.tight_layout()
    od.mkdir(parents=True, exist_ok=True)
    f.savefig(fig, dpi=150)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for x_ in (out, fig):
        print(x_, hashlib.sha256(x_.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
