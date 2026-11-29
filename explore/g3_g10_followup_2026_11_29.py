# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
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

LINKS_SHA = "53fbd837d4f142a7019e2f6e159dfd663f9b3dea2c87669da91f53b3667f7fc6"
MEM_SHA = "4a7ba07bd0eca3c49ed59cc886128ae5e9020ebcd0fc4c7469483b6e3d7709a7"
LAYERS = ("government", "blogger", "news")


def direction(dlog: pd.Series, *, sign: int = 1) -> pd.Series:
    """'depreciation' if the tenge weakens (more tenge per dollar, Δ log USD/KZT > 0), else 'appreciation'."""
    return np.where(sign * dlog > 0, "depreciation", "appreciation")


def first_layer_of(ta, tb, la, lb, *, swap: bool = False):
    if ta == tb:
        return "same time"
    first_a = (ta < tb) != swap
    return la if first_a else lb


def order_table(P: pd.DataFrame) -> dict:
    out = {}
    for a, b in (("government", "blogger"), ("government", "news"), ("news", "blogger")):
        s = P[P["pair"] == f"{a}–{b}"]
        if s.empty:
            out[f"{a}–{b}"] = {"pairs": 0}
            continue
        lag = s["lag_h"]
        out[f"{a}–{b}"] = {"pairs": int(len(s)), f"{a}_first": float((s["first"] == a).mean()),
                           f"{b}_first": float((s["first"] == b).mean()), "same_time": float((s["first"] == "same time").mean()),
                           "lag_h_median": float(lag.median()), "lag_h_iqr": [float(lag.quantile(0.25)), float(lag.quantile(0.75))]}
    return out


def main() -> int:
    import g3_fx as g3
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    od = rb.OUTS / "g3_g10_followup"
    out, fig_path = od / "followup.json", od / "g3_event_study_depreciation.png"
    if out.exists() or fig_path.exists():
        raise SystemExit("outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA), (rb.OUTS / "g10" / "links.parquet", LINKS_SHA),
                   (rb.OUTS / "g1" / "story_membership.parquet", MEM_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    res = {"label": "G3 direction and G10 order; read-only, descriptive, post hoc, no test", "run": r12.identity()}
    # --- G3
    man = list(csv.DictReader((g3.OUT / "raw_manifest_v2.csv").open(encoding="utf-8")))
    rates = {}
    for r in man:
        fx = g3.OUT / "raw" / f"rates_{r['date']}.xml"
        if hashlib.sha256(fx.read_bytes()).hexdigest() != r["sha256"]:
            raise SystemExit(f"{fx.name}: SHA-256 ≠ manifest")
        rates[r["date"]] = g3.usd_rate(fx.read_text(encoding="utf-8"))
    R = pd.Series(rates).sort_index()
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1]).strftime("%Y-%m-%d")
    dl = np.log(R).diff().reindex(days)
    a = dl.abs()
    move = (a >= float(a.quantile(1 - g3.TOP))).astype(float)
    rec_days = json.loads((g3.OUT / "g3_big_move_days.json").read_text(encoding="utf-8"))["days"]
    if sorted(move[move == 1].index.tolist()) != rec_days:
        raise SystemExit("big-move days not reproduced")
    dirs = pd.Series(direction(dl[move == 1]), index=dl[move == 1].index)
    res["G3_big_move_days"] = {d: {"direction": dirs[d], "dlog": float(dl[d]), "part": rb.part(d)} for d in rec_days}
    res["G3_counts"] = {f"{k}|{p}": int(v) for (k, p), v in pd.DataFrame({"d": dirs, "p": [rb.part(x) for x in dirs.index]}).value_counts().items()}
    res["G3_counts_total"] = dirs.value_counts().to_dict()
    posts, com, _ = rb.load()
    host = posts.set_index("source_id")["host"]
    cn = com[(com["channel"] + ":" + com["parent_post_id"].astype(str)).map(host) == "news"]
    vol = cn.groupby("local_day").size().reindex(days).fillna(0.0)
    vol[[rb.excluded(x) for x in days]] = np.nan
    vol.index, move.index = pd.Index(days), pd.Index(days)
    dow = pd.to_datetime(pd.Series(days)).dt.dayofweek.to_numpy()
    rec_ev = json.loads((g3.OUT / "g3_result.json").read_text(encoding="utf-8"))["event_study"]["coefficients"]
    ev_all = g3.fit(vol, move, range(-7, 8), dow)
    if any(abs(ev_all["coefficients"][k]["b"] - rec_ev[k]["b"]) > 1e-9 for k in rec_ev):
        raise SystemExit("recorded all-days event study not reproduced")
    dep = move.where(pd.Series(direction(dl), index=days) == "depreciation", 0.0)
    ev_dep = g3.fit(vol, dep, range(-7, 8), dow)
    res["G3_event_study"] = {"converged_depreciation_fit": ev_dep["converged"], "depreciation_days": int(dep.sum()),
                             "points": {k: {"all_days_recorded": rec_ev[k]["b"], "depreciation_only": ev_dep["coefficients"][k]["b"]} for k in rec_ev},
                             "note": "point estimates only (log rate ratio of comments under news posts); no test, no interval read"}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = list(range(-7, 8))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhline(0, color="#888", lw=0.8)
    ax.plot(ks, [rec_ev[f"m{k:+d}"]["b"] for k in ks], "o-", color="#9db4cc", label="all 14 big-move days (recorded)")
    ax.plot(ks, [ev_dep["coefficients"][f"m{k:+d}"]["b"] for k in ks], "s-", color="#2f5d8a",
            label=f"depreciation days only ({int(dep.sum())})")
    ax.set_xlabel("days from a big-move day (k > 0: after)")
    ax.set_ylabel("log rate ratio, comments under news posts")
    ax.set_title("G3 event study by direction (post hoc, descriptive, point estimates)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    od.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    # --- G10
    mem = rb.pio.read_parquet(rb.OUTS / "g1" / "story_membership.parquet")
    assert mem["local_day"].between(*ns.WINDOW).all()
    mem["ts"] = pd.to_datetime(mem["ts"], utc=True)
    m = mem.set_index("doc_id")
    L = rb.pio.read_parquet(rb.OUTS / "g10" / "links.parquet")
    L = L.assign(sa=m["story"].reindex(L["doc_a"]).to_numpy(), sb=m["story"].reindex(L["doc_b"]).to_numpy(),
                 la=m["host"].reindex(L["doc_a"]).to_numpy(), lb=m["host"].reindex(L["doc_b"]).to_numpy(),
                 ta=m["ts"].reindex(L["doc_a"]).to_numpy(), tb=m["ts"].reindex(L["doc_b"]).to_numpy(),
                 da=m["local_day"].reindex(L["doc_a"]).to_numpy(), db=m["local_day"].reindex(L["doc_b"]).to_numpy())
    if L[["sa", "sb", "la", "lb"]].isna().any().any():
        raise SystemExit("a linked post is missing from the G1 membership")
    P = L[(L["sa"] != L["sb"])].copy()
    res["G10_links"] = {"links": int(len(L)), "paraphrase_pairs": int(len(P))}
    if len(P) != 17808:
        raise SystemExit(f"{len(P)} paraphrase pairs, not the recorded 17,808")
    P = P[(P["la"] != P["lb"]) & P["la"].isin(LAYERS) & P["lb"].isin(LAYERS)].copy()
    order = {"government": 0, "news": 1, "blogger": 2}
    P["pair"] = [f"{x}–{y}" if order[x] < order[y] else f"{y}–{x}" for x, y in zip(P["la"], P["lb"])]
    P["first"] = [first_layer_of(ta, tb, la, lb) for ta, tb, la, lb in zip(P["ta"], P["tb"], P["la"], P["lb"])]
    P["lag_h"] = (pd.to_datetime(P["ta"], utc=True) - pd.to_datetime(P["tb"], utc=True)).abs().dt.total_seconds() / 3600
    P["part"] = [rb.part(min(x, y)) for x, y in zip(P["da"], P["db"])]
    res["G10_between_layer_pairs"] = int(len(P))
    res["G10_order"] = {"all": order_table(P), **{p: order_table(P[P["part"] == p]) for p in ("discovery", "check")}}
    res["G10_note"] = "publication order is not influence"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for f in (out, fig_path):
        print(f, hashlib.sha256(f.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
