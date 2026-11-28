# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NOON = "--noon" in sys.argv
SUFFIX = "_noon" if NOON else ""
HOURS = range(-6, 25)
TENMIN = range(-6, 18)


def hour_bin(ts: pd.Series, t0: pd.Timestamp, *, floor: bool = True, minutes: int = 60) -> pd.Series:
    h = (ts - t0).dt.total_seconds() / (60 * minutes)
    return np.floor(h) if floor else np.round(h)


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r2_base_rate as br
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "g8"
    if (out / f"g8_hours{SUFFIX}.json").exists():
        raise SystemExit("G8 output exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if ns.sha256(rb.V5) != rb.V5_SHA or ns.sha256(rb.NEWS) != rb.NEWS_SHA:
        raise SystemExit("inputs: SHA-256 ≠ record")
    dec = br.decisions()
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "actor_type", "date", "local_day", "text"],
                             filters=[("source", "==", "telegram_post")])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    v5 = v5.assign(hit=[br.matches(t) for t in v5["text"]], layer=v5["actor_type"]).drop(columns="text")
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    fr = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        assert dn["local_day"].min() >= ns.WINDOW[0] and dn["local_day"].max() <= ns.WINDOW[1]
        fr.append(dn.assign(hit=[br.matches(t) for t in dn["text"]], layer="news")[["doc_id", "source_id", "date", "hit", "layer"]])
    news = pd.concat(fr, ignore_index=True)
    docs = pd.concat([v5[v5["hit"]][["doc_id", "layer", "date"]], news[news["hit"]][["doc_id", "layer", "date"]]], ignore_index=True)
    docs["t"] = pd.to_datetime(docs["date"], utc=True).dt.tz_convert("Etc/GMT-5").dt.tz_localize(None)
    _, com, _ = rb.load()
    hit_news = set(news.loc[news["hit"], "source_id"])
    cu = com[(com["channel"] + ":" + com["parent_post_id"].astype(str)).isin(hit_news)].copy()
    cu["t"] = pd.to_datetime(cu["date"], utc=True).dt.tz_convert("Etc/GMT-5").dt.tz_localize(None)
    res = {"label": "G8 base rate by the hour around the five decisions; descriptive, post hoc, no test", "run": r12.identity(),
           "hour_zero": ("12:00 Almaty on the decision day (D22)" if NOON else
                         "publication time of the NBK press-release page (stored archive, UTC+5)"), "decisions": {}}
    series = {"government": docs[docs["layer"] == "government"], "news": docs[docs["layer"] == "news"],
              "blogger": docs[docs["layer"] == "blogger"], "comments under news": cu}
    total = {k: np.zeros(len(HOURS)) for k in series}
    total10 = {k: np.zeros(len(TENMIN)) for k in series}
    for x in dec:
        t0 = pd.Timestamp(x["date"] + " 12:00") if NOON else pd.Timestamp(x["announced_local"])
        row = {"hour_zero": str(t0), "announced_local": x["announced_local"], "rate_percent": x["rate_percent"], "change_pp": x["change_pp"], "counts": {}}
        for k, s in series.items():
            hb = hour_bin(s["t"], t0)
            c = [int((hb == h).sum()) for h in HOURS]
            row["counts"][k] = c
            total[k] += np.array(c)
            b10 = hour_bin(s["t"], t0, minutes=10)
            c10 = [int((b10 == h).sum()) for h in TENMIN]
            row.setdefault("counts_10min", {})[k] = c10
            total10[k] += np.array(c10)
        res["decisions"][x["date"]] = row
    res["hours"] = list(HOURS)
    res["total_over_decisions"] = {k: [int(v) for v in total[k]] for k in total}
    res["bins_10min"] = list(TENMIN)
    res["total_over_decisions_10min"] = {k: [int(v) for v in total10[k]] for k in total10}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"g8_hours{SUFFIX}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(series), 1, figsize=(8, 7), sharex=True)
    for ax, (k, v) in zip(axes, total.items()):
        ax.bar(list(HOURS), v, color="#2f5d8a", width=0.8)
        ax.axvline(-0.5, color="#c0392b", lw=0.8)
        ax.set_ylabel(k, rotation=0, ha="right", va="center", fontsize=9)
    axes[-1].set_xlabel("hours from " + ("12:00 Almaty" if NOON else "the press-release page") + " (summed over the five decisions)")
    axes[0].set_title("G8 base-rate mentions by the hour (post hoc, descriptive)")
    fig.tight_layout()
    fig.savefig(out / f"g8_hours{SUFFIX}.png", dpi=150)
    fig, axes = plt.subplots(len(series), 1, figsize=(8, 7), sharex=True)
    for ax, (k, v) in zip(axes, total10.items()):
        ax.bar([10 * b for b in TENMIN], v, color="#2f5d8a", width=8)
        ax.axvline(-5, color="#c0392b", lw=0.8)
        ax.set_ylabel(k, rotation=0, ha="right", va="center", fontsize=9)
    axes[-1].set_xlabel("minutes from " + ("12:00 Almaty" if NOON else "the press-release page") + " (10-minute bins, summed over the five decisions)")
    axes[0].set_title("G8 base-rate mentions, −1 … +3 hours (post hoc, descriptive)")
    fig.tight_layout()
    fig.savefig(out / f"g8_tenmin{SUFFIX}.png", dpi=150)
    for f in (f"g8_hours{SUFFIX}.json", f"g8_hours{SUFFIX}.png", f"g8_tenmin{SUFFIX}.png"):
        print(out / f, hashlib.sha256((out / f).read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
