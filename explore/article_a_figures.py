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

OUTS = Path.home() / "Projects" / "diss" / "explore_outputs"
OD = OUTS / "article_A"
H3_SHA = "f87be283a1ee03f52e125145a650fbd74154e55a90262aa59e7afc87d4fcdd8d"
SUF = "_v2"                                   # v2 (2026-12-01): empirical points at log-spaced times up to 168 h; v1 files kept
DD_SHA = "2ca03a4ad4e78fca820fcc4a822b5a25fe677f1dd683d4d172cc60676d71fc7b"


def trunc_survival(name: str, par: list[float], t: np.ndarray, T: float) -> np.ndarray:
    if name == "exponential":
        F = lambda x: 1 - np.exp(-par[0] * x)                        # noqa: E731
    elif name == "power_law_lomax":
        F = lambda x: 1 - (1 + x / par[1]) ** (-par[0])              # noqa: E731
    else:
        F = lambda x: 1 - np.exp(-(x / par[1]) ** par[0])            # noqa: E731
    return (F(T) - F(t)) / F(T)


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "Times"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
    return plt


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OD / f"{name}{SUF}.{ext}", dpi=300, bbox_inches="tight")


def main() -> int:
    import h3_decay as h3
    import news_score as ns
    import r2_base_rate as br
    import run_1_2 as r12
    import run_r_block as rb
    if any((OD / f"{n}{SUF}.png").exists() for n in ("fig_decay", "fig_decision")) or (OD / f"figures_report{SUF}.json").exists():
        raise SystemExit("outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA), (OUTS / "h" / "h3_discovery.json", H3_SHA), (OUTS / "h" / "decision_days.json", DD_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    plt = style()
    rep = {"label": "article A figures (read-only)", "run": r12.identity()}
    posts, com, _ = rb.load()
    # --- fig_decay
    curve = json.loads((OUTS / "h" / "h3_discovery.json").read_text(encoding="utf-8"))["pooled_comment_time_curve"]
    c = com[(com["dh"] > 0) & (com["dh"] <= h3.T_MAX)]
    arr = c.groupby("key")["dh"].apply(lambda s: np.sort(s.to_numpy()))
    p = posts[posts["in_span"] & (posts["local_day"] <= h3.LAST) & ~posts["local_day"].between(*h3.EXCL7)].copy()
    p["n7"] = [len(arr[k]) if k in arr.index else 0 for k in zip(p["channel"], p["id"])]
    p = p[(p["n7"] >= h3.MIN_C) & (p["part"] == "discovery")]
    t = np.sort(np.concatenate([arr[k] for k in zip(p["channel"], p["id"])]))
    if len(t) != curve["n"]:
        raise SystemExit(f"{len(t)} delays, not the recorded {curve['n']}")
    n = len(t)
    xs = np.geomspace(t[0], 160, 120)
    sv = 1 - np.searchsorted(t, xs, side="right") / n                  # share of delays later than each time
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(xs[sv > 0], sv[sv > 0], linestyle="none", marker="o", markersize=2.2, markerfacecolor="none", markeredgewidth=0.5,
            color="0.2", label="empirical")
    x = np.geomspace(t[0], 160, 300)
    for name, ls, lab in (("stretched_exponential_weibull", "-", "stretched exponential"), ("power_law_lomax", "--", "power law (Lomax)"),
                          ("exponential", ":", "exponential")):
        ax.plot(x, trunc_survival(name, curve["fits"][name]["params"], x, curve["truncation_h"]), linestyle=ls, color="0.0", label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time since post (h)")
    ax.set_ylabel("Share of comments later than t")
    ax.set_ylim(1e-3, 1.05)
    ax.legend(loc="lower left", frameon=False)
    save(fig, "fig_decay")
    rep["fig_decay"] = {"delays": n, "posts": int(len(p)), "params": {k: v["params"] for k, v in curve["fits"].items()}}
    # --- fig_decision
    rec = json.loads((OUTS / "h" / "decision_days.json").read_text(encoding="utf-8"))
    dec = sorted({x["date"] for x in br.decisions()})
    if dec != rec["decision_days"]:
        raise SystemExit("decision days not reproduced")
    tl = pd.to_datetime(posts["ts"], utc=True).dt.tz_convert("Etc/GMT-5")
    P = pd.DataFrame({"layer": posts["host"].to_numpy(), "day": tl.dt.strftime("%Y-%m-%d").to_numpy(),
                      "mins": (tl.dt.hour * 60 + tl.dt.minute).to_numpy()})
    P = P[P["day"].between(*ns.WINDOW) & (P["mins"] >= 660) & (P["mins"] < 840)]
    P["bin"] = (P["mins"] - 660) // 10
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1])
    comp = [d.strftime("%Y-%m-%d") for d in days if d.dayofweek < 5 and not rb.excluded(d.strftime("%Y-%m-%d"))
            and d.strftime("%Y-%m-%d") not in dec]
    if len(comp) != rec["comparison_days"]:
        raise SystemExit("comparison days not reproduced")
    cnt = P.groupby(["layer", "day", "bin"]).size()
    means = {}
    for ly in ("blogger", "news", "government"):
        m_dec = np.array([[cnt.get((ly, d, b), 0) for b in range(18)] for d in dec], float).mean(0)
        m_cmp = np.array([[cnt.get((ly, d, b), 0) for b in range(18)] for d in comp], float).mean(0)
        if abs(m_dec[6] - rec["layers"][ly]["decision_mean"]) > 1e-9 or abs(m_cmp[6] - rec["layers"][ly]["comparison_mean"]) > 1e-9:
            raise SystemExit(f"{ly}: the 12:00–12:10 means are not the recorded ones")
        means[ly] = {"decision": m_dec.tolist(), "ordinary": m_cmp.tolist()}
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.0), sharex=True)
    xm = 660 + 10 * np.arange(18) + 5
    for ax, (ly, lab) in zip(axes, (("blogger", "Bloggers"), ("news", "News"), ("government", "Government"))):
        ax.plot(xm, means[ly]["decision"], linestyle="-", marker="s", markersize=2.5, color="0.0", label="decision days (5)")
        ax.plot(xm, means[ly]["ordinary"], linestyle="--", marker="o", markersize=2.0, markerfacecolor="none", color="0.45",
                label=f"ordinary working days ({len(comp)})")
        ax.axvline(720, color="0.0", linewidth=0.6, linestyle=":")
        ax.set_ylabel("Posts per 10 min")
        ax.text(0.01, 0.92, lab, transform=ax.transAxes, va="top", ha="left")
    axes[0].legend(loc="upper right", frameon=False)
    axes[-1].set_xticks([660, 690, 720, 750, 780, 810, 840], ["11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"])
    axes[-1].set_xlabel("Time of day, Almaty (UTC+5)")
    fig.align_ylabels(axes)
    save(fig, "fig_decision")
    rep["fig_decision"] = {"decision_days": dec, "ordinary_days": len(comp), "bins_start": "11:00", "means": means}
    rep["fig_h1"] = "skipped: per-story H1 shares are not in any output; drawing it would need new computation"
    (OD / f"figures_report{SUF}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for f in sorted(OD.glob(f"fig_*{SUF}.*")) + [OD / f"figures_report{SUF}.json"]:
        print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
