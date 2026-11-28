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

K = 6
SMOKE = "--smoke" in sys.argv
PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "discovery"


def fit_tenmin(B: pd.DataFrame, x: str, y: str, rows: np.ndarray, *, leads: bool) -> dict:
    import g7_hourly as g7
    import r_models as rm
    from scipy.stats import norm
    vx, vy = np.log1p(B[x].to_numpy()), np.log1p(B[y].to_numpy())
    cols, names = [], []
    for k in range(1, K + 1):
        cols.append(g7.shift(vx, k)); names.append(f"x_lag{k}")
    for k in range(1, K + 1):
        cols.append(g7.shift(vy, k)); names.append(f"y_lag{k}")
    if leads:
        for k in range(1, K + 1):
            cols.append(g7.shift(vx, -k)); names.append(f"x_lead{k}")
    X0 = np.column_stack(cols)
    ok = rows & np.all(np.isfinite(X0), axis=1)
    day = B["day"].to_numpy()[ok]
    D = pd.get_dummies(pd.Series(day), dtype=float).to_numpy()[:, 1:]
    dnames = [f"day{i}" for i in range(D.shape[1])]
    X = np.column_stack([X0[ok], D])
    allnames = names + dnames
    Y, g, week = B[y].to_numpy()[ok], B["mow"].to_numpy()[ok], B["week"].to_numpy()[ok]
    sep = rm.separated_rows(X, Y, g)
    X, Y, g, day, week = X[~sep], Y[~sep], g[~sep], day[~sep], week[~sep]
    keep = rm.full_rank_columns(X, Y, g)
    kept = [n for n, k_ in zip(allnames, keep) if k_]
    fit = rm.ppml_fe(Y, X[:, keep], g)
    out = {"bins": int(ok.sum()), "separated_rows_dropped": int(sep.sum()), "bins_used": fit["n_used"],
           "groups_used": fit["groups_used"], "converged": fit["converged"],
           "columns_dropped_rank": [n for n, k_ in zip(allnames, keep) if not k_ and not n.startswith("day")],
           "day_dummies_dropped": int(sum(1 for n, k_ in zip(allnames, keep) if not k_ and n.startswith("day")))}
    if not fit["converged"]:
        out["note"] = "not converged; not read"
        return out
    Vd = rm.cluster_vcov(fit, day)
    Vw = rm.cluster_vcov(fit, week)
    for tag in ("x_lag", "x_lead") if leads else ("x_lag",):
        idx = [kept.index(f"{tag}{k}") for k in range(1, K + 1) if f"{tag}{k}" in kept]
        if len(idx) < K:
            out[f"{tag}_sum"] = "a lag column was dropped: not read"
            continue
        b = float(np.sum(fit["beta"][idx]))
        se_d, se_w = np.sqrt(g7.lag_sum_var(Vd, idx)), np.sqrt(g7.lag_sum_var(Vw, idx))
        out[f"{tag}_sum"] = {"estimate": b, "se_day": float(se_d), "ci95_day": [b - 1.96 * se_d, b + 1.96 * se_d],
                             "p_day": float(2 * norm.sf(abs(b / se_d))), "se_week": float(se_w),
                             "p_week": float(2 * norm.sf(abs(b / se_w))),
                             "coefficients": {kept[i]: float(fit["beta"][i]) for i in idx}}
    return out


def main() -> int:
    import exploratory_leadlag as el
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    import run_rs_hurst as rh
    out = rb.OUTS / "g7" / f"g7c_{PART}.json"
    if not SMOKE and out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in rh.SHA.items():
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    pio, ss, ce = el.pio, el.ss, el.ce
    docs = ce.load_docs(ss.V1_SCORES, rh.SCORES, ss.COORDINATED, ss.V5_PATH)
    el.window_guard(docs)
    v5 = pio.read_parquet(ss.V5_PATH, columns=["doc_id", "source_id", "date"]).set_index("doc_id")
    docs = docs.assign(source_id=docs["doc_id"].map(v5["source_id"]).to_numpy(), date=docs["doc_id"].map(v5["date"]).to_numpy())
    is_c = (docs["source"] == "telegram_comment").to_numpy()
    cm = docs.loc[is_c, ["channel_or_portal", "source_id"]]
    cid = cm["source_id"].str.rsplit(":", n=1).str[1].astype(int)
    comments = pd.DataFrame({"channel": cm["channel_or_portal"].to_numpy(), "cid": cid.to_numpy()})
    rc, rp = el.load_raw(rh.ROOT / "data" / "raw" / "telegram", set(zip(comments["channel"], comments["cid"])))
    parent = np.full(len(docs), None, dtype=object)
    parent[is_c] = el.parent_layers(comments, rc, rp)
    keep, removed = el.v_mask(docs, parent, el.channel_spans(docs))
    if removed != json.loads(rh.STORED_E.read_text(encoding="utf-8"))["v_panel"]:
        raise SystemExit("E2 panel counts not reproduced")
    d = docs[keep & docs["actor_type"].isin(["government", "blogger"]).to_numpy()].copy()
    d["bin"] = pd.to_datetime(d["date"], utc=True).dt.tz_convert("Etc/GMT-5").dt.floor("10min").dt.tz_localize(None)
    bins = pd.date_range(f"{ns.WINDOW[0]} 00:00", f"{ns.WINDOW[1]} 23:50", freq="10min")
    B = pd.DataFrame(index=bins)
    for lay, name in (("government", "gov"), ("blogger", "blog")):
        B[name] = d[d["actor_type"] == lay].groupby("bin")["p_on_topic"].sum().reindex(bins).fillna(0.0).to_numpy()
    mem = pio.read_parquet(rb.OUTS / "g1" / "story_membership.parquet", columns=["doc_id", "story", "host"])
    gov_st = set(mem.loc[mem["host"] == "government", "story"])
    rep = set(mem.loc[(mem["host"] == "blogger") & mem["story"].isin(gov_st), "doc_id"])
    B["blog_no_reposts"] = d[(d["actor_type"] == "blogger") & ~d["doc_id"].isin(rep)].groupby("bin")["p_on_topic"].sum() \
        .reindex(bins).fillna(0.0).to_numpy()
    B["day"] = B.index.strftime("%Y-%m-%d")
    B["week"] = B.index.strftime("%G-W%V")
    B["mow"] = B.index.dayofweek * 144 + B.index.hour * 6 + B.index.minute // 10
    part_ok = (B["day"] <= rb.DISC_END) if PART == "discovery" else (B["day"] > rb.DISC_END)
    rows = (part_ok & ~B["day"].map(rb.excluded)).to_numpy()
    res = {"label": f"G7c government → bloggers in 10-minute bins, {PART} part; primary (added after G7 was seen)",
           "run": r12.identity(), "bins_in_part": int(part_ok.sum()), "bins_after_exclusions": int(rows.sum()),
           "blogger_reposts_of_government_texts": int(len(rep)),
           "series_totals": {c: float(B.loc[part_ok.to_numpy(), c].sum()) for c in ("gov", "blog", "blog_no_reposts")}}
    res["G7c_government_to_bloggers"] = fit_tenmin(B, "gov", "blog", rows, leads=False)
    res["G7c_lead_placebo"] = fit_tenmin(B, "gov", "blog", rows, leads=True)
    if PART == "discovery":
        res["G7c_secondary_without_reposts"] = fit_tenmin(B, "gov", "blog_no_reposts", rows, leads=False)
    if SMOKE:
        print(json.dumps({"smoke": "ok", **{k: v for k, v in res.items() if not k.startswith("G7c") and k != "run"},
                          **{k: {a: b for a, b in v.items() if a not in ("x_lag_sum", "x_lead_sum")} for k, v in res.items() if k.startswith("G7c")}}, default=str))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
