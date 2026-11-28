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


def lag_sum_var(V: np.ndarray, idx: list[int], *, cov: bool = True) -> float:
    w = np.zeros(V.shape[0])
    w[idx] = 1.0
    return float(w @ V @ w) if cov else float(np.sum(np.diag(V)[idx]))


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """a shifted so that row h holds a[h - k] (k > 0: lag; k < 0: lead); NaN where undefined."""
    out = np.full(len(a), np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def fit_link(H: pd.DataFrame, x: str, y: str, rows: np.ndarray, *, news: bool, leads: bool) -> dict:
    import r_models as rm
    vx, vy = np.log1p(H[x].to_numpy()), np.log1p(H[y].to_numpy())
    cols, names = [], []
    for k in range(1, K + 1):
        cols.append(shift(vx, k)); names.append(f"x_lag{k}")
    for k in range(1, K + 1):
        cols.append(shift(vy, k)); names.append(f"y_lag{k}")
    if news:
        vn = np.log1p(H["news"].to_numpy())
        for k in range(0, K + 1):
            cols.append(shift(vn, k)); names.append(f"news_lag{k}")
    if leads:
        for k in range(1, K + 1):
            cols.append(shift(vx, -k)); names.append(f"x_lead{k}")
    how = H["how"].to_numpy()
    for v in range(1, 168):
        cols.append((how == v).astype(float)); names.append(f"how{v}")
    X = np.column_stack(cols)
    ok_rows = rows & np.all(np.isfinite(X), axis=1)
    X, Y, day, week = X[ok_rows], H[y].to_numpy()[ok_rows], H["day"].to_numpy()[ok_rows], H["week"].to_numpy()[ok_rows]
    sep = rm.separated_rows(X, Y, day)
    X, Y, day, week = X[~sep], Y[~sep], day[~sep], week[~sep]
    keep = rm.full_rank_columns(X, Y, day)
    kept = [n for n, k_ in zip(names, keep) if k_]
    fit = rm.ppml_fe(Y, X[:, keep], day)
    out = {"hours": int(ok_rows.sum()), "separated_rows_dropped": int(sep.sum()), "hours_used": fit["n_used"],
           "days_used": fit["groups_used"], "converged": fit["converged"],
           "columns_dropped_rank": [n for n, k_ in zip(names, keep) if not k_ and not n.startswith("how")],
           "hour_of_week_dummies_dropped": int(sum(1 for n, k_ in zip(names, keep) if not k_ and n.startswith("how")))}
    if not fit["converged"]:
        out["note"] = "not converged; not read"
        return out
    Vd = rm.cluster_vcov(fit, day)
    Vw = rm.cluster_vcov(fit, week)
    from scipy.stats import norm
    for tag in ("x_lag", "x_lead") if leads else ("x_lag",):
        idx = [kept.index(f"{tag}{k}") for k in range(1, K + 1) if f"{tag}{k}" in kept]
        if len(idx) < K:
            out[f"{tag}_sum"] = "a lag column was dropped: not read"
            continue
        b = float(np.sum(fit["beta"][idx]))
        se_d, se_w = np.sqrt(lag_sum_var(Vd, idx)), np.sqrt(lag_sum_var(Vw, idx))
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
    out = rb.OUTS / "g7" / f"g7_{PART}.json"
    if not SMOKE and out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in rh.SHA.items():
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    if ns.sha256(rb.NEWS) != rb.NEWS_SHA:
        raise SystemExit("news_scores: SHA-256 ≠ record")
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
    stored = json.loads(rh.STORED_E.read_text(encoding="utf-8"))
    if removed != stored["v_panel"]:
        raise SystemExit("E2 panel counts not reproduced")
    d = docs[keep].copy()
    ts = pd.to_datetime(d["date"], utc=True).dt.tz_convert("Etc/GMT-5")
    d["hour"] = ts.dt.floor("h").dt.tz_localize(None)
    hours = pd.date_range(f"{ns.WINDOW[0]} 00:00", f"{ns.WINDOW[1]} 23:00", freq="h")
    H = pd.DataFrame(index=hours)
    for lay, name in (("government", "gov"), ("blogger", "blog"), ("mass", "mass")):
        s = d[d["actor_type"] == lay].groupby("hour")["p_on_topic"].sum()
        H[name] = s.reindex(hours).fillna(0.0).to_numpy()
    news = pio.read_parquet(rb.NEWS, columns=["doc_id", "date", "local_day", "p_on_topic"])
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    nh = pd.to_datetime(news["date"], utc=True).dt.tz_convert("Etc/GMT-5").dt.floor("h").dt.tz_localize(None)
    H["news"] = news.assign(hour=nh).groupby("hour")["p_on_topic"].sum().reindex(hours).fillna(0.0).to_numpy()
    # G7a secondary: blogger posts sharing a G1 component with a government post
    mem = pio.read_parquet(rb.OUTS / "g1" / "story_membership.parquet", columns=["doc_id", "story", "host"])
    gov_st = set(mem.loc[mem["host"] == "government", "story"])
    rep = set(mem.loc[(mem["host"] == "blogger") & mem["story"].isin(gov_st), "doc_id"])
    sb = d[(d["actor_type"] == "blogger") & ~d["doc_id"].isin(rep)].groupby("hour")["p_on_topic"].sum()
    H["blog_no_reposts"] = sb.reindex(hours).fillna(0.0).to_numpy()
    H["day"] = H.index.strftime("%Y-%m-%d")
    H["week"] = H.index.strftime("%G-W%V")
    H["how"] = H.index.dayofweek * 24 + H.index.hour
    part_ok = (H["day"] <= rb.DISC_END) if PART == "discovery" else (H["day"] > rb.DISC_END)
    rows = (part_ok & ~H["day"].map(rb.excluded)).to_numpy()
    res = {"label": f"G7 hourly attention lead–lag, {PART} part; primaries G7a, G7b", "run": r12.identity(),
           "panel_removed": removed, "documents_kept": int(keep.sum()),
           "hours_in_part": int(part_ok.sum()), "hours_after_exclusions": int(rows.sum()),
           "blogger_reposts_of_government_texts": int(len(rep)),
           "series_totals": {c: float(H.loc[part_ok.to_numpy(), c].sum()) for c in ("gov", "blog", "mass", "news", "blog_no_reposts")}}
    res["G7a_government_to_bloggers"] = fit_link(H, "gov", "blog", rows, news=False, leads=False)
    res["G7a_lead_placebo"] = fit_link(H, "gov", "blog", rows, news=False, leads=True)
    res["G7b_bloggers_to_mass"] = fit_link(H, "blog", "mass", rows, news=True, leads=False)
    res["G7b_lead_placebo"] = fit_link(H, "blog", "mass", rows, news=True, leads=True)
    if PART == "discovery":
        res["G7a_secondary_without_reposts"] = fit_link(H, "gov", "blog_no_reposts", rows, news=False, leads=False)
    if SMOKE:
        print(json.dumps({"smoke": "ok", **{k: v for k, v in res.items() if k not in ("run",) and not k.startswith("G7")},
                          **{k: {a: b for a, b in v.items() if a not in ("x_lag_sum", "x_lead_sum")} for k, v in res.items() if k.startswith("G7")}}, default=str))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
