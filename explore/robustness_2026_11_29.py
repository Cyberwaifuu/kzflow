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

TOL = 1e-8


def sum_basis(X: np.ndarray, idx: list[int], *, first: bool = True) -> np.ndarray:
    """Columns idx[1:] replaced by their difference from idx[0]: the coefficient of idx[0] is then Σ β_idx."""
    X2 = np.array(X, dtype=float, copy=True)
    if first:
        for j in idx[1:]:
            X2[:, j] = X[:, j] - X[:, idx[0]]
    return X2


def ols_cluster_scores(y, x, Z, g, cluster, *, residualise_x: bool = True) -> pd.Series:
    """FE OLS score of b at b = 0, per cluster: resid(x) * resid(y), both demeaned within g and residualised on Z."""
    import pc_pairs as pp
    Zt = pp.demean(np.asarray(Z, dtype=float).reshape(len(y), -1), g)
    Q, _ = np.linalg.qr(Zt)

    def resid(v):
        v = pp.demean(v, g)
        return v - Q @ (Q.T @ v)
    xr = resid(x) if residualise_x else pp.demean(x, g)
    return pd.Series(xr * resid(y)).groupby(np.asarray(cluster)).sum()


def share(ec: pd.Series) -> dict:
    q = ec ** 2
    top = q.sort_values(ascending=False)
    return {"clusters": int(len(ec)), "largest_cluster": str(top.index[0]), "largest_share": float(top.iloc[0] / q.sum()),
            "second_cluster": str(top.index[1]) if len(top) > 1 else None,
            "second_share": float(top.iloc[1] / q.sum()) if len(top) > 1 else None}


def guard(name: str, got: float, rec: float) -> None:
    if abs(got - rec) > TOL * max(1.0, abs(rec)):
        raise SystemExit(f"{name}: estimate {got} ≠ recorded {rec}")


def cxd(d, X, names, y, g, cl, coef, rm):
    """Separation and rank rules as fit_coef; returns the filtered design, the fit and the tested column."""
    sep = rm.separated_rows(X, y, g)
    X, y, g, cl = X[~sep], y[~sep], g[~sep], cl[~sep]
    ok = rm.full_rank_columns(X, y, g)
    X, kept = X[:, ok], [n for n, k in zip(names, ok) if k]
    f = rm.ppml_fe(y, X, g)
    return X, y, g, cl, f, kept.index(coef)


def ppml_row(label, method, cluster_var, X, y, g, cl, k, rec, rm, *, basis=None) -> dict:
    f = rm.ppml_fe(y, X, g)
    est = float(f["beta"][k]) if basis is None else float(np.sum(f["beta"][basis]))
    guard(label, est, rec)
    Xs = X if basis is None else sum_basis(X, basis)
    kk = k if basis is None else basis[0]
    if basis is not None:
        guard(f"{label} (sum basis)", float(rm.ppml_fe(y, Xs, g)["beta"][kk]), rec)
    return {"method": method, "cluster_variable": cluster_var, "estimate": est, **share(rm.cluster_scores(y, Xs, g, cl, kk))}


def main() -> int:
    import news_score as ns
    import r_block_followup as fu
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    O = rb.OUTS
    out = O / "robustness_2026-11-29" / "robustness.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (rb.PAIRS, rb.PAIRS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    J = lambda p: json.loads((O / p).read_text(encoding="utf-8"))   # noqa: E731
    res = {"label": "robustness table of 2026-11-29; secondary, outside BH, no label changes", "run": r12.identity(),
           "note": "share = largest cluster's share of the sum of squares of the per-cluster efficient scores at the null"}
    T = {}
    WCS = "wild cluster score bootstrap (Webb, B 9,999, seed 20261128)"
    posts, com, _ = rb.load()
    sample, _ = rb.r1_sample(posts)
    # ---- F1
    on = sample[(sample["part"] == "discovery") & sample["on_topic"]]
    X, names = rb.design(on)
    X, y, g, cl, f, k = cxd(on, X, names, on["y24"].to_numpy(float), on["chday"].to_numpy(), on["channel"].to_numpy(), "neg", rm)
    T["F1|discovery"] = ppml_row("F1", WCS, "channel", X, y, g, cl, k, J("r_block/discovery/r1_r3.json")["F1_and_R3_cxd"]["coef"]["neg"]["estimate"], rm)
    print("F1", T["F1|discovery"], flush=True)
    # ---- G5
    import g5_discussion as g5
    p5, _ = g5.sample(posts, com, rb, rm)
    d5 = p5[p5["part"] == "discovery"]
    X, names = rb.design(d5)
    X, y, g, cl, f, k = cxd(d5, X, names, d5["p90h"].to_numpy(float), d5["chday"].to_numpy(), d5["channel"].to_numpy(), "neg", rm)
    T["G5|discovery"] = ppml_row("G5", WCS, "channel", X, y, g, cl, k, J("g5/g5_discovery.json")["G5_main"]["coef"]["neg"]["estimate"], rm)
    print("G5", T["G5|discovery"], flush=True)
    # ---- G9 (+ item 2)
    import g9_economic as g9
    loo = {}
    for part, rec in (("discovery", "g9/g9_discovery.json"), ("check", "g9/g9_check_v2.json")):
        d9 = sample[sample["part"] == part]
        X, names = g9.design_g9(d9, rb)
        X, y, g, cl, f, k = cxd(d9, X, names, d9["y24"].to_numpy(float), d9["chday"].to_numpy(), d9["channel"].to_numpy(), "on_topic", rm)
        T[f"G9|{part}"] = ppml_row("G9", WCS, "channel", X, y, g, cl, k, J(rec)["G9_main"]["coef"]["on_topic"]["estimate"], rm)
        print("G9", part, T[f"G9|{part}"], flush=True)
        loo[part] = {}
        for ch in sorted(d9["channel"].unique()):
            s = d9[d9["channel"] != ch]
            Xs, ns_ = g9.design_g9(s, rb)
            Xs, ys, gs, cs, fs, ks = cxd(s, Xs, ns_, s["y24"].to_numpy(float), s["chday"].to_numpy(), s["channel"].to_numpy(), "on_topic", rm)
            loo[part][ch] = {"posts_dropped": int((d9["channel"] == ch).sum()), "converged": fs["converged"],
                             "rate_ratio": float(np.exp(fs["beta"][ks])) if fs["converged"] else None}
    res["item2_G9_leave_one_channel_out"] = loo
    # ---- F2 (+ item 3)
    d = rb.f2_table(posts)
    rec_d = J("r_block/discovery/f2.json")
    rec_c = J("r_block/check/f2_check.json")
    newsroom = {}
    for part, rec in (("discovery", rec_d["F2_pooled"]["estimate"]), ("check", rec_c["F2_check"]["coef"]["kz"]["estimate"])):
        sub = d[(d["part"] == part) & d["newsroom"].isin(["atameken", "zakon"])]
        X, names = fu.f2_design(sub, False)
        X, y, g, cl, f, k = cxd(sub, X, names, sub["y24"].to_numpy(float), sub["pair"].to_numpy(), sub["week_kz"].to_numpy(), "kz", rm)
        T[f"F2|{part}"] = ppml_row("F2", "week bootstrap (all pairs of a drawn week together; null-centred p; B 9,999, seed 20261202)",
                                   "week of the Kazakh post", X, y, g, cl, k, rec, rm)
        print("F2", part, T[f"F2|{part}"], flush=True)
        newsroom[part] = {}
        for n in ("atameken", "zakon", "ulys"):
            s = d[(d["part"] == part) & (d["newsroom"] == n)]
            if s.empty:
                newsroom[part][n] = {"pairs": 0, "note": f"no {n} pairs in the {part} part"}
                continue
            if part == "discovery":
                r = rec_d["per_newsroom"][n]
                Xs, ns_ = fu.f2_design(s, False)
                *_, fs, ks = cxd(s, Xs, ns_, s["y24"].to_numpy(float), s["pair"].to_numpy(), s["week_kz"].to_numpy(), "kz", rm)
                guard(f"F2|{n}|discovery", float(fs["beta"][ks]), r["estimate"])
                newsroom[part][n] = {"source": "recorded (r_block/discovery/f2.json)", **{a: r[a] for a in ("pairs", "pairs_used_y_gt_0", "weeks", "estimate", "ci95", "p")}}
            elif n == "ulys":
                r = rec_d["secondaries"]["ulys_check_part_only"]
                newsroom[part][n] = {"source": "recorded (f2.json secondaries.ulys_check_part_only)", "note": "not interpretable: 1 pair with comments, every control dropped",
                                     **{a: r[a] for a in ("pairs", "pairs_used_y_gt_0", "weeks", "rank", "estimate", "B_ok")}}
            else:
                r = fu.f2_fit(s, s["y24"].to_numpy(float), False, ("kz",), f"F2|{n}|check")
                newsroom[part][n] = {"source": "fitted now (F2 code path)", "pairs": r["pairs"], "pairs_used": r.get("pairs_used"),
                                     "weeks": r.get("weeks"), **(r["coef"]["kz"] if isinstance(r["coef"]["kz"], dict) else {"estimate": r["coef"]["kz"]})}
            print("F2", part, n, newsroom[part][n], flush=True)
    res["item3_F2_per_newsroom"] = newsroom
    res["item3_F2_p_note"] = ("p = share of week-bootstrap draws with |β* − β| ≥ |β| (null-centred), B 9,999; weeks are resampled with all "
                              "their pairs, so the two newsrooms enter every draw together and are not clusters (two newsrooms cannot "
                              "be clusters); the pooled kz coefficient is one common effect, and the spread between newsrooms "
                              "enters the p only through week-to-week variation; p = 0 means no draw out of 9,999 (p < 1/9,999)")
    # ---- F3
    import pc_pairs as pp
    import run_1_2 as r12m
    c, _ = r12m.pairs_table(posts, com)
    for part, rec in (("discovery", J("1_2/discovery/f3_main.json")["F3"]["b"]), ("check", J("r_block/check/f3_check.json")["F3_check"]["b"])):
        s = c[(c["part"] == part) & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR)]
        X, names = r12m.design(s)
        keep = rm.full_rank_columns(X, np.ones(len(s)), s["cell"].to_numpy())
        X = X[:, keep]
        b = float(pp.fe_ols(s["S_c"].to_numpy(float), X, s["cell"].to_numpy())["beta"][0])
        guard(f"F3|{part}", b, rec)
        args = (s["S_c"].to_numpy(float), X[:, 0], X[:, 1:], s["cell"].to_numpy())
        T[f"F3|{part}"] = {"method": "block permutation of post tone among the posts of a channel × post-day cell (B 1,000, seed 20261126; "
                                     "smallest attainable p = 1/1,001); SE clustered by post", "cluster_variable": "permutation block = channel × post-day cell",
                           "estimate": b, **share(ols_cluster_scores(*args, s["cell"].to_numpy())),
                           "by_post": share(ols_cluster_scores(*args, s["post"].to_numpy())),
                           "by_channel": share(ols_cluster_scores(*args, s["channel"].to_numpy()))}
        print("F3", part, T[f"F3|{part}"], flush=True)
    del c
    # ---- G3
    import g3_fx as g3
    man = list(csv.DictReader((g3.OUT / "raw_manifest_v2.csv").open(encoding="utf-8")))
    rates = {}
    for r in man:
        fx = g3.OUT / "raw" / f"rates_{r['date']}.xml"
        if hashlib.sha256(fx.read_bytes()).hexdigest() != r["sha256"]:
            raise SystemExit(f"{fx.name}: SHA-256 ≠ manifest")
        rates[r["date"]] = g3.usd_rate(fx.read_text(encoding="utf-8"))
    R = pd.Series(rates).sort_index()
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1]).strftime("%Y-%m-%d")
    a = np.log(R).diff().reindex(days).abs()
    move = (a >= float(a.quantile(1 - g3.TOP))).astype(float)
    host = posts.set_index("source_id")["host"]
    cn = com[(com["channel"] + ":" + com["parent_post_id"].astype(str)).map(host) == "news"]
    vol = cn.groupby("local_day").size().reindex(days).fillna(0.0)
    vol[[rb.excluded(x) for x in days]] = np.nan
    vol.index, move.index = pd.Index(days), pd.Index(days)
    dow = pd.to_datetime(pd.Series(days)).dt.dayofweek.to_numpy()
    rec3 = J("g3/g3_result.json")["primary_lags_0_3"]
    guard("G3 (g3_fx.fit)", g3.fit(vol, move, range(0, 4), dow)["sum"], rec3["sum"])
    Xd = pd.concat([pd.DataFrame({f"m{k}": move.shift(k) for k in range(4)}),
                    pd.get_dummies(dow, prefix="dow", drop_first=True, dtype=float).set_index(vol.index)], axis=1)
    okr = Xd.notna().all(1) & vol.notna()
    X, y = Xd[okr].to_numpy(float), vol[okr].to_numpy(float)
    g = np.zeros(len(y), dtype=int)
    T["G3|whole window"] = {**ppml_row("G3", WCS, "", X, y, g, np.asarray(vol[okr].index), 0, rec3["sum"], rm, basis=[0, 1, 2, 3]),
                            "method": "PPML, Newey–West (Bartlett, bandwidth 7), normal p", "cluster_variable": "none (daily series); unit = day"}
    print("G3", T["G3|whole window"], flush=True)
    import g7_hourly as g7
    import g7c_tenmin as g7c
    cap = {}
    g7.SMOKE = g7c.SMOKE = True
    orig_link, orig_ten = g7.fit_link, g7c.fit_tenmin
    g7.fit_link = lambda H, x, y_, rows, *, news, leads: cap.setdefault(("g7", x, y_, news, leads), (H, rows)) and {}
    g7c.fit_tenmin = lambda B, x, y_, rows, *, leads: cap.setdefault(("g7c", x, y_, leads), (B, rows)) and {}
    g7.main()
    g7c.main()
    g7.fit_link, g7c.fit_tenmin = orig_link, orig_ten
    rec7, rec7c = J("g7/g7_discovery.json"), J("g7/g7c_discovery.json")
    for lab, (H, rows), news, rec in (("G7a", cap[("g7", "gov", "blog", False, False)], False, rec7["G7a_government_to_bloggers"]["x_lag_sum"]["estimate"]),
                                      ("G7b", cap[("g7", "blog", "mass", True, False)], True, rec7["G7b_bloggers_to_mass"]["x_lag_sum"]["estimate"])):
        x_, y_ = ("gov", "blog") if lab == "G7a" else ("blog", "mass")
        vx, vy = np.log1p(H[x_].to_numpy()), np.log1p(H[y_].to_numpy())
        cols = [g7.shift(vx, k) for k in range(1, 7)] + [g7.shift(vy, k) for k in range(1, 7)]
        if news:
            vn = np.log1p(H["news"].to_numpy())
            cols += [g7.shift(vn, k) for k in range(0, 7)]
        how = H["how"].to_numpy()
        cols += [(how == v).astype(float) for v in range(1, 168)]
        X = np.column_stack(cols)
        okr = rows & np.all(np.isfinite(X), axis=1)
        X, y, day = X[okr], H[y_].to_numpy()[okr], H["day"].to_numpy()[okr]
        sep = rm.separated_rows(X, y, day)
        X, y, day = X[~sep], y[~sep], day[~sep]
        keep = rm.full_rank_columns(X, y, day)
        if not keep[:6].all():
            raise SystemExit(f"{lab}: a lag column was dropped")
        X = X[:, keep]
        T[f"{lab}|discovery"] = ppml_row(lab, "PPML, CR1 by day, normal p", "day", X, y, day, day, 0, rec, rm, basis=list(range(6)))
        print(lab, T[f"{lab}|discovery"], flush=True)
    B, rows = cap[("g7c", "gov", "blog", False)]
    vx, vy = np.log1p(B["gov"].to_numpy()), np.log1p(B["blog"].to_numpy())
    X0 = np.column_stack([g7.shift(vx, k) for k in range(1, 7)] + [g7.shift(vy, k) for k in range(1, 7)])
    okr = rows & np.all(np.isfinite(X0), axis=1)
    day = B["day"].to_numpy()[okr]
    X = np.column_stack([X0[okr], pd.get_dummies(pd.Series(day), dtype=float).to_numpy()[:, 1:]])
    y, g = B["blog"].to_numpy()[okr], B["mow"].to_numpy()[okr]
    sep = rm.separated_rows(X, y, g)
    X, y, g, day = X[~sep], y[~sep], g[~sep], day[~sep]
    keep = rm.full_rank_columns(X, y, g)
    if not keep[:6].all():
        raise SystemExit("G7c: a lag column was dropped")
    X = X[:, keep]
    T["G7c|discovery"] = ppml_row("G7c", "PPML, CR1 by day, normal p", "day", X, y, g, day, 0,
                                  rec7c["G7c_government_to_bloggers"]["x_lag_sum"]["estimate"], rm, basis=list(range(6)))
    print("G7c", T["G7c|discovery"], flush=True)
    # ---- G10 (recorded)
    pg = O / "g10" / "g10_pgrid.json"
    if hashlib.sha256(pg.read_bytes()).hexdigest() != "21340c9b55abbf47266da951e3b5beeb9fa714a58a9210e2e4c1bbb5da86f0a8":
        raise SystemExit("g10_pgrid.json: SHA-256 ≠ record")
    G = json.loads(pg.read_text(encoding="utf-8"))
    top = G["score_at_beta0_0"]["top_clusters_share_of_sum_of_squares"]
    (c1, s1), (c2, s2) = list(top.items())[:2]
    T["G10|discovery"] = {"method": WCS, "cluster_variable": "first post's channel", "estimate": G["estimate"], "clusters": G["clusters"],
                          "largest_cluster": c1, "largest_share": s1, "second_cluster": c2, "second_share": s2, "source": "recorded (g10_pgrid.json)"}
    res["item1_table"] = T
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
