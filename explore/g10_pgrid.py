# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GRID = [round(x, 3) for x in np.arange(-0.40, 0.901, 0.05)]


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import g10_paraphrase as g10
    import g1_breadth as g1
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    od = rb.OUTS / "g10"
    out = od / "g10_pgrid.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    sha = {rb.OUTS / "g1" / "story_membership.parquet": "4a7ba07bd0eca3c49ed59cc886128ae5e9020ebcd0fc4c7469483b6e3d7709a7",
           od / "links.parquet": "53fbd837d4f142a7019e2f6e159dfd663f9b3dea2c87669da91f53b3667f7fc6",
           od / "g10_discovery.json": "158ea327ca0250d9bc2c2e1bedec5b58fc4d1e27b44c83de82964eb38f2ce428"}
    for f, h in sha.items():
        if hashlib.sha256(f.read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f.name}: SHA-256 ≠ record")
    rec = json.loads((od / "g10_discovery.json").read_text(encoding="utf-8"))["G10_main"]
    mem = rb.pio.read_parquet(rb.OUTS / "g1" / "story_membership.parquet")
    mem["ts"] = pd.to_datetime(mem["ts"], utc=True)
    mem = mem.sort_values("ts").reset_index(drop=True)
    links = rb.pio.read_parquet(od / "links.parquet")
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    pairs = list(zip(pos[links["doc_a"]].to_numpy(), pos[links["doc_b"]].to_numpy()))
    copy_comp = pd.factorize(mem["story"])[0]
    by_copy = pd.Series(np.arange(len(mem))).groupby(copy_comp).first()
    comp = g10.components(len(mem), pairs + [(i, int(by_copy[copy_comp[i]])) for i in range(len(mem))])
    mem["story2"] = comp
    rows = []
    for s, g in mem.groupby("story2"):
        t0 = g["ts"].min()
        first = g[g["ts"] == t0]
        rows.append({"breadth": g1.breadth(g), "first_layer": g1.first_layer(g), "day": first["local_day"].iloc[0],
                     "first_channel": sorted(first["channel"])[0]})
    C = pd.DataFrame(rows)
    C["gov_first"] = C["first_layer"].str.split("+").map(lambda x: "government" in x).astype(float)
    D = C[[rb.part(d) == "discovery" for d in C["day"]]]
    X = D[["gov_first"]].to_numpy(float)
    y, g, cl = D["breadth"].to_numpy(float), D["day"].to_numpy(), D["first_channel"].to_numpy()
    sep = rm.separated_rows(X, y, g)
    X, y, g, cl = X[~sep], y[~sep], g[~sep], cl[~sep]
    f = rm.ppml_fe(y, X, g)
    b = float(f["beta"][0])
    p0 = rm.score_boot_p(y, X, g, cl, 0, B=rb.B_SCORE, seed=rb.SEED_SCORE)["p"]
    if abs(b - rec["estimate"]) > 1e-9 or p0 != rec["p"]:
        raise SystemExit(f"G10 not reproduced: b {b} vs {rec['estimate']}, p {p0} vs {rec['p']}")
    grid = {}
    for b0 in GRID:
        r = rm.score_boot_p(y, X, g, cl, 0, B=rb.B_SCORE, seed=rb.SEED_SCORE, null=b0)
        grid[str(b0)] = {"rate_ratio": float(np.exp(b0)), "p": r["p"], "T": r["T"], "restricted_converged": r["restricted_converged"]}
    # per-cluster efficient scores at β0 = 0 (single regressor: x (y - μ) of the FE-only fit), summed by cluster
    r0 = rm.ppml_fe(y, X[:, :0], g)
    e = X[r0["keep"], 0] * (r0["y"] - r0["mu"])
    clu = pd.Series(e).groupby(np.asarray(cl)[r0["keep"]]).sum().sort_values(key=np.abs, ascending=False)
    share = (clu ** 2) / (clu ** 2).sum()
    res = {"label": "G10 p-value function of the recorded wild cluster score test (explanation, no new statistic)", "run": r12.identity(),
           "estimate": b, "rate_ratio": float(np.exp(b)), "p_at_rate_ratio_1": p0, "clusters": int(len(clu)), "grid": grid,
           "score_at_beta0_0": {"sum": float(clu.sum()), "T": float(clu.sum() ** 2 / (clu ** 2).sum()),
                                "top_clusters_share_of_sum_of_squares": {str(k): float(v) for k, v in share.head(5).items()},
                                "top_cluster_scores": {str(k): float(v) for k, v in clu.head(5).items()}}}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
