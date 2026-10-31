# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: шум измерения дневных рядов (не тест - долгий прогон; части проверены в
tests/test_sentiment_estimate.py, группа E13). Реальные ряды не оцениваются: из данных берутся
только дневные n_t = Σ p_on_topic по слоям (файл v0) и дисперсия меток σ²_слоя (on-topic gold + recall).
Өлшеу шуы: Монте-Карло торы; нақты қатарлар бағаланбайды.
  venv\\Scripts\\python tests\\_noise_mc.py            полная сетка, 300 повторений
  venv\\Scripts\\python tests\\_noise_mc.py --smoke    5 повторений, сводка ..._smoke.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import parquet_io as pio  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc"
SCORED = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored.parquet"
SEED0 = 8000
T = 274
N_SCALES = (1.0, 0.7)
TRUE = {"b1": 0.25, "own": 0.0}            # β2 - из ячейки


def inputs() -> dict:
    """n_t по слоям и дням (Σ p_on_topic v0) и σ² меток по слоям; сводка для отчёта."""
    import relevance_cv as rcv
    d = pio.read_parquet(SCORED, columns=["actor_type", "local_day", "p_on_topic"])
    days = pd.date_range("2025-12-01", "2026-08-31", freq="D")
    d["local_day"] = pd.to_datetime(d["local_day"])
    if len(days) != T or not d["local_day"].isin(days).all():
        raise RuntimeError("окно не 274 дня или документы вне окна")
    n, info = {}, {}
    for lay in ("government", "blogger", "mass"):
        g = d[d["actor_type"] == lay].groupby("local_day")["p_on_topic"].agg(["sum", lambda p: float((p ** 2).sum())])
        g = g.reindex(days, fill_value=0.0)
        n[lay] = g["sum"].to_numpy()
        kish = np.divide(g["sum"] ** 2, g.iloc[:, 1], out=np.zeros(T), where=g.iloc[:, 1].to_numpy() > 0)
        info[lay] = {"docs": int((d["actor_type"] == lay).sum()), "sum_p": float(n[lay].sum()),
                     "zero_days": int((n[lay] == 0).sum()), "below_5": int((n[lay] < 5).sum()),
                     "below_10": int((n[lay] < 10).sum()), "median": float(np.median(n[lay])),
                     "mean_inv_n": float(np.mean(1 / n[lay][n[lay] > 0])),
                     "kish_over_sum_p_median": float(np.median(kish[n[lay] > 0] / n[lay][n[lay] > 0]))}
    u = rcv.labelled_units()
    on = u[u["on_topic"]].drop_duplicates("doc_id")
    sigma2 = {lay: float(g["label_sentiment"].astype(float).var(ddof=1)) for lay, g in on.groupby("layer")}
    labels = {"documents": len(on), "by_layer": on["layer"].value_counts().to_dict(),
              "pooled_var": float(on["label_sentiment"].astype(float).var(ddof=1))}
    return {"n": n, "sigma2": sigma2, "n_info": info, "labels": labels}


def cells() -> list[tuple]:
    out = []
    for ns in N_SCALES:
        for beta in (0.0, 0.05, 0.20):
            for rho in (0.0, 0.3):
                for m in (1.0, 16.0):
                    out.append((ns, beta, rho, m))
        for m in (4.0, 64.0):
            out.append((ns, 0.20, 0.0, m))
    out.append((1.0, 0.20, 0.0, 0.0))
    return out


def run(reps: int, out: Path) -> dict:
    import relevance_v0 as rv
    import test_sentiment_estimate as t

    identity = rv.run_identity()
    t0 = time.time()
    inp = inputs()
    K = t.LAG_RANGE
    rows_lost = {f"n_scale {ns}, n_min {nm}": int((T - K) - t.min_n_rows({k: v * ns for k, v in inp["n"].items()},
                                                                          K, nm).sum())
                 for ns in N_SCALES for nm in (5, 10)}
    results, timing = {}, {}
    for ns, beta, rho, m in cells():
        key = f"n{ns}_beta{beta}_rho{rho}_m{m}"
        c0 = time.time()
        n = {k: v * ns for k, v in inp["n"].items()}
        est, rej_g, rej_g1, swf, rel, kept = {}, {}, {}, [], [], []
        for s in range(SEED0, SEED0 + reps):
            true = t.dgp(s, T, beta_blog=beta, rho=rho)
            obs = t.observe(true, n, inp["sigma2"], np.random.default_rng([s, 1]), m)
            r = t.noise_procedures(obs, n, np.random.default_rng(s).standard_normal((5000, K)))
            for e, v in r["est"].items():
                for c, x in v.items():
                    est.setdefault(e, {}).setdefault(c, []).append(x)
            for tag, v in r["g"].items():
                rej_g[tag] = rej_g.get(tag, 0) + v
                rej_g1[tag] = rej_g1.get(tag, 0) + r["g1"][tag]
            swf.append(r["sw_f"])
            kept.append(r["rows_kept"])
            rel.append({lay: float(np.var(true[col]) / (np.var(true[col]) + m * inp["sigma2"][lay] * np.mean(1 / n[lay])))
                        for lay, col in t.LAYER_SERIES.items()})
        truth = {"b1": TRUE["b1"], "b2": beta, "own": TRUE["own"]}
        # Точно идентифицированная 2SLS не имеет конечных моментов: для IV читать медиану и квартили.
        summ = {e: {c: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)),
                        "median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)),
                        "q75": float(np.quantile(x, 0.75)),
                        **({"bias": float(np.mean(x) - truth[c]), "median_bias": float(np.median(x) - truth[c]),
                            "rel_median_bias": float((np.median(x) - truth[c]) / truth[c]) if truth[c] else None}
                           if c in truth else {})}
                    for c, x in v.items()} for e, v in est.items()}
        F = np.array(swf)                                  # reps x 21: S_mass L1..7, S_gov L1..7, S_blog L1..7
        fs = ("not applicable: m = 0, instruments equal the regressors" if m == 0 else
              {lay: {"median_by_lag": np.median(F[:, i * K:(i + 1) * K], axis=0).round(2).tolist(),
                     "share_below_10": float((F[:, i * K:(i + 1) * K] < 10).mean())}
               for i, lay in enumerate(("S_mass", "S_gov", "S_blog"))})
        results[key] = {"n_scale": ns, "beta2": beta, "rho": rho, "m": m, "replications": reps,
                        "reliability": {lay: float(np.mean([r_[lay] for r_ in rel])) for lay in t.LAYER_SERIES},
                        "estimates": summ, "reject_g": {k: v / reps for k, v in rej_g.items()},
                        "reject_g1": {k: v / reps for k, v in rej_g1.items()},
                        "first_stage_sw_f": fs, "rows_kept_min_n": int(np.min(kept))}
        timing[key] = round(time.time() - c0, 1)
        print(f"{key}: {timing[key]} с; rel {results[key]['reliability']}", flush=True)
    summary = {"run_identity": identity, "seeds": [SEED0, SEED0 + reps - 1], "T": T, "lag_range": K,
               "n_min": t.N_MIN, "inputs": {"sigma2": inp["sigma2"], "labels": inp["labels"], "n": inp["n_info"]},
               "rows_lost_min_n": rows_lost, "sanity": {"cells": len(results), "replications_per_cell": reps},
               "cells": results, "seconds_per_cell": timing, "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--smoke", action="store_true", help="5 повторений, отдельная сводка")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    reps = 5 if a.smoke else a.reps
    out = a.out or OUT_DIR / ("noise_grid_smoke.json" if a.smoke else "noise_grid.json")
    s = run(reps, out)
    print(f"Сводка: {out} ({s['seconds_total']} с)")
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
