# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import integrity_manifest as im  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import stage_done as sd  # noqa: E402

LB_SPECS = ((7, 0), (14, 0), (14, 7))      # (лаг, model_df), запись 2026-11-05 до вычисления
LB_LEVEL = sc.ALPHA
STORED = ("C7_P1", "se_C7_P1", "C7_P2", "se_C7_P2", "P1_p", "P2_p", "D_p", "p_chain")
LB_NOTE = ("Ljung–Box at lags 7 and 14 (model_df 0; at 14 also 7) on the residuals of the P1 and P2 equations; the flag is raised if any rejects "
           "at 0.05; a flag is attached to the result and does not change the test (a09bfe6, item 2; rules of 2026-11-05)")


def reproduce(stored: dict, res: dict) -> list[str]:
    """Сохранённые поля решения против пересчёта run_chain: точное равенство."""
    out = []
    for k in STORED:
        if stored.get(k) != res.get(k):
            out.append(k)
    for p in ("P1", "P2"):
        stored_bg = stored["breusch_godfrey"][p]
        if stored_bg != res["breusch_godfrey"][p]:
            out.append(f"breusch_godfrey {p}")
    return out


def equation_fits(series: dict, exog=None, K: int = sc.LAG_RANGE) -> dict:
    """Уравнения P1 (S_blog) и P2 (S_mass) основной регрессии: тот же дизайн, что sentiment_chain.breusch_godfrey."""
    import statsmodels.api as sm
    E = sc._empty_exog(series, exog)
    X, _ = sc.lagged(series, K)
    X = np.column_stack([X, E[K:]])
    return {p: sm.OLS(np.asarray(series[name][K:], dtype=float), X).fit() for p, name in (("P1", "S_blog"), ("P2", "S_mass"))}


def lb_flag(rows: list[dict]) -> bool:
    return any(r["reject"] for r in rows)


def ljung_box(fits: dict) -> dict:
    out: dict = {}
    for p in ("P1", "P2"):
        e = np.asarray(fits[p].resid, dtype=float)
        rows = []
        for lag, mdf in LB_SPECS:
            r = acorr_ljungbox(e, lags=[lag], model_df=mdf)
            pv = float(r["lb_pvalue"].iloc[0])
            rows.append({"lag": lag, "model_df": mdf, "stat": float(r["lb_stat"].iloc[0]), "p": pv, "reject": bool(pv < LB_LEVEL)})
        out[p] = {"rows": rows, "flag": lb_flag(rows)}
    out.update({"flag": bool(out["P1"]["flag"] or out["P2"]["flag"]), "level": LB_LEVEL, "note": LB_NOTE})
    return out


def holm_adjusted(ps: dict) -> dict:
    """Ступенчатая поправка Holm: (m - i)*p по возрастанию p, максимум с предыдущим, не больше 1."""
    m, run, out = len(ps), 0.0, {}
    for i, k in enumerate(sorted(ps, key=lambda x: ps[x])):
        p = ps[k]
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def c7_tests(res: dict) -> dict:
    """Пункт 12: t на C7 с HC3 по P1 и P2, двусторонний нормальный p (как в сетке); цепочка - IUT; Holm по трём на 0.05."""
    out: dict = {}
    for p in ("P1", "P2"):
        t = res[f"C7_{p}"] / res[f"se_C7_{p}"]
        out[p] = {"C7": res[f"C7_{p}"], "se": res[f"se_C7_{p}"], "t": t, "p": float(2 * stats.norm.sf(abs(t)))}
    p1, p2 = out["P1"]["p"], out["P2"]["p"]
    ps = {"P1": p1, "P2": p2, "chain": max(p1, p2)}
    out["chain"] = {"p": ps["chain"]}
    rej, adj = sc.holm(ps, sc.ALPHA), holm_adjusted(ps)
    for k in ps:
        out[k].update({"holm": bool(rej[k]), "holm_p": adj[k]})
    return out


def descriptive(series: dict, fits: dict) -> dict:
    return {"series_sd": {c: float(np.std(np.asarray(series[c], dtype=float), ddof=1)) for c in sc.SERIES_ORDER},
            "residual_sd": {p: float(np.sqrt(fits[p].scale)) for p in ("P1", "P2")},
            "note": "post hoc, descriptive, no decision; observed S scale; SD with ddof = 1, residual SD = sqrt(SSR / df)"}


def run(series_dir: Path, chain_json: Path, out: Path) -> dict:
    import relevance_v0 as rv
    stored_all = json.loads(Path(chain_json).read_text(encoding="utf-8"))
    stored = stored_all[sc.DECISION]
    path = Path(series_dir) / f"{sc.DECISION}.parquet"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = sc.read_series(path)
    res = sc.run_chain(frame, boot=True)
    mism = reproduce(stored, res)
    if sha != stored_all["inputs"][sc.DECISION]["sha256"]:
        mism.append("input sha256")
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    fits = equation_fits(series, sc.calendar_exog(sc.frame_periods(frame)))
    for p in ("P1", "P2"):
        own = [{"order": k, "lm": float(lm), "p": float(pv)} for k in range(1, sc.LAG_RANGE + 1)
               for lm, pv in [acorr_breusch_godfrey(fits[p], nlags=k)[:2]]]
        if own != res["breusch_godfrey"][p]:
            mism.append(f"own fits: breusch_godfrey {p}")
    if mism:
        raise SystemExit(f"воспроизведение chain_test.json не совпало: {mism} — ничего не записано")
    raw = {"chain": stored["p_chain"], "D": stored["D_p"], "P1": stored["P1_p"], "P2": stored["P2_p"]}
    summary = {"run_identity": rv.run_identity(), "chain_test": {"file": Path(chain_json).name, "sha256": hashlib.sha256(Path(chain_json).read_bytes()).hexdigest()},
               "input": {"file": path.name, "sha256": sha},
               "reproduction": {"checked": list(STORED) + ["breusch_godfrey"], "mismatches": [], "values": {k: res[k] for k in STORED}},
               "ljung_box": ljung_box(fits), "c7_tests": c7_tests(stored),
               "holm4": {"raw_p": raw, "adjusted_p": holm_adjusted(raw), "decisions": {k: stored[f"holm4_{'direct' if k == 'D' else k}"] for k in raw}},
               "descriptive": descriptive(series, fits), "rows": int(fits["P1"].nobs)}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Дополнение к основному отчёту: Льюнг–Бокс, C7-тесты, Holm-4 p, описательные SD")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--chain", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.chain, a.out)
    print(f"дополнение: {a.out}; воспроизведение 0 расхождений; флаг Льюнга–Бокса {s['ljung_box']['flag']}", flush=True)
    sd.verified("chain addon", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
