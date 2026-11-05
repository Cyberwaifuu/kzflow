# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import integrity_manifest as im  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import stage_done as sd  # noqa: E402

K_TY = sc.LAG_RANGE + 1
K_TEST = sc.LAG_RANGE
LABEL = ("not size-controlled (never simulated in the grid); reported next to the primary; does not count toward fragility "
         "(item 14: only size-controlled and seed variants do)")


def ty_tests(series: dict, Z: np.ndarray, exog=None, K: int = K_TY, K_test: int = K_TEST, alpha: float = sc.ALPHA) -> dict:
    """Те же операции, что chain_tests (решающая часть), с K лагами в регрессорах и тестом по лагам 1..K_test."""
    T = len(series["S_mass"])
    E = sc._empty_exog(series, exog)
    if E.shape[0] != T:
        raise ValueError(f"exog: {E.shape[0]} строк при T = {T}")
    X, names = sc.lagged(series, K)
    X = np.column_stack([X, E[K:]])
    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("ряды с пустыми или бесконечными значениями")
    XtXi = np.linalg.inv(X.T @ X)
    Bc = XtXi @ (X.T @ Y)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = (Y - X @ Bc) / (1 - h)[:, None]

    def sandwich(a: int, b: int) -> np.ndarray:
        return XtXi @ ((X * (Ut[:, a] * Ut[:, b])[:, None]).T @ X) @ XtXi

    Vb, Vm = sandwich(0, 0), sandwich(1, 1)
    ig = [names.index(f"S_gov_L{j}") for j in range(1, K_test + 1)]
    ib = [names.index(f"S_blog_L{j}") for j in range(1, K_test + 1)]
    out: dict = {"n_rows": int(X.shape[0]), "n_regressors": int(X.shape[1]), "lags": K, "tested_lags": K_test}
    for key, (b, V, idx) in {"P1": (Bc[:, 0], Vb, ig), "P2": (Bc[:, 1], Vm, ib), "D": (Bc[:, 1], Vm, ig)}.items():
        out[key], out[f"{key}_p"], out[f"{key}_maxt"] = sc._gmax(b, V, idx, Z, alpha)
    out["chain"] = out["P1"] and out["P2"]
    out["p_chain"] = max(out["P1_p"], out["P2_p"])
    out.update(sc.family_decisions(out))
    out["item7_statement"] = sc.ITEM7_STATEMENT[out["item7_outcome"]]
    return out


def own_lag_sums(series: dict, exog=None, K: int = sc.LAG_RANGE) -> dict:
    """Описательно: AR(K) каждого ряда с константой и дамми основного теста, сумма коэффициентов лагов 1..K."""
    E = sc._empty_exog(series, exog)
    out = {}
    for c in sc.SERIES_ORDER:
        Xo, _ = sc.lagged(series, K, (c,))
        Xo = np.column_stack([Xo, E[K:]])
        b = np.linalg.lstsq(Xo, np.asarray(series[c][K:], dtype=float), rcond=None)[0]
        out[c] = float(b[1:K + 1].sum())
    return out


def run(series_dir: Path, chain_json: Path, out: Path) -> dict:
    import relevance_v0 as rv
    path = Path(series_dir) / f"{sc.DECISION}.parquet"
    frame = sc.read_series(path)
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    E = sc.calendar_exog(sc.frame_periods(frame))
    check7 = ty_tests(series, Z, E, K=sc.LAG_RANGE)
    stored_all = json.loads(Path(chain_json).read_text(encoding="utf-8"))
    stored = stored_all[sc.DECISION]
    bad = [k for k in ("P1_p", "P1_maxt", "P2_p", "P2_maxt", "D_p", "D_maxt", "p_chain") if check7[k] != stored[k]]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != stored_all["inputs"][sc.DECISION]["sha256"]:
        bad.append("input sha256")
    if bad:
        raise SystemExit(f"7 лагов не воспроизводят основной тест: {bad} — ничего не записано")
    ty = ty_tests(series, Z, E)
    summary = {"run_identity": rv.run_identity(), "input": {"file": path.name, "sha256": sha}, "label": LABEL,
               "check_7_lags": "reproduces the primary P1, P2, D and chain exactly", "toda_yamamoto": ty,
               "primary": {k: stored[k] for k in ("P1_p", "P2_p", "D_p", "p_chain", "item7_outcome")},
               "differs_from_primary": {"item7_outcome": ty["item7_outcome"] != stored["item7_outcome"],
                                        **{k: ty[f"holm4_{k}"] != stored[f"holm4_{k}"] for k in ("chain", "direct", "P1", "P2")}},
               "own_lag_sums_ar7": own_lag_sums(series, E),
               "own_lag_note": "post hoc, descriptive, no decision: AR(7) of each series with a constant and the six dummies, sum of the lag coefficients"}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Вариант Тоды–Ямамото (пункт аудита 3)")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--chain", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.chain, a.out)
    print(f"Тода–Ямамото: {a.out}; исход п. 7 {s['toda_yamamoto']['item7_outcome']}; строк {s['toda_yamamoto']['n_rows']}", flush=True)
    sd.verified("chain ty", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
