# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import integrity_manifest as im  # noqa: E402
import parquet_io as pio  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_series as ss  # noqa: E402
import stage_done as sd  # noqa: E402

CHANNELS = ("@atamekenbusiness", "@ForbesKaz", "@ulysmediatg", "@tv24kz_rus", "@tv24kz_kaz", "@qazaqstantv", "@manualanomics")
REMOVED_EXPECTED = 17133
STEP_DATES = ("2026-02-05", "2026-04-28", "2026-07-24")
ENTRY_DATES = ("2026-02-05", "2026-04-28", "2026-05-10", "2026-05-14", "2026-07-24", "2026-08-29")
NEAR_DAYS = 7
BP_TRIM = 0.15
BP_MAX = 5
LABEL = "not size-controlled (never simulated in the grid); reported next to the primary; does not count toward fragility (item 14)"


def fixed_panel_mask(docs: pd.DataFrame) -> np.ndarray:
    """Оставить всё, кроме mass-документов семи каналов записи."""
    drop = (docs["actor_type"] == "mass") & docs["channel_or_portal"].isin(CHANNELS)
    return ~np.asarray(drop, dtype=bool)


def step_exog(periods, dates=STEP_DATES) -> np.ndarray:
    days = pd.PeriodIndex(periods, freq="D")
    cols = [np.asarray((days >= pd.Period(d, "D")), dtype=float) for d in dates]
    return np.column_stack(cols)


def variant_result(series: dict, exog: np.ndarray) -> dict:
    """Тест основного (статистика, Z, Holm-4) с заданными экзогенными столбцами; знаки C7 - path_details."""
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    res = sc.chain_tests(series, Z, exog=exog)
    fam = sc.family_decisions(res)
    det = sc.path_details(series, exog)
    keep = ("P1", "P1_p", "P2", "P2_p", "D", "D_p", "chain", "p_chain", "C7_P1", "C7_P2", "n_rows")
    return {**{k: res[k] for k in keep}, **fam, "sign_C7_P1": det["sign_C7_P1"], "sign_C7_P2": det["sign_C7_P2"],
            "n_regressors": 1 + len(sc.SERIES_ORDER) * sc.LAG_RANGE + exog.shape[1], "item7_statement": sc.ITEM7_STATEMENT[fam["item7_outcome"]]}


def bai_perron(y, trim: float = BP_TRIM, m_max: int = BP_MAX) -> dict:
    """Разрывы среднего: глобальный минимум SSR динамическим программированием (Bai-Perron 2003), выбор m по BIC."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    h = int(np.floor(trim * T))
    cs, cs2 = np.r_[0.0, np.cumsum(y)], np.r_[0.0, np.cumsum(y * y)]

    def ssr(i: int, j: int) -> float:
        s = cs[j] - cs[i]
        return float((cs2[j] - cs2[i]) - s * s / (j - i))

    best = {0: {j: ssr(0, j) for j in range(h, T + 1)}}
    arg: dict = {0: {}}
    for k in range(1, m_max + 1):
        best[k], arg[k] = {}, {}
        for j in range((k + 1) * h, T + 1):
            cands = [(best[k - 1][i] + ssr(i, j), i) for i in range(k * h, j - h + 1) if i in best[k - 1]]
            if cands:
                best[k][j], arg[k][j] = min(cands)
    by_m = {}
    for m in range(m_max + 1):
        if T not in best.get(m, {}):
            break
        starts, j = [], T
        for k in range(m, 0, -1):
            j = arg[k][j]
            starts.append(j)
        s = best[m][T]
        by_m[m] = {"ssr": s, "starts": sorted(starts), "bic": float(np.log(s / T) + (2 * m + 1) * np.log(T) / T)}
    mstar = min(by_m, key=lambda m: by_m[m]["bic"])
    return {"trim": trim, "m_max": m_max, "min_segment": h, "by_m": by_m, "m": mstar, "starts": by_m[mstar]["starts"]}


def near_entries(starts: list[int], days) -> list[dict]:
    out = []
    for i in starts:
        d = days[i]
        near = [e for e in ENTRY_DATES if abs((d - pd.Period(e, "D")).n) <= NEAR_DAYS]
        out.append({"index": int(i), "date": str(d), "near_entry": near})
    return out


def load_docs(relevance: Path, scores: Path, coordinated: Path, v5_path: Path) -> pd.DataFrame:
    """Документы так же, как build_command (sentiment_series), из тех же файлов."""
    meta = ss.relevance_meta(relevance)
    ss.relevance_provenance(meta)
    ss.sentiment_meta(scores)
    v5 = pio.read_parquet(v5_path, columns=list(ss.V5_COLS))
    flags = pio.read_parquet(coordinated, columns=["doc_id", "coordinated"])
    return ss.assemble_docs(v5, pio.read_parquet(relevance, columns=["doc_id", "p_on_topic"]),
                            pio.read_parquet(scores, columns=["doc_id", "S"]), flags)


def run(series_dir: Path, scores: Path, out: Path, *, relevance: Path = ss.V1_SCORES, coordinated: Path = ss.COORDINATED, v5_path: Path = ss.V5_PATH) -> dict:
    import relevance_v0 as rv
    path = Path(series_dir) / f"{sc.DECISION}.parquet"
    stored = sc.read_series(path)
    docs = load_docs(relevance, scores, coordinated, v5_path)
    full = ss.carry_forward(ss.deconvolution_series(docs))
    if not all(np.array_equal(full[c].to_numpy(dtype=float), stored[c].to_numpy(dtype=float), equal_nan=True) for c in sc.SERIES_ORDER):
        raise SystemExit("ряд на всех документах не воспроизводит deconvolution.parquet: ничего не посчитано")
    keep = fixed_panel_mask(docs)
    removed = int((~keep).sum())
    if removed != REMOVED_EXPECTED:
        raise SystemExit(f"фиксированная панель убирает {removed} документов, запись — {REMOVED_EXPECTED}")
    panel = ss.carry_forward(ss.deconvolution_series(docs[keep]))
    pr = sc.run_chain(panel, boot=True)
    fixed = {**{k: pr[k] for k in ("P1", "P1_p", "P2", "P2_p", "D", "D_p", "p_chain", "C7_P1", "C7_P2", "n_rows", "item7_outcome", "item7_statement",
                                   "holm4_chain", "holm4_direct", "holm4_P1", "holm4_P2", "sign_C7_P1", "sign_C7_P2", "downgraded")},
             "removed_documents": removed, "nonfinite": {c: int((~np.isfinite(panel[c].to_numpy(dtype=float))).sum()) for c in sc.SERIES_ORDER}}
    series = {c: stored[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    periods = sc.frame_periods(stored)
    steps = variant_result(series, np.column_stack([sc.calendar_exog(periods), step_exog(periods)]))
    days = pd.PeriodIndex(periods, freq="D")
    bp = {}
    for c in sc.SERIES_ORDER:
        r = bai_perron(series[c])
        bp[c] = {**r, "breaks": near_entries(r["starts"], days)}
    summary = {"run_identity": rv.run_identity(), "input": {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
               "scores": {"file": str(scores), "sha256": ss.file_sha256(Path(scores))}, "label": LABEL,
               "fixed_panel": fixed, "step_dummies": {"dates": list(STEP_DATES), **steps}, "bai_perron": bp,
               "reaction": "a break whose regime starts within 7 days of a listed entry date is named as such; nothing else changes",
               "reaction_named": {c: [b for b in bp[c]["breaks"] if b["near_entry"]] for c in sc.SERIES_ORDER}}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Пункт аудита 6: фиксированная панель, ступени входа, Бай–Перрон")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.scores, a.out)
    print(f"пункт 6: {a.out}; панель {s['fixed_panel']['item7_outcome']}; ступени {s['step_dummies']['item7_outcome']}; "
          f"разрывов {[s['bai_perron'][c]['m'] for c in sc.SERIES_ORDER]}", flush=True)
    sd.verified("channel entry", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
