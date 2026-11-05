# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel_entry as ce  # noqa: E402
import config as cfg  # noqa: E402
import integrity_manifest as im  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_series as ss  # noqa: E402
import stage_done as sd  # noqa: E402

EVENT_LIST = Path(__file__).resolve().parent.parent / "docs" / "EVENT_LIST_2026-11-02.json"
EVENT_WINDOW = (0, 1)
HOLIDAY_WINDOW = (0, 0)
LOO = {"@zakonkz": 67880, "@qumash_kz": 56966}
LABEL = "not size-controlled (never simulated in the grid); reported next to the primary; does not count toward fragility (item 14)"


def event_dates(path: Path = EVENT_LIST, lo: str = cfg.ANALYSIS_START_LOCAL_DAY, hi: str = cfg.ANALYSIS_END_LOCAL_DAY) -> dict:
    e = json.loads(Path(path).read_text(encoding="utf-8"))
    hol = {d["date"] for d in e["official_holidays_december_2025"]["days"]}
    for d in e["official_holidays_2026"]["days"]:
        hol.add(d["date"])
        if d.get("day_off"):
            hol.add(d["day_off"])
    br = []
    for x in e["base_rate_decisions"]["events"]:
        d = x["announced"]
        if d and lo <= d <= hi:
            br.append(d)
    inf = [x["date"] for x in e["inflation_releases"]["events"] if lo <= x["date"] <= hi]
    return {"holiday": sorted(x for x in hol if lo <= x <= hi), "base_rate": sorted(br), "inflation": sorted(inf)}


def day_column(days, dates, first: int = 0, last: int = 0) -> np.ndarray:
    col = np.zeros(len(days))
    pos = {str(p): i for i, p in enumerate(days)}
    for d in dates:
        i = pos[d]
        col[max(0, i + first):min(len(days), i + last + 1)] = 1.0
    return col


def item4_exog(days, ev: dict, K: int = sc.LAG_RANGE) -> tuple[dict, list[str]]:
    pos = {str(p): i for i, p in enumerate(days)}
    cols, dropped = {}, []
    for name, (first, last) in (("holiday", HOLIDAY_WINDOW), ("base_rate", EVENT_WINDOW), ("inflation", EVENT_WINDOW)):
        keep = []
        for d in ev[name]:
            idx = pos[d]
            if (idx + last) < K:
                dropped.append(f"{name} {d}")
                continue
            keep.append(d)
        cols[name] = day_column(days, keep, first, last)
        if cols[name][K:].sum() == 0:
            raise ValueError(f"столбец {name} без строк регрессии")
    return cols, dropped


def item4_variants(frame: pd.DataFrame, ev: dict) -> dict:
    periods = sc.frame_periods(frame)
    days = pd.PeriodIndex(periods, freq="D")
    cal = sc.calendar_exog(periods)
    cols, dropped = item4_exog(days, ev)
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    out = {"dropped": dropped}
    for key, names in (("4a", ["holiday"]), ("4b", ["holiday", "base_rate", "inflation"])):
        out[key] = {"columns": names, **ce.variant_result(series, np.column_stack([cal, *[cols[n] for n in names]]))}
    return out


def loo_mask(docs: pd.DataFrame, channel: str) -> np.ndarray:
    drop = (docs["actor_type"] == "mass") & (docs["channel_or_portal"] == channel)
    return ~np.asarray(drop, dtype=bool)


def run(series_dir: Path, scores: Path, out: Path) -> dict:
    import relevance_v0 as rv
    path = Path(series_dir) / f"{sc.DECISION}.parquet"
    stored = sc.read_series(path)
    ev = event_dates()
    item4 = item4_variants(stored, ev)
    docs = ce.load_docs(ss.V1_SCORES, scores, ss.COORDINATED, ss.V5_PATH)
    full = ss.carry_forward(ss.deconvolution_series(docs))
    if not all(np.array_equal(full[c].to_numpy(dtype=float), stored[c].to_numpy(dtype=float), equal_nan=True) for c in sc.SERIES_ORDER):
        raise SystemExit("ряд на всех документах не воспроизводит deconvolution.parquet: ничего не посчитано")
    item8 = {}
    for ch, n in LOO.items():
        keep = loo_mask(docs, ch)
        removed = int((~keep).sum())
        if removed != n:
            raise SystemExit(f"{ch}: убрано {removed}, ожидалось {n}")
        panel = ss.carry_forward(ss.deconvolution_series(docs[keep]))
        pr = sc.run_chain(panel, boot=True)
        item8[ch] = {**{k: pr[k] for k in ("P1", "P1_p", "P2", "P2_p", "D", "D_p", "p_chain", "C7_P1", "C7_P2", "n_rows", "item7_outcome", "item7_statement",
                                           "holm4_chain", "holm4_direct", "holm4_P1", "holm4_P2", "sign_C7_P1", "sign_C7_P2")},
                     "removed_documents": removed, "nonfinite": {c: int((~np.isfinite(panel[c].to_numpy(dtype=float))).sum()) for c in sc.SERIES_ORDER}}
    summary = {"run_identity": rv.run_identity(), "input": {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
               "event_list": {"file": EVENT_LIST.name, "sha256": ss.file_sha256(EVENT_LIST)}, "scores": {"file": str(scores), "sha256": ss.file_sha256(Path(scores))},
               "label": LABEL, "event_dates": ev, "event_window": list(EVENT_WINDOW), "item4": item4, "item8": item8}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Пункты аудита 4 и 8: праздники и события; leave-one-out каналов")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.scores, a.out)
    print(f"пункты 4, 8: {a.out}; 4a {s['item4']['4a']['item7_outcome']}; 4b {s['item4']['4b']['item7_outcome']}; "
          f"leave-one-out {[v['item7_outcome'] for v in s['item8'].values()]}", flush=True)
    sd.verified("class2 variants", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
