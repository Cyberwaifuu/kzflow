# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import integrity_manifest as im  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_estimate as se  # noqa: E402
import stage_done as sd  # noqa: E402

SERIES = ("S_gov", "S_blog", "S_mass")
RULE = ("a09bfe6 item 3: any verdict other than stationary on any series adds a Toda–Yamamoto variant (8 lags, the first 7 tested), "
        "reported next to the primary, labelled not size-controlled; the primary does not change")


def reaction(verdicts: dict) -> bool:
    return any(v != "stationary" for v in verdicts.values())


def check_frame(frame: pd.DataFrame) -> dict:
    idx = pd.PeriodIndex(frame["period"].astype(str), freq="D")
    res = {c: se.stationarity(pd.Series(frame[c].to_numpy(dtype=float), index=idx)) for c in SERIES}
    return {"series": res, "reaction_triggered": reaction({c: r["verdict"] for c, r in res.items()})}


def run(series_dir: Path, out: Path) -> dict:
    import relevance_v0 as rv
    path = Path(series_dir) / f"{sc.DECISION}.parquet"
    frame = sc.read_series(path)
    summary = {"run_identity": rv.run_identity(), "input": {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
               **check_frame(frame), "rule": RULE, "reaction_run": False}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ADF/KPSS по рядам деконволюции (пункт аудита 3)")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.out)
    print(f"стационарность: {a.out}; вердикты {[s['series'][c]['verdict'] for c in SERIES]}; реакция {s['reaction_triggered']}", flush=True)
    sd.verified("stationarity", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
