# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import hashlib
import os
import sys
import time
import ssl
import urllib.request
from datetime import date, timedelta
from pathlib import Path

OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "g3"
START, END = date(2025, 11, 1), date(2026, 8, 31)
URL = "https://nationalbank.kz/rss/get_rates.cfm?fdate={d:%d.%m.%Y}"
UA = "Mozilla/5.0 (research data client)"


def main() -> int:
    import certifi
    ctx = ssl.create_default_context(cafile=certifi.where())          # verification stays on
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    d = START
    while d <= END:
        url = URL.format(d=d)
        f = raw / f"rates_{d.isoformat()}.xml"
        status = "kept"
        if not f.exists():
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=30, context=ctx) as r:
                        body, status = r.read(), str(r.status)
                    break
                except Exception as e:  # noqa: BLE001 - retried, then recorded
                    status, body = f"error: {e!r}"[:200], b""
                    time.sleep(2)
            if body:
                f.write_bytes(body)
            time.sleep(0.3)
        rows.append({"date": d.isoformat(), "url": url, "status": status,
                     "bytes": f.stat().st_size if f.exists() else 0,
                     "sha256": hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else ""})
        d += timedelta(days=1)
    man = OUT / "raw_manifest_v2.csv"
    if man.exists():
        raise SystemExit(f"{man} exists; never overwritten (raw files were only checked)")
    with man.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["sha256"]]
    print(man, hashlib.sha256(man.read_bytes()).hexdigest(), "dates", len(rows), "missing", len(bad))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
