# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402

RU = re.compile(r"базов\w*\s+ставк\w*", re.IGNORECASE)
KZ = re.compile(r"базалық\s+мөлшерлеме\w*", re.IGNORECASE)
NBK = ns.ROOT / "data" / "raw" / "news" / "nationalbank_web.parquet"
NBK_HTML = ns.ROOT / "data" / "raw" / "news" / "nationalbank_html" / "press-relizy"
TITLE = re.compile(r"^О (сохранении|снижении|повышении) базовой ставки")
RATE = re.compile(r"установить базовую ставку на уровне\s+([\d,]+)\s*%")
OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "r2_base_rate" / "base_rate_window.json"
DAYS = range(-7, 8)


def matches(text, *, bare: bool = False) -> bool:
    """Base-rate mention. bare=True (any form of «ставка») is the planted broken version."""
    if not isinstance(text, str):
        return False
    t = text.replace("\xa0", " ")
    if bare:
        return re.search(r"ставк\w*", t, re.IGNORECASE) is not None
    return RU.search(t) is not None or KZ.search(t) is not None


def decisions() -> list[dict]:
    d = ns.pio.read_parquet(NBK, columns=["date", "text", "raw_metadata"])
    assert d["date"].min() >= ns.WINDOW[0] and d["date"].max() < "2026-09-01"
    out = []
    for _, r in d.iterrows():
        md = json.loads(r["raw_metadata"]) if isinstance(r["raw_metadata"], str) else dict(r["raw_metadata"])
        if md.get("section") != "press-relizy" or not TITLE.match(md.get("title", "")):
            continue
        text = r["text"].replace("\xa0", " ")
        m = RATE.search(text)
        line = re.split(r"(?<=\.)\s", text, maxsplit=1)[0]
        page = NBK_HTML / f"{md['platform_id']}.html"
        out.append({"date": md["published_time_local"][:10], "announced_local": md["published_time_local"],
                    "title": md["title"], "rate_percent": float(m.group(1).replace(",", ".")) if m else None,
                    "url": md["url"], "quoted_line": line, "page_sha256": hashlib.sha256(page.read_bytes()).hexdigest()})
    out.sort(key=lambda x: x["date"])
    for i, x in enumerate(out):
        x["change_pp"] = None if i == 0 else round(x["rate_percent"] - out[i - 1]["rate_percent"], 2)
        if i == 0 and x["title"].startswith("О сохранении"):
            x["change_pp"] = 0.0
    return out


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    import run_r_block as rb
    if ns.sha256(rb.V5) != rb.V5_SHA:
        raise SystemExit("v5: SHA-256 ≠ record")
    dec = decisions()
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "actor_type", "local_day", "p_on_topic", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    v5 = v5.assign(layer=v5["actor_type"], hit=[matches(t) for t in v5["text"]]).drop(columns=["text", "actor_type"])
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    frames = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        frames.append(dn.assign(hit=[matches(t) for t in dn["text"]])[["doc_id", "local_day", "hit"]])
    news = pd.concat(frames, ignore_index=True)
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    pon = rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "p_on_topic"]).set_index("doc_id")["p_on_topic"]
    news = news.assign(layer="news", p_on_topic=news["doc_id"].map(pon))
    allx = pd.concat([v5[["doc_id", "layer", "local_day", "p_on_topic", "hit"]], news[["doc_id", "layer", "local_day", "p_on_topic", "hit"]]])
    res = {"label": "base rate around NBK decisions; descriptive only, post hoc, no test",
           "word_list": {"ru": RU.pattern, "kz": KZ.pattern}, "source": "nationalbank.kz press releases, stored archive "
           "data/raw/news/nationalbank_web.parquet (sha256 " + ns.sha256(NBK) + ")", "decisions": dec,
           "matches_whole_window": allx[allx["hit"]].groupby("layer").size().to_dict(),
           "matches_whole_window_on_topic": allx[allx["hit"] & (allx["p_on_topic"] >= rb.THR)].groupby("layer").size().to_dict(),
           "documents_whole_window": allx.groupby("layer").size().to_dict(), "windows": {}}
    for x in dec:
        d0 = date.fromisoformat(x["date"])
        rows = {}
        for k in DAYS:
            day = (d0 + timedelta(days=k)).isoformat()
            if not (ns.WINDOW[0] <= day <= ns.WINDOW[1]):
                continue
            s = allx[allx["local_day"] == day]
            rows[str(k)] = {ly: {"matching": int(s.loc[s["layer"] == ly, "hit"].sum()), "documents": int((s["layer"] == ly).sum())}
                            for ly in ("government", "blogger", "mass", "news")}
            rows[str(k)]["day"] = day
        res["windows"][x["date"]] = rows
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, ns.sha256(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
