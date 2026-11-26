# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_inventory as r0  # noqa: E402

ns, pio, cfg = r0.ns, r0.pio, r0.cfg
OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "r0" / "r0_reconcile.json"
LOGS = ns.ROOT / "logs"
ASTANA = timezone(timedelta(hours=5))
CAP = 1000
RUN_START = re.compile(r"Окно сбора / Жинау терезесі: (\d{4}-\d{2}-\d{2}) … (\d{4}-\d{2}-\d{2})|COLLECTION_END=(\d{4}-\d{2}-\d{2}) 23:59:59 UTC")
DONE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| SUCCESS .*process_channel:\d+ \| (@\S+): всего .*\(\+(\d+) новых постов, \+(\d+) новых комментов\)")


def parent_before_window(com: pd.DataFrame, posts_ids: set) -> dict:
    """Comments whose parent is not an in-window post: parent dated before the window, or not in the posts file."""
    orphan = com[[k not in posts_ids for k in zip(com["channel"], com["parent_post_id"])]]
    before, missing = 0, 0
    for ch, g in orphan.groupby("channel"):
        stem = ch.lstrip("@")
        files = [f for f in (ns.RAW / f"{stem}_posts.parquet", ns.RAW / f"{stem}_news_posts.parquet") if f.exists()]
        t = pd.concat([pio.read_parquet(f, columns=["id", "date"]) for f in files], ignore_index=True)
        d = dict(zip(t["id"], r0.days_of(t["date"])))
        for pid in g["parent_post_id"]:
            day = d.get(pid)
            if day is None:
                missing += 1
            elif day < ns.WINDOW[0]:
                before += 1
            else:
                raise SystemExit("orphan parent inside or after the window")
    return {"comments": int(len(orphan)), "parent_before_window": before, "parent_not_in_posts_file": missing,
            "by_host_of_channel": orphan["host"].value_counts().to_dict()}


def runs_from_logs() -> list[dict]:
    """One row per channel completion line: run window end (date), completion time (log time, Astana)."""
    rows = []
    for f in sorted(LOGS.glob("telegram_2026-*.log")):
        end = None
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = RUN_START.search(line)
            if m:
                end = m.group(2) or m.group(3)
                continue
            m = DONE.match(line)
            if m and end:
                rows.append({"log": f.name, "done": m.group(1), "channel": m.group(2), "window_end": end,
                             "new_posts": int(m.group(3)), "new_comments": int(m.group(4))})
    return rows


def unsafe_interval(done: str, window_end: str, hours: float) -> tuple[datetime, datetime]:
    """Comments are collected only up to the run's window end (parse_telegram.py: `if not in_window(reply.date)`),
    so the comment cutoff of a run is min(run time, window end). The window end date is read both as the end of
    """
    t_done = datetime.strptime(done, "%Y-%m-%d %H:%M:%S").replace(tzinfo=ASTANA)
    d = datetime.strptime(window_end, "%Y-%m-%d")
    end_utc = d.replace(tzinfo=timezone.utc) + timedelta(days=1)
    end_ast = d.replace(tzinfo=ASTANA) + timedelta(days=1)
    return min(t_done, end_ast) - timedelta(hours=hours), min(t_done, end_utc)


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; outputs are never overwritten")
    posts, _ = r0.load_posts()
    com, _ = r0.load_comments()
    posts = posts.assign(host=posts["actor_type"].map({"government": "government", "blogger": "blogger",
                                                       "news_source": "news"}))
    chost = posts.drop_duplicates("channel").set_index("channel")["host"]
    com = com.assign(host=com["channel"].map(chost))
    pkey = pd.MultiIndex.from_arrays([posts["channel"], posts["id"]])
    pday = pd.Series(posts["local_day"].to_numpy(), index=pkey)
    phost = pd.Series(posts["host"].to_numpy(), index=pkey)
    ckey = pd.MultiIndex.from_arrays([com["channel"], com["parent_post_id"]])
    com = com.assign(parent_day=pday.reindex(ckey).to_numpy(), parent_host=phost.reindex(ckey).to_numpy())

    # item 3
    has_parent = com["parent_day"].notna()
    item3 = {
        "comments_in_window": int(len(com)),
        "by_host_of_parent_post": com.loc[has_parent, "parent_host"].value_counts().to_dict(),
        "by_host_of_channel": com["host"].value_counts().to_dict(),
        "without_in_window_parent": parent_before_window(com, set(zip(posts["channel"], posts["id"]))),
        "split_by_comment_day_and_channel_host (r0_inventory)": {
            pt: com[[r0.part(d) == pt for d in com["local_day"]]]["host"].value_counts().to_dict() for pt in ("discovery", "check")},
        "split_by_parent_post_part (spec rule)": {
            pt: com[has_parent & np.array([isinstance(d, str) and r0.part(d) == pt for d in com["parent_day"]])]["parent_host"]
            .value_counts().to_dict() for pt in ("discovery", "check")},
    }

    # item 4
    n_c = com.groupby(["channel", "parent_post_id"]).size()
    posts = posts.assign(n_comments=n_c.reindex(pkey).fillna(0).astype(int).to_numpy(),
                         month=posts["local_day"].str[:7])
    inv = json.loads((Path.home() / "Projects" / "diss" / "explore_outputs" / "r0" / "r0_inventory.json").read_text())
    enabled = {r["channel"]: (r["first_day_counter_gt0"], r["last_day_counter_gt0"]) for r in inv["per_channel"]
               if r["comments_enabled_in_window"] and r["host"] in ("blogger", "news")}
    item4 = {}
    for ch, (a, b) in sorted(enabled.items()):
        g = posts[(posts["channel"] == ch) & (posts["local_day"] >= a) & (posts["local_day"] <= b)]
        gap = g["replies_count"].fillna(0).astype(int) - g["n_comments"]
        rows = []
        for m, gm in g.assign(gap=gap).groupby("month"):
            pos = gm[gm["gap"] > 0]
            rows.append({"month": m, "posts": int(len(gm)), "share_counter_gt": round(float((gm["gap"] > 0).mean()), 4),
                         "median_gap_if_gt": float(pos["gap"].median()) if len(pos) else 0.0,
                         "posts_at_cap": int((gm["n_comments"] >= CAP).sum()),
                         "counter_ge_cap": int((gm["replies_count"].fillna(0) >= CAP).sum())})
        item4[ch] = rows

    # item 5
    runs = runs_from_logs()
    A = lambda x: datetime.strptime(x, "%Y-%m-%d %H:%M").replace(tzinfo=ASTANA)  # noqa: E731
    r1 = [(A("2025-12-01 00:00"), A("2026-08-27 00:00"))]
    r5 = [(A("2025-12-01 00:00"), A("2026-05-15 00:00")), (A("2026-05-26 00:00"), A("2026-08-18 00:00"))]
    pts = pd.to_datetime(posts["date"], utc=True)
    cts = pd.to_datetime(com["date"], utc=True)
    last_c = pd.Series(cts.to_numpy(), index=ckey).groupby(level=[0, 1]).max()
    flagged = []
    f = "%Y-%m-%d %H:%M"
    for r in runs:
        if r["new_posts"] == 0 or r["window_end"] < ns.WINDOW[0]:
            continue
        for name, hours, sample in (("R1_48h", 48, r1), ("R5_14d", 14 * 24, r5)):
            lo, hi = unsafe_interval(r["done"], r["window_end"], hours)
            for slo, shi in sample:
                a_, b_ = max(lo, slo), min(hi, shi)
                if a_ >= b_:
                    continue
                m = (posts["channel"] == r["channel"]).to_numpy() & (pts >= a_).to_numpy() & (pts < b_).to_numpy()
                ids = pd.MultiIndex.from_arrays([posts.loc[m, "channel"], posts.loc[m, "id"]])
                lc = last_c.reindex(ids)
                cut = min(datetime.strptime(r["done"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=ASTANA),
                          datetime.strptime(r["window_end"], "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1))
                flagged.append({**r, "check": name, "interval_astana": [a_.astimezone(ASTANA).strftime(f), b_.astimezone(ASTANA).strftime(f)],
                                "comment_cutoff_astana": cut.astimezone(ASTANA).strftime(f),
                                "posts_in_interval": int(m.sum()),
                                "posts_with_comment_after_cutoff": int((lc > pd.Timestamp(cut)).sum())})
    res = {"label": "R0 follow-up, items 3–5; metadata and logs only; descriptive", "item3": item3, "item4": item4,
           "item5": {"runs_with_new_posts": [r for r in runs if r["new_posts"] > 0], "flagged": flagged,
                     "rule": "log times read as Astana time; comment cutoff of a run = min(run time, window end), window end read as end of the UTC day and of the Astana day (union); R1 posts up to 2026-08-26, R5 up to 2026-08-17 without 2026-05-15 … 05-25 (draft); a post with a comment after the cutoff was collected again later"}}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, ns.sha256(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
