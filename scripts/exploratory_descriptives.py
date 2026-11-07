# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel_entry as ce  # noqa: E402
import config as cfg  # noqa: E402
import parquet_io as pio  # noqa: E402
import sentiment_series as ss  # noqa: E402
import stage_done as sd  # noqa: E402

LABEL = "descriptive, post hoc, no test; data description and a limitation of the daily design, not a result"
MAY = pd.period_range("2026-05-01", "2026-05-31", freq="D")
RAW_DIR = cfg.DATA_DIR / "raw" / "telegram"


def local_days(ts: pd.Series) -> pd.Series:
    """Сутки Астаны (UTC+5) для ISO-меток с зоной, как config.local_day."""
    return (pd.to_datetime(ts, utc=True) + pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d")


def seven_channels(v5: pd.DataFrame, raw_comment_days: dict, channels=ce.CHANNELS) -> dict:
    """По каналу: слои постов v5, первые и последние сутки постов и комментариев в окне, сутки сырых комментариев окна."""
    out = {}
    for ch in channels:
        d = v5[v5["channel_or_portal"] == ch]
        posts = d[d["source"] == "telegram_post"]
        com = d[d["source"] == "telegram_comment"]
        raw = sorted([x for x in raw_comment_days.get(ch, []) if x <= ss.END])
        out[ch] = {"post_layers": {str(k): int(v) for k, v in posts["actor_type"].value_counts().sort_index().items()},
                   "first_post": posts["local_day"].min() if len(posts) else None, "last_post": posts["local_day"].max() if len(posts) else None,
                   "comments": int(len(com)), "first_comment": com["local_day"].min() if len(com) else None,
                   "last_comment": com["local_day"].max() if len(com) else None,
                   "raw_first_comment": raw[0] if raw else None, "raw_last_comment": raw[-1] if raw else None}
    return out


def government_posts_may(v5: pd.DataFrame, channels=ce.CHANNELS) -> list[dict]:
    """Посты government по суткам 2026-05-01...05-31: каждого канала списка и всех каналов."""
    gp = v5[(v5["actor_type"] == "government") & (v5["source"] == "telegram_post")]
    out = []
    for day in MAY.astype(str):
        g = gp[gp["local_day"] == day]
        out.append({"day": day, "by_channel": {ch: int((g["channel_or_portal"] == ch).sum()) for ch in channels},
                    "all_government_posts": int(len(g))})
    return out


def comment_timing(comments: pd.DataFrame, parents: pd.DataFrame) -> dict:
    """
    Задержка комментария от поста-родителя: доля в те же сутки Астаны и доля не дольше 24 ч (обе - при задержке >= 0),
    медиана в часах; по слою родителя. Без id родителя и с ненайденным родителем - счётчики.
    """
    has = comments["parent_post_id"].notna()
    c = comments[has].assign(pid=comments.loc[has, "parent_post_id"].astype("int64"))
    p = parents[["channel", "id", "date", "actor_type"]].drop_duplicates(["channel", "id"]).rename(columns={"id": "pid", "date": "pdate"})
    m = c.merge(p, on=["channel", "pid"], how="left")
    found = m["pdate"].notna()
    out: dict = {"no_parent_id": int((~has).sum()), "parent_not_found": int((~found).sum())}
    m = m[found]
    for lay, g in m.groupby("actor_type"):
        cs, ps = g["date"], g["pdate"]
        h = ((pd.to_datetime(cs, utc=True) - pd.to_datetime(ps, utc=True)).dt.total_seconds() / 3600.0).to_numpy()
        cd, pd_ = local_days(cs).to_numpy(), local_days(ps).to_numpy()
        same = (cd == pd_)
        ok = (h >= 0) & (h <= 24)
        out[str(lay)] = {"n": int(len(h)), "same_astana_day": float(np.mean(same & (h >= 0))), "within_24h": float(np.mean(ok)),
                         "median_delay_hours": float(np.median(h)), "negative_delay": int((h < 0).sum())}
    return out


def run(out: Path, *, v5_path: Path = ss.V5_PATH, raw_dir: Path = RAW_DIR) -> dict:
    import relevance_v0 as rv
    v5 = pio.read_parquet(v5_path, columns=["channel_or_portal", "actor_type", "source", "source_id", "local_day"])
    if v5["local_day"].max() > ss.END or v5["local_day"].min() < ss.START:
        raise SystemExit("v5 вне окна: ничего не записано")
    vc = v5[v5["source"] == "telegram_comment"]
    keys = set(zip(vc["channel_or_portal"], vc["source_id"].str.rsplit(":", n=1).str[1].astype(int)))
    rc = pd.concat([pio.read_parquet(f, columns=["channel", "id", "parent_post_id", "date"]) for f in sorted(Path(raw_dir).glob("*_comments.parquet"))],
                   ignore_index=True)
    raw_days = {}
    for ch in ce.CHANNELS:
        r = rc[rc["channel"] == ch]
        raw_days[ch] = list(local_days(r["date"]))
    rc = rc[[(ch, int(i)) in keys for ch, i in zip(rc["channel"], rc["id"])]].drop_duplicates(["channel", "id"])
    need = {(ch, int(p)) for ch, p in zip(rc["channel"], rc["parent_post_id"]) if not pd.isna(p)}
    rp = pd.concat([pio.read_parquet(f, columns=["channel", "id", "date", "actor_type"]) for f in sorted(Path(raw_dir).glob("*_posts.parquet"))],
                   ignore_index=True)
    rp = rp[[(ch, int(i)) in need for ch, i in zip(rp["channel"], rp["id"])]]
    summary = {"run_identity": rv.run_identity(), "label": LABEL, "window": [ss.START, ss.END],
               "inputs": {"v5": {"file": Path(v5_path).name, "sha256": hashlib.sha256(Path(v5_path).read_bytes()).hexdigest()}},
               "seven_channels": seven_channels(v5, raw_days), "government_posts_may": government_posts_may(v5),
               "comment_timing": comment_timing(rc, rp),
               "sanity": {"v5_rows": int(len(v5)), "v5_comments": int(len(vc)), "raw_comment_rows_used": int(len(rc)),
                          "raw_parent_rows_used": int(len(rp)), "by_layer": v5["actor_type"].value_counts().to_dict()}}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Описательные проверки после разведочного блока (post hoc)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    s = run(a.out)
    print(f"описательные: {a.out}; задержки по слою родителя {sorted(k for k in s['comment_timing'] if isinstance(s['comment_timing'][k], dict))}", flush=True)
    sd.verified("exploratory descriptives", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
