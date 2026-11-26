# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402

pio, cfg = ns.pio, ns.cfg
V5 = ns.ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
V5_SHA = "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb"
STORE = ns.ROOT / "models" / "embeddings_v5" / "v5_e5-small_b.parquet"
STORE_SHA = "72f6f3e85af5644f1ec19aac9f591f7d48b1f9c0c873b0ce079279d7e4bb8809"
R0 = Path.home() / "Projects" / "diss" / "explore_outputs" / "r0" / "r0_inventory.json"
R0_SHA = "572e5694fee262ffb871726587b4cc82a0b1835163b5219f4c397df263efa6d9"
OUT_DIR = Path.home() / "Projects" / "diss" / "explore_outputs" / "r3_pairs"
THRESHOLD_ON_TOPIC = 0.1861023650264916
SISTERS = [("@atamekenbusiness", "@atamekenbusiness_qaz", "atameken", "blogger"),
           ("@ulysmediatg", "@ulysmedia", "ulys", "blogger"),
           ("@zakonkz", "@zakonkz_kaz", "zakon", "news"),
           ("@tv24kz_rus", "@tv24kz_kaz", "tv24", "government")]
NEWS_FILES = ("zakonkz_news_posts.parquet", "zakonkz_kaz_news_posts.parquet")
WINDOW_H = 3
NULL_GAP_D = 2
Q = 99.5
SEED = 20261130
N_EYE = 20
EYE_CHARS = 200
N_CONTROL = 50
DIGITS = re.compile(r"\d+")
RUN = re.compile(r"Окно сбора / Жинау терезесі: (\d{4}-\d{2}-\d{2}) … (\d{4}-\d{2}-\d{2})")
DONE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| SUCCESS .*process_channel:\d+ \| (@\S+): всего .*\(\+(\d+) новых постов")


# --- matching (tested)
def null_threshold(C: np.ndarray, dt_h: np.ndarray, gap_days: float = NULL_GAP_D, q: float = Q) -> tuple[float, int]:
    null = C[dt_h > gap_days * 24]
    return float(np.percentile(null, q)), int(null.size)


def match(C: np.ndarray, dt_h: np.ndarray, thr: float, window_h: float = WINDOW_H, *, mutual: bool = True
          ) -> list[tuple[int, int, float]]:
    """Pairs (row i of the Kazakh side, column j of the Russian side, cosine): inside the time window, mutual
    nearest neighbours by cosine, cosine >= thr. mutual=False is the planted broken version (row-wise best only)."""
    if C.size == 0:
        return []
    cand = np.where(dt_h <= window_h, C, -np.inf)
    best_ru = cand.argmax(axis=1)
    best_kz = cand.argmax(axis=0)
    out = []
    for i, j in enumerate(best_ru):
        c = cand[i, j]
        if np.isfinite(c) and c >= thr and (not mutual or best_kz[j] == i):
            out.append((i, int(j), float(C[i, j])))
    return out


def digits_agree(a: str, b: str) -> bool | None:
    """Equal sets of digit strings; None if either text has no digits."""
    da, db = set(DIGITS.findall(a or "")), set(DIGITS.findall(b or ""))
    if not da or not db:
        return None
    return da == db


# --- data
def run_of_post(posts: pd.DataFrame) -> pd.Series:
    """First-download run per post: replay of the logged runs whose window lies in the old window, newest-first,
    with the logged number of new posts; posts not taken were downloaded in September runs (not resolved)."""
    runs = []
    for f in sorted((ns.ROOT / "logs").glob("telegram_2026-*.log")):
        we = ws = None
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = RUN.search(line)
            if m:
                ws, we = m.group(1), m.group(2)
                continue
            m = DONE.match(line)
            if m and we:
                runs.append((m.group(1), m.group(2), ws, we, int(m.group(3))))
    out = pd.Series("september", index=posts.index, dtype=object)
    utc_day = posts["ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")
    for ch, g in posts.groupby("channel"):
        present: set = set()
        for done, _, ws, we, n in sorted(r for r in runs if r[1] == ch):
            d = utc_day[g.index]
            cand = g[(d >= ws) & (d <= we) & ~g.index.isin(list(present))].sort_values("ts", ascending=False)
            took = cand.index[:n]
            out[took] = f"{done[:10]} (window …{we})"
            present.update(took)
    return out


def v5_posts(chans: set) -> pd.DataFrame:
    v5 = pio.read_parquet(V5, columns=["doc_id", "source", "channel_or_portal", "date", "local_day", "language", "text",
                                       "p_on_topic"],
                          filters=[("source", "==", "telegram_post"), ("channel_or_portal", "in", sorted(chans))])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    return v5.rename(columns={"channel_or_portal": "channel"})


def store_rows(doc_ids: list[str]) -> pd.Series:
    """Only the needed rows of the store (whole-text units), as float32 arrays."""
    import embed_store as es
    tbl = pio.read_table(STORE, columns=["doc_id", "unit", "emb"], filters=[("doc_id", "in", doc_ids)])
    df_ids = tbl.column("doc_id").to_pylist()
    units = tbl.column("unit").to_pylist()
    dim = tbl.schema.field("emb").type.list_size
    E = es.emb_matrix(tbl.column("emb"), dim).astype(np.float32)
    keep = [k for k, u in enumerate(units) if u in ("", "ru")]
    return pd.Series(list(E[keep]), index=[df_ids[k] for k in keep])


def news_posts(limit: int | None) -> pd.DataFrame:
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    frames = []
    for name in NEWS_FILES:
        path = ns.RAW / name
        ids, _ = ns.in_window_ids(path)
        d, _ = ns.build_docs(ns.read_in_window(path, ids), rx_ru, rx_kz)
        frames.append(d)
    docs = pd.concat(frames, ignore_index=True)
    return docs.iloc[:limit] if limit else docs


def encode_docs(docs: pd.DataFrame) -> np.ndarray:
    import embed_store as es
    _, encode = es._encoder()
    texts, _ = es.doc_units(docs[["doc_id", "language", "text"]])
    return np.asarray(encode(texts), dtype=np.float32)


def control(v5: pd.DataFrame, store: pd.Series, rng) -> dict:
    """Re-encode N_CONTROL v5 posts with the same encoder; they must equal the store (float16) within tolerance."""
    import embed_store as es
    pick = v5.iloc[rng.choice(len(v5), size=min(N_CONTROL, len(v5)), replace=False)]
    E_new = encode_docs(pick)
    E_old = np.stack(store.reindex(pick["doc_id"]).to_numpy())
    d = np.abs(E_new - E_old)
    tol = es.HALF_REL * np.abs(E_old) + es.ABS_FLOOR
    return {"n": len(pick), "max_abs_diff": float(d.max()), "share_within_store_tolerance": float((d <= tol).mean()),
            "max_cosine_gap": float(1 - (E_new * E_old).sum(axis=1).min() / 1.0)}


def norm(E: np.ndarray) -> np.ndarray:
    return E / np.linalg.norm(E, axis=1, keepdims=True)


# --- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--news-scores", type=Path)
    ap.add_argument("--news-scores-sha")
    ap.add_argument("--encode-limit", type=int)
    a = ap.parse_args(argv)
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.encode_limit:                                        # timing only
        t0 = time.time()
        docs = news_posts(a.encode_limit)
        E = encode_docs(docs)
        print(json.dumps({"smoke_docs": len(docs), "dim": E.shape[1], "seconds": round(time.time() - t0, 1)}))
        return 0
    outs = [OUT_DIR / n for n in ("r3_pairs_full.json", "r3_pairs_full.parquet", "zakon_e5.parquet", "eye_check.txt")]
    if any(p.exists() for p in outs):
        raise SystemExit("outputs exist; never overwritten")
    for p, h in ((V5, V5_SHA), (STORE, STORE_SHA), (R0, R0_SHA), (a.news_scores, a.news_scores_sha)):
        if ns.sha256(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 ≠ record")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    chans = {c for r, k, _, _ in SISTERS for c in (r, k)}
    v5 = v5_posts(chans)
    store = store_rows(v5["doc_id"].tolist())
    ctrl = control(v5[v5["language"].isin(["kz", "ru"])], store, rng)
    if ctrl["share_within_store_tolerance"] < 1.0:
        raise SystemExit(f"re-encoded v5 posts ≠ store: {ctrl} — nothing written")
    news = news_posts(None)
    ns_scores = pio.read_parquet(a.news_scores, columns=["doc_id", "p_on_topic"]).set_index("doc_id")["p_on_topic"]
    news = news.assign(p_on_topic=news["doc_id"].map(ns_scores).to_numpy())
    if news["p_on_topic"].isna().any():
        raise SystemExit("news posts without a relevance score: nothing written")
    E_news = encode_docs(news)
    pio.to_parquet(pd.DataFrame({"doc_id": news["doc_id"], "emb": list(E_news.astype(np.float16))}), outs[2], index=False)
    posts = pd.concat([v5[["doc_id", "channel", "date", "local_day", "language", "text", "p_on_topic"]],
                       news.rename(columns={"channel_or_portal": "channel"})[
                           ["doc_id", "channel", "date", "local_day", "language", "text", "p_on_topic"]]], ignore_index=True)
    emb = pd.concat([store, pd.Series(list(E_news), index=news["doc_id"].to_numpy())])
    posts = posts.assign(ts=pd.to_datetime(posts["date"], utc=True))
    posts = posts.assign(run=run_of_post(posts), on_topic=posts["p_on_topic"] >= THRESHOLD_ON_TOPIC)
    inv = json.loads(R0.read_text(encoding="utf-8"))
    span = {r["channel"]: (r["first_day_counter_gt0"], r["last_day_counter_gt0"]) for r in inv["per_channel"]}

    rows, summary = [], {}
    for ru_c, kz_c, room, host in SISTERS:
        ru = posts[(posts["channel"] == ru_c) & (posts["language"] == "ru")].reset_index(drop=True)
        kz = posts[(posts["channel"] == kz_c) & (posts["language"] == "kz")].reset_index(drop=True)
        E_ru = norm(np.stack(emb.reindex(ru["doc_id"]).to_numpy()))
        E_kz = norm(np.stack(emb.reindex(kz["doc_id"]).to_numpy()))
        C = E_kz @ E_ru.T
        dt = np.abs(kz["ts"].to_numpy()[:, None] - ru["ts"].to_numpy()[None, :]) / np.timedelta64(1, "h")
        thr, n_null = null_threshold(C, dt)
        for i, j, c in match(C, dt, thr):
            p, r = kz.loc[i], ru.loc[j]
            in_span = all(s[0] is not None and s[0] <= d <= s[1] for s, d in ((span[kz_c], p["local_day"]),
                                                                               (span[ru_c], r["local_day"])))
            rows.append({"newsroom": room, "host": host, "kz_doc": p["doc_id"], "ru_doc": r["doc_id"],
                         "kz_ts": str(p["ts"]), "ru_ts": str(r["ts"]), "kz_day": p["local_day"], "ru_day": r["local_day"],
                         "cos": c, "dt_min": abs((p["ts"] - r["ts"]).total_seconds()) / 60,
                         "digits_agree": digits_agree(p["text"], r["text"]),
                         "kz_on_topic": bool(p["on_topic"]), "ru_on_topic": bool(r["on_topic"]),
                         "kz_run": p["run"], "ru_run": r["run"],
                         "same_run": p["run"] == r["run"] and p["run"] != "september",
                         "both_september": p["run"] == "september" and r["run"] == "september",
                         "both_comment_span": in_span,
                         "part": "discovery" if min(p["local_day"], r["local_day"]) <= "2026-05-31" else "check"})
        summary[room] = {"channels": [ru_c, kz_c], "host": host, "posts_language_matched": {ru_c: len(ru), kz_c: len(kz)},
                         "threshold_cos": thr, "null_pairs": n_null}
    df = pd.DataFrame(rows)
    pio.to_parquet(df, outs[1], index=False)
    for room, s in summary.items():
        g = df[df["newsroom"] == room]
        dg = g["digits_agree"].dropna()
        on = g[g["kz_on_topic"] & g["ru_on_topic"]]
        s.update({"matched_pairs": len(g), "both_on_topic": len(on),
                  "both_comment_span": int(g["both_comment_span"].sum()),
                  "both_on_topic_and_comment_span": int((on["both_comment_span"]).sum()),
                  "digits_both_present": len(dg), "digits_agree_share": float(dg.astype(bool).mean()) if len(dg) else None,
                  "same_run_share": float(g["same_run"].mean()) if len(g) else None,
                  "both_september_share": float(g["both_september"].mean()) if len(g) else None,
                  "dt_minutes_median": float(g["dt_min"].median()) if len(g) else None,
                  "by_part_on_topic_span": on[on["both_comment_span"]]["part"].value_counts().to_dict()})
    text = posts.set_index("doc_id")["text"]
    lines = ["Eye check of sister-channel pairs (R3 candidate F2). 20 random pairs per newsroom, both posts on-topic.",
             f"Seed {SEED}. First {EYE_CHARS} characters of each side. No comment data. Mark each: same story / different.", ""]
    k = 0
    for room in ("atameken", "ulys", "zakon"):
        g = df[(df["newsroom"] == room) & df["kz_on_topic"] & df["ru_on_topic"]]
        pick = g.iloc[rng.choice(len(g), size=min(N_EYE, len(g)), replace=False)] if len(g) else g
        lines.append(f"=== {room} ({len(g)} on-topic pairs) ===")
        for _, r in pick.iterrows():
            k += 1
            clean = lambda d: " ".join(str(text[d]).split())[:EYE_CHARS]  # noqa: E731
            lines += [f"[{k}] {room}  cos {r['cos']:.3f}  Δt {r['dt_min']:.0f} min  ({r['kz_doc']} / {r['ru_doc']})",
                      f"  KZ: {clean(r['kz_doc'])}", f"  RU: {clean(r['ru_doc'])}", "  mark: ____", ""]
    outs[3].write_text("\n".join(lines), encoding="utf-8")
    res = {"label": "R3 candidate F2: sister-channel pairs; no comment read; descriptive",
           "rule": {"window_hours": WINDOW_H, "null_gap_days": NULL_GAP_D, "null_percentile": Q, "mutual_nearest": True},
           "inputs_sha256": {V5.name: V5_SHA, STORE.name: STORE_SHA, R0.name: R0_SHA, a.news_scores.name: a.news_scores_sha},
           "encoding_control": ctrl, "news_posts_encoded": len(news), "newsrooms": summary,
           "outputs_sha256": {p.name: ns.sha256(p) for p in outs if p.name != "r3_pairs_full.json"},
           "seconds": round(time.time() - t0, 1)}
    outs[0].write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for p in outs:
        print(p, ns.sha256(p))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
