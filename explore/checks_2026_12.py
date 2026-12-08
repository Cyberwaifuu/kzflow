# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

OUT = Path.home() / "Projects" / "diss" / "outputs" / "checks_2026-12"
SEED = 20261208
STREAMS = ("sample", "second", "link_order", "decision_order", "boot_rule1", "boot_s4_s5", "boot_kappa")
B = 9999
K_MARGIN = 4
WINDOW_H = 48
TAU_RECORD = 0.8961454033851624
NULL_PAIRS_RECORD = 1_517_419
LINKS_SHA = "53fbd837d4f142a7019e2f6e159dfd663f9b3dea2c87669da91f53b3667f7fc6"
S4_LOW = 0.86
EDGES = (0.95, 0.92)
PER_STRATUM, PER_CELL, SECOND_PER_STRATUM = 40, 20, 10
STRATA = ("S1", "S2", "S3", "S4", "S5")
LINKED = ("S1", "S2", "S3")
DECISION_DAYS = ("2026-01-23", "2026-03-06", "2026-04-24", "2026-06-05", "2026-07-24")
FIRST_MINUTES = 15
LABELS = ("1", "0", "?")
LOCAL_TZ = "Etc/GMT-5"
LINK_NOTE_TAGS = ("digest", "same occasion", "figures differ", "conflict")
DECISION_NOTE_TAGS = ("guidance", "briefing", "venue not stated")


def streams() -> dict:
    return dict(zip(STREAMS, (np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(len(STREAMS)))))


def identity(smoke: bool) -> dict:
    import news_score as ns

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ns.ROOT).stdout.strip()
    status = git("status", "--porcelain")
    return {"branch": ns.branch(), "commit": git("rev-parse", "HEAD"), "clean_tree": not status,
            "status": status.splitlines(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "smoke": smoke}


def require_clean(idt: dict) -> None:
    import news_score as ns
    if idt["branch"] != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not idt["clean_tree"]:
        raise SystemExit("tree not clean: every run except the smoke run is made from committed code (D27)")


def candidate_pass(E: np.ndarray, ts_h: np.ndarray, chan: np.ndarray, *, k: int = K_MARGIN, window_h: float = WINDOW_H,
                   block: int = 512, cross_channel: bool = True) -> dict:
    """
    Same blocks, masks and argmax as g10_paraphrase.mnn_edges: nn (-1 if no candidate), best (its cosine), and per post
    the mean cosine of its k nearest candidates (mean over those present when fewer) and their count.
    """
    n = len(E)
    nn = np.full(n, -1)
    best = np.full(n, -np.inf)
    mk = np.full(n, np.nan)
    kc = np.zeros(n, dtype=int)
    for s in range(0, n, block):
        e = min(n, s + block)
        lo = np.searchsorted(ts_h, ts_h[s] - window_h, "left")
        hi = np.searchsorted(ts_h, ts_h[e - 1] + window_h, "right")
        S = E[s:e] @ E[lo:hi].T
        dt = np.abs(ts_h[s:e, None] - ts_h[None, lo:hi])
        bad = dt > window_h
        bad |= (chan[s:e, None] == chan[None, lo:hi]) if cross_channel else (np.arange(s, e)[:, None] == np.arange(lo, hi)[None, :])
        S[bad] = -np.inf
        j = S.argmax(1)
        v = S[np.arange(e - s), j]
        nn[s:e] = np.where(np.isfinite(v), j + lo, -1)
        best[s:e] = v
        kk = min(k, S.shape[1])
        top = np.partition(S, S.shape[1] - kk, axis=1)[:, -kk:]
        fin = np.isfinite(top)
        kc[s:e] = fin.sum(1)
        with np.errstate(invalid="ignore"):
            mk[s:e] = np.where(fin, top, 0.0).sum(1) / kc[s:e]
    return {"nn": nn, "best": best, "mk": mk, "kc": kc}


def margin(c, mi, mj):
    """Ratio margin (Artetxe and Schwenk 2019): cos divided by (mean_k(x) + mean_k(y)) / 2."""
    return np.asarray(c, float) / ((np.asarray(mi, float) + np.asarray(mj, float)) / 2.0)


def margin_pass(E: np.ndarray, ts_h: np.ndarray, chan: np.ndarray, mk: np.ndarray, *, window_h: float = WINDOW_H,
                block: int = 512) -> dict:
    """Per post its best candidate in N(i) by ratio margin, and that margin."""
    n = len(E)
    nn = np.full(n, -1)
    best = np.full(n, -np.inf)
    for s in range(0, n, block):
        e = min(n, s + block)
        lo = np.searchsorted(ts_h, ts_h[s] - window_h, "left")
        hi = np.searchsorted(ts_h, ts_h[e - 1] + window_h, "right")
        S = E[s:e] @ E[lo:hi].T
        dt = np.abs(ts_h[s:e, None] - ts_h[None, lo:hi])
        with np.errstate(invalid="ignore"):
            M = margin(S, mk[s:e, None], mk[None, lo:hi])
        M[(dt > window_h) | (chan[s:e, None] == chan[None, lo:hi]) | ~np.isfinite(M)] = -np.inf
        j = M.argmax(1)
        v = M[np.arange(e - s), j]
        nn[s:e] = np.where(np.isfinite(v), j + lo, -1)
        best[s:e] = v
    return {"nn": nn, "best": best}


def mutual_pairs(nn: np.ndarray, best: np.ndarray, thr: float) -> set:
    n = len(nn)
    i = np.arange(n)
    ok = (nn >= 0) & (best >= thr)
    ok[ok] &= nn[nn[ok]] == i[ok]
    return {(int(a), int(nn[a])) for a in i[ok] if a < nn[a]}


def one_way_pairs(nn: np.ndarray, best: np.ndarray, thr: float, *, mutual_ok: bool = False) -> set:
    """Unordered pairs (i, nn(i)) with cosine >= thr where nn(nn(i)) != i. mutual_ok=True is the planted broken version."""
    out = set()
    for a in np.flatnonzero((nn >= 0) & (best >= thr)):
        b = int(nn[a])
        if mutual_ok or nn[b] != a:
            out.add((min(int(a), b), max(int(a), b)))
    return out


def null_pairs(n: int, ts_h: np.ndarray, chan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The recorded G10 null draw (g10_paraphrase.null_threshold, same seed and filter)."""
    import g10_paraphrase as g10
    rng = np.random.default_rng(g10.SEED_NULL)
    i, j = rng.integers(0, n, g10.N_NULL), rng.integers(0, n, g10.N_NULL)
    ok = (np.abs(ts_h[i] - ts_h[j]) > g10.NULL_GAP_D * 24) & (chan[i] != chan[j])
    return i[ok], j[ok]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def weighted_share(cells: dict, N: dict, *, weighted: bool = True) -> float | None:
    """cells: key -> array of 0/1 labels; N: key -> population size. Sum of N p over cells with labels, divided by the"""
    ks = [k for k, y in cells.items() if len(y)]
    if not ks:
        return None
    if not weighted:
        return float(np.mean(np.concatenate([np.asarray(cells[k], float) for k in ks])))
    w = np.array([N[k] for k in ks], float)
    p = np.array([np.mean(cells[k]) for k in ks])
    return float((w * p).sum() / w.sum())


def boot_weighted_share(cells: dict, N: dict, rng, b: int = B) -> list:
    ks = [k for k, y in cells.items() if len(y)]
    if not ks:
        return [None, None]
    w = np.array([N[k] for k in ks], float)
    ys = [np.asarray(cells[k], float) for k in ks]
    draws = np.empty(b)
    for r in range(b):
        p = np.array([y[rng.integers(0, len(y), len(y))].mean() for y in ys])
        draws[r] = (w * p).sum() / w.sum()
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def cohen_kappa(a, b, *, chance: bool = True) -> float | None:
    """Cohen's kappa of two 0/1 label vectors. chance=False (raw agreement) is the planted broken version."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return None
    po = float((a == b).mean())
    if not chance:
        return po
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1 else (po - pe) / (1 - pe)


def boot_kappa(a, b, rng, b_: int = B) -> list:
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return [None, None]
    v = []
    for _ in range(b_):
        ix = rng.integers(0, len(a), len(a))
        k = cohen_kappa(a[ix], b[ix])
        if k is not None:
            v.append(k)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]


def weighted_auc(score, y, w, *, use_weights: bool = True) -> float | None:
    """Weighted ROC AUC: sum over positive-negative pairs of w_p w_n [s_p > s_n, ties 1/2] over the sum of w_p w_n."""
    s, y, w = np.asarray(score, float), np.asarray(y, int), np.asarray(w, float)
    if not use_weights:
        w = np.ones_like(w)
    p, q = y == 1, y == 0
    if not p.any() or not q.any():
        return None
    d = s[p][:, None] - s[q][None, :]
    ww = w[p][:, None] * w[q][None, :]
    return float((ww * ((d > 0) + 0.5 * (d == 0))).sum() / ww.sum())


def pairwise_recall(story, day, *, same_day: bool = True) -> float | None:
    """Share of pairs of decision posts (same decision day) that share a story. same_day=False (pairs across days"""
    d = pd.DataFrame({"story": story, "day": day if same_day else 0})
    tot = d.groupby("day").size()
    within = d.groupby(["day", "story"]).size()
    den = float((tot * (tot - 1) / 2).sum())
    return None if den == 0 else float((within * (within - 1) / 2).sum() / den)


def norm_label(v, *, normalise: bool = True) -> str:
    if v is None:
        return ""
    if not normalise:
        return str(v)
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return str(int(f)) if f.is_integer() else str(f)
    s = str(v).strip()
    try:
        f = float(s.replace(",", "."))
        return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s


def read_labels(path: Path, id_col: str, *, normalise: bool = True) -> pd.DataFrame:
    """id, label and note from the sheet named «labels», as Excel or another editor saved it. Labels: 1, 0, ? or empty."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(wb["labels"].iter_rows(values_only=True))
    wb.close()
    head = [None if h is None else str(h).strip() for h in rows[0]]
    ci, cl, cn = head.index(id_col), head.index("label"), head.index("note")
    out = []
    for r in rows[1:]:
        if r is None or ci >= len(r) or r[ci] is None:
            continue
        out.append({"id": str(r[ci]).strip(), "label": norm_label(r[cl] if cl < len(r) else None, normalise=normalise),
                    "note": "" if cn >= len(r) or r[cn] is None else str(r[cn])})
    d = pd.DataFrame(out, columns=["id", "label", "note"])
    if d["id"].duplicated().any():
        raise SystemExit(f"{path.name}: duplicated ids")
    bad = sorted(set(d["label"]) - set(LABELS) - {""})
    if bad:
        raise SystemExit(f"{path.name}: labels outside 1, 0, ?: {bad}")
    return d


CODEBOOK_LINKS = [
    "Codebook: do two posts report the same event?",
    "",
    "Each row shows two Telegram posts (text A and text B), their languages and the time between them in hours.",
    "Channel names are hidden on purpose. Read both texts in full, then choose one label in the column «label».",
    "",
    "1 = same event. Both posts report the same specific occurrence: one decision, statement, figure release,",
    "incident, meeting or announcement. Counts as 1: an exact or near copy; a translation (Kazakh and Russian);",
    "a shortened or longer retelling; a post that comments on the event while reporting it.",
    "",
    "0 = different events, even on the same topic. Examples: two different decisions or statements; the same",
    "routine series on different days (daily exchange rates, weekly prices); a general topic post next to a",
    "report of a specific event; two events of the same kind in different places.",
    "",
    "? = unsure. Use it only when the texts do not allow a decision (too short, cut off, or the event is unclear).",
    "",
    "Rules: judge from the two texts only; do not search for the posts; do not use the row order; a shared topic,",
    "shared words or a shared source are not enough for 1; one post may report several events: 1 if one of them",
    "is the event the other post reports. Use «note» for anything worth recording.",
]

CODEBOOK_DECISIONS = [
    "Codebook: does the post report or discuss the base-rate decision of the decision day?",
    "",
    "Each row is one Telegram post with its channel, its local time (Almaty) and the decision day it belongs to.",
    "On each decision day the National Bank announced its base-rate decision at 12:00 Almaty.",
    "",
    "1 = the post reports or discusses that day's decision: the decision itself, the rate level, the press",
    "release or press conference, reasons given, reactions, comments or forecasts that refer to this decision.",
    "0 = anything else, including other rates (deposit, mortgage, VAT, exchange rate), inflation news that does not",
    "refer to the decision, and posts about an earlier or later decision.",
    "? = unsure (use sparingly). Use «note» for anything worth recording.",
    "Label 1 only if the post reports or discusses the decision of the day shown in this column.",
]


def write_sheet(path: Path, frame: pd.DataFrame, codebook: list, widths: dict) -> None:
    import openpyxl
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "labels"
    cols = list(frame.columns) + ["label", "note"]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in frame.itertuples(index=False):
        ws.append(list(r) + [None, None])
    n = len(frame) + 1
    lab = openpyxl.utils.get_column_letter(cols.index("label") + 1)
    dv = DataValidation(type="list", formula1='"1,0,?"', allow_blank=True, showErrorMessage=True,
                        errorTitle="label", error="Use 1, 0 or ?")
    ws.add_data_validation(dv)
    dv.add(f"{lab}2:{lab}{n}")
    for name, w in widths.items():
        ws.column_dimensions[openpyxl.utils.get_column_letter(cols.index(name) + 1)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    cb = wb.create_sheet("codebook")
    for line in codebook:
        cb.append([line])
    cb.column_dimensions["A"].width = 120
    wb.save(path)


def load_mem(rb):
    """G1 posts in the G10 order (sorted by time), as g10_paraphrase.main reads them."""
    import news_score as ns
    mf = rb.OUTS / "g1" / "story_membership.parquet"
    if ns.sha256(mf) != "4a7ba07bd0eca3c49ed59cc886128ae5e9020ebcd0fc4c7469483b6e3d7709a7":
        raise SystemExit("G1 membership: SHA-256 differs from the record")
    mem = rb.pio.read_parquet(mf)
    mem["ts"] = pd.to_datetime(mem["ts"], utc=True)
    return mem.sort_values("ts").reset_index(drop=True)


def news_docs(ids: set) -> pd.DataFrame:
    """News posts built as in G10 (language, text), restricted to ids."""
    import news_score as ns
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    fr = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        assert dn["local_day"].min() >= ns.WINDOW[0] and dn["local_day"].max() <= ns.WINDOW[1]
        fr.append(dn[dn["doc_id"].isin(ids)][["doc_id", "language", "text"]])
    return pd.concat(fr, ignore_index=True)


def texts_for(rb, doc_ids: list) -> pd.Series:
    ids = set(doc_ids)
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "text"], filters=[("doc_id", "in", sorted(ids))])
    nd = news_docs(ids - set(v5["doc_id"]))
    t = pd.concat([v5, nd[["doc_id", "text"]]]).drop_duplicates("doc_id").set_index("doc_id")["text"]
    if not ids <= set(t.index):
        raise SystemExit("texts missing")
    return t


def neighbours(smoke: bool) -> int:
    import g10_paraphrase as g10
    import news_score as ns
    import r3_pairs as r3
    import run_r_block as rb
    idt = identity(smoke)
    if not smoke:
        require_clean(idt)
        if (OUT / "neighbours.npz").exists():
            raise SystemExit("neighbours.npz exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA), (r3.STORE, r3.STORE_SHA), (rb.OUTS / "g10" / "links.parquet", LINKS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 differs from the record")
    mem = load_mem(rb)
    if smoke:
        mem = mem[mem["local_day"] == ns.WINDOW[0]].reset_index(drop=True)
    news_ids = set(rb.pio.read_parquet(rb.NEWS, columns=["doc_id"])["doc_id"])
    is_news = mem["doc_id"].isin(news_ids).to_numpy()
    E = np.zeros((len(mem), 384), dtype=np.float32)
    st = r3.store_rows(mem.loc[~is_news, "doc_id"].tolist())
    if len(st) != int((~is_news).sum()):
        raise SystemExit("store rows missing for v5 posts")
    E[~is_news] = np.stack(st.reindex(mem.loc[~is_news, "doc_id"]).to_numpy())
    nd = news_docs(set(mem.loc[is_news, "doc_id"])).set_index("doc_id").loc[mem.loc[is_news, "doc_id"]].reset_index()
    t0 = time.time()
    E_news = r3.encode_docs(nd)
    sec = time.time() - t0
    E[is_news] = E_news
    v5p = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "language", "text"], filters=[("source", "==", "telegram_post")])
    pick = v5p.iloc[np.random.default_rng(g10.SEED_NULL).choice(len(v5p), size=r3.N_CONTROL, replace=False)]
    ctl = r3.control(pick, r3.store_rows(pick["doc_id"].tolist()), np.random.default_rng(g10.SEED_NULL + 1))
    res = {"label": "D27 neighbours (validation checks, descriptive)", "run": idt, "posts": int(len(mem)),
           "news_posts_encoded": int(is_news.sum()), "encode_seconds": round(sec, 1),
           "encode_seconds_per_post": round(sec / max(1, int(is_news.sum())), 4), "encoder_control": ctl}
    if ctl["share_within_store_tolerance"] < 1.0:
        print(json.dumps(res, default=str))
        raise SystemExit("encoder control failed")
    E = r3.norm(E.astype(np.float32))
    ts_h = ((mem["ts"] - mem["ts"].min()).dt.total_seconds() / 3600).to_numpy()
    chan = pd.factorize(mem["channel"])[0]
    thr, n_null = (TAU_RECORD, None) if smoke else g10.null_threshold(E, ts_h, chan)
    cp = candidate_pass(E, ts_h, chan)
    mine = mutual_pairs(cp["nn"], cp["best"], thr)
    g10_links = {(i, j) for i, j, _ in g10.mnn_edges(E, ts_h, chan, thr)}
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    lk = rb.pio.read_parquet(rb.OUTS / "g10" / "links.parquet")
    rec = {tuple(sorted((int(pos[a]), int(pos[b])))) for a, b in zip(lk["doc_a"], lk["doc_b"]) if a in pos.index and b in pos.index}
    res["guards"] = {"threshold": thr, "threshold_record": TAU_RECORD, "null_pairs": n_null, "null_pairs_record": NULL_PAIRS_RECORD,
                     "links_recomputed": len(mine), "links_g10_function": len(g10_links), "links_record_in_scope": len(rec),
                     "set_equal_to_g10_function": mine == g10_links, "set_equal_to_record": mine == rec}
    ok = thr == TAU_RECORD and n_null == NULL_PAIRS_RECORD and mine == g10_links == rec
    res["guards"]["passed"] = bool(ok)
    mp = margin_pass(E, ts_h, chan, cp["mk"])
    res["margin"] = {"posts_with_fewer_than_k": int((cp["kc"] < K_MARGIN).sum()), "posts_without_candidate": int((cp["kc"] == 0).sum()),
                     "posts_with_margin_neighbour": int((mp["nn"] >= 0).sum())}
    if smoke:
        res["guards_note"] = ("smoke subset: threshold, null count and record set are not comparable and not enforced; "
                              "the recomputed set must equal g10_paraphrase.mnn_edges on the same vectors")
        if mine != g10_links:
            print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
            raise SystemExit("smoke: candidate_pass differs from g10_paraphrase.mnn_edges")
        res["smoke_counts"] = {"mutual_links_at_record_tau_in_subset": len(mutual_pairs(cp["nn"], cp["best"], TAU_RECORD)),
                               "one_way_pairs_at_record_tau": len(one_way_pairs(cp["nn"], cp["best"], TAU_RECORD)),
                               "estimated_full_encode_minutes": round(res["encode_seconds_per_post"] * 28595 / 60, 1)}
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        return 0
    if not ok:
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        raise SystemExit("guard failed; nothing written")
    ni, nj = null_pairs(len(E), ts_h, chan)
    nc = np.concatenate([np.einsum("ij,ij->i", E[ni[a:a + 100_000]], E[nj[a:a + 100_000]]) for a in range(0, len(ni), 100_000)])
    if len(nc) != n_null or float(np.percentile(nc, g10.Q)) != thr:
        raise SystemExit("null draw differs from g10_paraphrase.null_threshold")
    nm = margin(nc, cp["mk"][ni], cp["mk"][nj])
    mthr = float(np.percentile(nm[np.isfinite(nm)], g10.Q))
    res["margin"].update({"null_pairs_with_margin": int(np.isfinite(nm).sum()), "threshold_margin": mthr})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "neighbours.npz", doc_id=mem["doc_id"].to_numpy(dtype="U"), news_doc_id=nd["doc_id"].to_numpy(dtype="U"),
             E_news=E_news, nn=cp["nn"], best=cp["best"], mk=cp["mk"], kc=cp["kc"], mnn=mp["nn"], mbest=mp["best"],
             null_i=ni, null_j=nj, null_cos=nc, null_margin=nm, thr=thr, mthr=mthr)
    res["npz_sha256"] = ns.sha256(OUT / "neighbours.npz")
    (OUT / "neighbours.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("posts", "news_posts_encoded", "encode_seconds", "encoder_control", "guards", "npz_sha256")}, default=str))
    return 0


def load_neighbours(rb):
    import news_score as ns
    meta = json.loads((OUT / "neighbours.json").read_text(encoding="utf-8"))
    if ns.sha256(OUT / "neighbours.npz") != meta["npz_sha256"] or not meta["guards"]["passed"]:
        raise SystemExit("neighbours.npz differs from its record or its guards did not pass")
    z = np.load(OUT / "neighbours.npz")
    mem = load_mem(rb)
    if not (mem["doc_id"].to_numpy(dtype="U") == z["doc_id"]).all():
        raise SystemExit("post order differs from neighbours.npz")
    return mem, z, meta


def languages(rb, doc_ids) -> pd.Series:
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "language"], filters=[("source", "==", "telegram_post")])
    n = rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "language"])
    lang = pd.concat([v5, n]).drop_duplicates("doc_id").set_index("doc_id")["language"]
    return lang.reindex(doc_ids)


def link_populations(rb, mem: pd.DataFrame, z) -> pd.DataFrame:
    """Discovery pairs of S1 to S5 with cosine and margin; cell X = one post kz, the other ru."""
    nn, best, mk, thr = z["nn"], z["best"], z["mk"], float(z["thr"])
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    lk = rb.pio.read_parquet(rb.OUTS / "g10" / "links.parquet")
    a, b = pos[lk["doc_a"]].to_numpy(), pos[lk["doc_b"]].to_numpy()
    rows = [pd.DataFrame({"i": np.minimum(a, b), "j": np.maximum(a, b), "cosine": lk["cosine"].to_numpy(), "linked": True})]
    s4 = sorted(p for p in mutual_pairs(nn, best, S4_LOW) if best[p[0]] < thr)
    s5 = sorted(one_way_pairs(nn, best, thr))
    rows.append(pd.DataFrame({"i": [p[0] for p in s4], "j": [p[1] for p in s4], "cosine": [best[p[0]] for p in s4], "linked": False, "s": "S4"}))
    rows.append(pd.DataFrame({"i": [p[0] for p in s5], "j": [p[1] for p in s5],
                              "cosine": [best[p[0]] if nn[p[0]] == p[1] else best[p[1]] for p in s5], "linked": False, "s": "S5"}))
    P = pd.concat(rows, ignore_index=True)
    c = P["cosine"].to_numpy()
    P.loc[P["linked"], "s"] = np.select([c >= EDGES[0], c >= EDGES[1]], ["S1", "S2"], "S3")[P["linked"].to_numpy()]
    P["margin"] = margin(c, mk[P["i"]], mk[P["j"]])
    P["doc_a"], P["doc_b"] = mem["doc_id"].to_numpy()[P["i"]], mem["doc_id"].to_numpy()[P["j"]]
    sw = P["doc_a"] > P["doc_b"]
    P.loc[sw, ["doc_a", "doc_b"]] = P.loc[sw, ["doc_b", "doc_a"]].to_numpy()
    day = mem["local_day"].to_numpy()
    P["discovery"] = np.minimum(day[P["i"]], day[P["j"]]) <= rb.DISC_END
    lang = languages(rb, mem["doc_id"]).to_numpy()
    la, lb = lang[P["i"]], lang[P["j"]]
    P["lang_pair"] = ["-".join(sorted((str(x), str(y)))) for x, y in zip(la, lb)]
    P["cell"] = np.where(P["lang_pair"] == "kz-ru", "X", "Y")
    story = mem["story"].to_numpy()
    P["same_copy_group"] = story[P["i"]] == story[P["j"]]
    return P.sort_values(["doc_a", "doc_b"]).reset_index(drop=True)


def draw_links(P: pd.DataFrame, rng) -> pd.DataFrame:
    out = []
    for s in STRATA:
        X = P[(P["s"] == s) & (P["cell"] == "X")]
        Y = P[(P["s"] == s) & (P["cell"] == "Y")]
        nx = min(PER_CELL, len(X))
        ny = min(PER_STRATUM - nx, len(Y))
        nx = min(len(X), PER_STRATUM - ny)
        for D, k in ((X, nx), (Y, ny)):
            out.append(D.iloc[np.sort(rng.choice(len(D), size=k, replace=False))])
    return pd.concat(out, ignore_index=True)


def assign_mates(base: pd.DataFrame, mates: pd.DataFrame, *, nearest: bool = True) -> pd.Series:
    """Decision day of each story mate (D28): that of the candidate of its component nearest in time, the earlier
    decision day on a tie. nearest=False (the earliest decision day of the component) is the planted broken version."""
    m = mates[["doc_id", "hstory", "ts"]].merge(base[["hstory", "ts", "decision_day"]].rename(columns={"ts": "ts_c"}), on="hstory")
    m["gap"] = (m["ts"] - m["ts_c"]).abs() if nearest else pd.Timedelta(0)
    return m.sort_values(["doc_id", "gap", "decision_day"]).groupby("doc_id")["decision_day"].first()


def decision_candidates(rb, mem: pd.DataFrame) -> pd.DataFrame:
    import h_stories as hs
    import r2_base_rate as br
    hm = hs.story_posts(rb).set_index("doc_id")
    mem = mem.assign(hstory=hm.loc[mem["doc_id"], "hstory"].to_numpy())
    loc = mem["ts"].dt.tz_convert(LOCAL_TZ)
    mem = mem.assign(local_time=loc.dt.strftime("%Y-%m-%d %H:%M"), lday=loc.dt.strftime("%Y-%m-%d"),
                     minute=loc.dt.hour * 60 + loc.dt.minute)
    rows = []
    for d in DECISION_DAYS:
        win = mem[(mem["lday"] == d) & (mem["minute"] >= 12 * 60)]
        t = texts_for(rb, win["doc_id"].tolist())
        kw = win["doc_id"].map(lambda x: br.matches(t[x])).to_numpy(bool)
        first = (win["minute"] < 12 * 60 + FIRST_MINUTES).to_numpy()
        rows.append(win[kw | first].assign(in_keywords=kw[kw | first], in_first_minutes=first[kw | first], story_mate=False, decision_day=d))
    base = pd.concat(rows, ignore_index=True)
    if base["doc_id"].duplicated().any():
        raise SystemExit("a post is a candidate for two decision days")
    mates = mem[mem["hstory"].isin(base["hstory"]) & ~mem["doc_id"].isin(base["doc_id"])]
    mt = texts_for(rb, mates["doc_id"].tolist()) if len(mates) else pd.Series(dtype=object)
    mates = mates.assign(in_keywords=[bool(br.matches(mt[x])) for x in mates["doc_id"]], in_first_minutes=False, story_mate=True)
    mates = mates.assign(decision_day=assign_mates(base, mates).reindex(mates["doc_id"]).to_numpy())
    C = pd.concat([base, mates], ignore_index=True)
    if C["doc_id"].duplicated().any() or C["decision_day"].isna().any():
        raise SystemExit("decision-day assignment failed")
    C["decision_days_in_story"] = base.groupby("hstory")["decision_day"].nunique().reindex(C["hstory"]).to_numpy()
    t0 = mem.groupby("hstory")["ts"].min()
    C["within_48h_of_story_start"] = (C["ts"] <= t0.reindex(C["hstory"]).to_numpy() + pd.Timedelta(hours=WINDOW_H)).to_numpy()
    return C


def sheets() -> int:
    import news_score as ns
    import run_r_block as rb
    idt = identity(False)
    require_clean(idt)
    targets = [OUT / f for f in ("labelling_sheet_links.xlsx", "labelling_sheet_links_second.xlsx", "labelling_sheet_decisions.xlsx",
                                 "key_links.csv", "key_decisions.csv", "sheets.json")]
    if any(p.exists() for p in targets):
        raise SystemExit("sheet outputs exist; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 differs from the record")
    mem, z, meta = load_neighbours(rb)
    rs = streams()
    P = link_populations(rb, mem, z)
    D = P[P["discovery"]]
    pop = {f"{s}|{c}": int(((D["s"] == s) & (D["cell"] == c)).sum()) for s in STRATA for c in ("X", "Y")}
    comp = {s: D.loc[(D["s"] == s) & (D["cell"] == "Y"), "lang_pair"].value_counts().to_dict() for s in STRATA}
    L = draw_links(D, rs["sample"])
    sec = pd.concat([x.iloc[np.sort(rs["second"].choice(len(x), size=min(SECOND_PER_STRATUM, len(x)), replace=False))]
                     for x in (L[L["s"] == s] for s in STRATA)])
    order = rs["link_order"].permutation(len(L))
    swap = rs["link_order"].random(len(L)) < 0.5
    L = L.assign(swap=swap).iloc[order].reset_index(drop=True)
    L["pair_id"] = [f"L{k + 1:03d}" for k in range(len(L))]
    L["in_second"] = L.set_index(["doc_a", "doc_b"]).index.isin(sec.set_index(["doc_a", "doc_b"]).index)
    L["sheet_a"] = np.where(L["swap"], L["doc_b"], L["doc_a"])
    L["sheet_b"] = np.where(L["swap"], L["doc_a"], L["doc_b"])
    txt = texts_for(rb, list(L["sheet_a"]) + list(L["sheet_b"]))
    lang = languages(rb, list(txt.index))
    th = ((mem["ts"] - mem["ts"].min()).dt.total_seconds() / 3600).set_axis(mem["doc_id"])
    F = pd.DataFrame({"pair_id": L["pair_id"], "text A": txt[L["sheet_a"]].to_numpy(), "text B": txt[L["sheet_b"]].to_numpy(),
                      "language A": lang[L["sheet_a"]].to_numpy(), "language B": lang[L["sheet_b"]].to_numpy(),
                      "time gap (hours)": np.round(np.abs(th[L["sheet_a"]].to_numpy() - th[L["sheet_b"]].to_numpy()), 1)})
    widths = {"pair_id": 9, "text A": 70, "text B": 70, "language A": 10, "language B": 10, "time gap (hours)": 10, "label": 8, "note": 30}
    OUT.mkdir(parents=True, exist_ok=True)
    write_sheet(OUT / "labelling_sheet_links.xlsx", F, CODEBOOK_LINKS, widths)
    F2 = F[L["in_second"].to_numpy()]
    F2 = F2.iloc[rs["link_order"].permutation(len(F2))]
    write_sheet(OUT / "labelling_sheet_links_second.xlsx", F2, CODEBOOK_LINKS, widths)
    L.rename(columns={"s": "stratum"})[["pair_id", "stratum", "cell", "lang_pair", "cosine", "margin", "sheet_a", "sheet_b",
                                         "in_second", "same_copy_group"]].to_csv(OUT / "key_links.csv", index=False)
    C = decision_candidates(rb, mem)
    C = C.iloc[rs["decision_order"].permutation(len(C))].reset_index(drop=True)
    C["post_id"] = [f"D{k + 1:04d}" for k in range(len(C))]
    ct = texts_for(rb, C["doc_id"].tolist())
    FD = pd.DataFrame({"post_id": C["post_id"], "channel": C["channel"], "decision day": C["decision_day"],
                       "local time": C["local_time"], "text": ct[C["doc_id"]].to_numpy()})
    write_sheet(OUT / "labelling_sheet_decisions.xlsx", FD, CODEBOOK_DECISIONS,
                {"post_id": 9, "channel": 18, "decision day": 12, "local time": 17, "text": 90, "label": 8, "note": 30})
    C[["post_id", "doc_id", "decision_day", "channel", "host", "local_time", "hstory", "in_keywords", "in_first_minutes",
       "story_mate", "within_48h_of_story_start", "decision_days_in_story"]].to_csv(OUT / "key_decisions.csv", index=False)
    rep = {"label": "D27 sheets (validation checks, descriptive)", "run": idt, "neighbours_npz_sha256": meta["npz_sha256"],
           "discovery_population": pop, "cell_Y_composition": comp,
           "population_same_copy_group": {s: int(D.loc[D["s"] == s, "same_copy_group"].sum()) for s in STRATA},
           "window_population": {s: int((P["s"] == s).sum()) for s in STRATA},
           "drawn_per_stratum_and_cell": {f"{a}|{b}": int(v) for (a, b), v in L.groupby(["s", "cell"]).size().items()},
           "second_per_stratum": L[L["in_second"]].groupby("s").size().to_dict(),
           "decision_rows_per_day": C.groupby("decision_day").size().to_dict(),
           "stories_with_candidates_of_two_or_more_days": int(C.loc[C["decision_days_in_story"] > 1, "hstory"].nunique()),
           "rows_in_such_stories": int((C["decision_days_in_story"] > 1).sum()),
           "decision_rows_by_source": {"keyword_match_in_window": int((~C["story_mate"] & C["in_keywords"]).sum()),
                                       "first_minutes_only": int((~C["story_mate"] & ~C["in_keywords"]).sum()),
                                       "story_mates": int(C["story_mate"].sum())},
           "files": {p.name: ns.sha256(p) for p in targets[:5]}}
    (OUT / "sheets.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("discovery_population", "cell_Y_composition", "population_same_copy_group", "drawn_per_stratum_and_cell",
                                          "second_per_stratum", "decision_rows_per_day", "stories_with_candidates_of_two_or_more_days",
                                          "rows_in_such_stories", "decision_rows_by_source")}, ensure_ascii=False, indent=1))
    return 0


def check2() -> int:
    import d24_h1_availability as d24
    import h1_mass_first as h1
    import h_stories as hs
    import news_score as ns
    import run_r_block as rb
    idt = identity(False)
    require_clean(idt)
    out = OUT / "check2.json"
    if out.exists():
        raise SystemExit("check2.json exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA), (rb.OUTS / "h" / "h1_discovery.json", d24.H1_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 differs from the record")
    rec = json.loads((rb.OUTS / "h" / "h1_discovery.json").read_text(encoding="utf-8"))["H1_primary"]
    posts, com, _ = rb.load()
    mem = hs.story_posts(rb)
    g1 = load_mem(rb).set_index("doc_id")["story"]
    pk = posts.dropna(subset=["doc_id"]).set_index("doc_id")
    mem = mem[mem["doc_id"].isin(pk.index)].copy()
    mem["key"] = list(zip(pk.loc[mem["doc_id"], "channel"], pk.loc[mem["doc_id"], "id"]))
    mem["in_span"] = pk.loc[mem["doc_id"], "in_span"].to_numpy()
    mem["language"] = pk.loc[mem["doc_id"], "language"].to_numpy()
    C = com[["key", "ts", "channel"]]
    versions = {"A_near_copies_only": mem.assign(hstory=pd.factorize(g1.loc[mem["doc_id"]].to_numpy())[0]), "B_recorded": mem}
    res = {"label": "D27 Check 2: what paraphrase links add (descriptive, no labels)", "run": idt, "parts": {}}
    h1a = None
    for name, m in versions.items():
        S, c = hs.story_table(m, C)
        P = m.assign(t0=m.groupby("hstory")["ts"].transform("min"))
        P = P[P["ts"] <= P["t0"] + hs.H48]
        lg = P.groupby("hstory")["language"].agg(lambda s: {"kz", "ru"} <= set(s))
        fhc = d24.first_had_comments(P).reindex(S.index)
        S = S.assign(kz_ru=lg.reindex(S.index).to_numpy(), part=S["day0"].map(rb.part), closed=~fhc.astype(bool))
        S = S[~S["excl"]]
        T = hs.h1_shares(S, c)
        T = T[T["comments"] > 0]
        G = T[h1.gov_or_news_first(T["first_layer"])]
        G = G.assign(part=G["day0"].map(rb.part))
        cb = c[(c["host"] == "blogger") & c["hstory"].isin(S.index[S["closed"]])]
        cb = cb.assign(part=S.loc[cb["hstory"], "part"].to_numpy())
        for part in ("discovery", "check"):
            s = S[S["part"] == part]
            g = G[G["part"] == part]
            res["parts"].setdefault(part, {})[name] = {
                "stories": int(len(s)), "stories_2plus_posts": int((s["n_posts"] >= 2).sum()),
                "stories_kz_and_ru": int(s["kz_ru"].sum()), "stories_news_and_blogger": int((s["has_news"] & s["has_blogger"]).sum()),
                "stories_h1": int(len(g)), "comments_in_h1_stories": int(g["comments"].sum()),
                "comments_under_blogger_posts_in_stories_opened_by_closed_comment_channels": int((cb["part"] == part).sum())}
        disc = G[G["part"] == "discovery"]["share_before_first_blogger"]
        if name == "B_recorded":
            pr = h1.primary(disc, boot=False)
            if pr["stories"] != rec["stories"] or abs(pr["median_share"] - rec["median_share"]) > 1e-12:
                raise SystemExit("recorded H1 not reproduced by version B")
            res["guard_h1_discovery_reproduced"] = {"stories": pr["stories"], "median_share": pr["median_share"]}
        else:
            pa = h1.primary(disc, boot=False)
            h1a = {"stories": pa["stories"], "median_share": pa["median_share"], "note": "descriptive; no p, no interval"}
    res["h1_discovery_version_A"] = h1a
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("parts", "guard_h1_discovery_reproduced", "h1_discovery_version_A")}, ensure_ascii=False, indent=1))
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


def arg(name: str) -> Path:
    if name not in sys.argv:
        raise SystemExit(f"{name} is required")
    return Path(sys.argv[sys.argv.index(name) + 1]).expanduser()


def copy_group_breakdown(d: pd.DataFrame, pop_total: dict, pop_same: dict, *, exclude_same: bool = True) -> dict:
    """S1 to S3, descriptive: share of same-event pairs among all drawn links and among links whose posts are not in one
    near-copy group (what rule (1) adds beyond near-copies), n and Wilson 95 %, and the population share of such links.
    """
    out = {}
    for s in LINKED:
        x = d[(d["stratum"] == s) & d["label"].isin(["0", "1"])]
        r = {"population_share_not_same_copy_group": None if pop_total[s] == 0 else 1 - pop_same[s] / pop_total[s]}
        for nm, y in (("all", x), ("not_same_copy_group", x[~x["same_copy_group"].astype(bool)] if exclude_same else x)):
            k = int((y["label"] == "1").sum())
            r[nm] = {"n": len(y), "share_same_event": None if len(y) == 0 else k / len(y), "wilson95": wilson(k, len(y))}
        out[s] = r
    return out


def note_tag(note, tag: str, *, bounded: bool = True) -> bool:
    """A note carries a tag of the written clarifications (case ignored, not inside a longer word)."""
    n = str(note or "").lower()
    if not bounded:
        return tag in n
    import re
    return re.search(rf"(?<![a-z]){re.escape(tag)}(?![a-z])", n) is not None


def link_note_sensitivity(d: pd.DataFrame, pop: dict) -> dict:
    """Descriptive: rule (1) precision and per-stratum shares without the pairs whose note carries a tag (each tag, and
    any of them), with the unsure bounds; point estimates only."""
    def rule1(x, unsure=None):
        x = x.copy()
        if unsure is not None:
            x.loc[x["label"] == "?", "label"] = unsure
        x = x[x["label"].isin(["0", "1"])]
        return weighted_share({f"{s}|{c}": (x.loc[(x["stratum"] == s) & (x["cell"] == c), "label"] == "1").to_numpy(int)
                               for s in LINKED for c in ("X", "Y")}, pop)
    out = {}
    for tag in LINK_NOTE_TAGS + ("any",):
        m = d["note"].map(lambda n: any(note_tag(n, t) for t in LINK_NOTE_TAGS) if tag == "any" else note_tag(n, tag)).to_numpy(bool)
        x = d[~m]
        y = x[x["label"].isin(["0", "1"])]
        out[tag] = {"pairs_left_out": int(m.sum()),
                    "left_out_by_stratum_and_label": {f"{a}|{b}": int(v) for (a, b), v in d[m].groupby(["stratum", "label"]).size().items()},
                    "rule1_precision_without": rule1(x), "bound_unsure_as_0": rule1(x, "0"), "bound_unsure_as_1": rule1(x, "1"),
                    "share_same_event_without": {s: {"n": int((y["stratum"] == s).sum()),
                                                     "share": None if (y["stratum"] == s).sum() == 0 else float((y.loc[y["stratum"] == s, "label"] == "1").mean())}
                                                 for s in STRATA}}
    return out


def kappa_block(K: pd.DataFrame, lab: pd.DataFrame, sec: pd.DataFrame, rs) -> dict:
    j = lab.rename(columns={"label": "a"})[["id", "a"]].merge(sec.rename(columns={"label": "b"})[["id", "b"]], on="id")
    j = j.merge(K[["pair_id", "cell"]], left_on="id", right_on="pair_id")
    both = j[j["a"].isin(["0", "1"]) & j["b"].isin(["0", "1"])]
    return {"pairs_second_sheet": len(sec), "pairs_both_0_1": len(both), "agreement": None if len(both) == 0 else float((both["a"] == both["b"]).mean()),
            "kappa": cohen_kappa(both["a"].astype(int), both["b"].astype(int)),
            "ci95_boot": boot_kappa(both["a"].astype(int), both["b"].astype(int), rs["boot_kappa"]),
            "by_cell": {c: {"pairs": int((both["cell"] == c).sum()), "kappa": cohen_kappa(both.loc[both["cell"] == c, "a"].astype(int),
                                                                                          both.loc[both["cell"] == c, "b"].astype(int))}
                        for c in ("X", "Y")}}


def check1(K: pd.DataFrame, lab: pd.DataFrame, sec: pd.DataFrame | None, pop: dict, rs, pop_same: dict | None = None) -> dict:
    d = K.merge(lab.rename(columns={"id": "pair_id"}), on="pair_id")
    out = {"labels": d["label"].value_counts().to_dict(), "per_stratum": {}, "per_stratum_and_cell": {}}
    for s in STRATA:
        x = d[d["stratum"] == s]
        y = x[x["label"].isin(["0", "1"])]
        k, n, q = int((y["label"] == "1").sum()), len(y), int((x["label"] == "?").sum())
        out["per_stratum"][s] = {"n_drawn": len(x), "n_labelled_0_1": n, "unsure": q, "unlabelled": int((x["label"] == "").sum()),
                                 "share_same_event": None if n == 0 else k / n, "wilson95": wilson(k, n),
                                 "bound_unsure_as_0": None if n + q == 0 else k / (n + q),
                                 "bound_unsure_as_1": None if n + q == 0 else (k + q) / (n + q)}
        for c in ("X", "Y"):
            yc = y[y["cell"] == c]
            kc = int((yc["label"] == "1").sum())
            out["per_stratum_and_cell"][f"{s}|{c}"] = {"population": pop[f"{s}|{c}"], "n_labelled_0_1": len(yc),
                                                       "share_same_event": None if len(yc) == 0 else kc / len(yc), "wilson95": wilson(kc, len(yc))}

    def cells(strata, cell_set, unsure=None):
        dd = d.copy()
        if unsure is not None:
            dd.loc[dd["label"] == "?", "label"] = unsure
        dd = dd[dd["label"].isin(["0", "1"])]
        return {f"{s}|{c}": (dd.loc[(dd["stratum"] == s) & (dd["cell"] == c), "label"] == "1").to_numpy(int)
                for s in strata for c in cell_set}
    for nm, cs in (("all_cells", ("X", "Y")), ("cell_X_kz_ru", ("X",)), ("cell_Y_other", ("Y",))):
        cl = cells(LINKED, cs)
        out.setdefault("rule1_precision", {})[nm] = {
            "estimate": weighted_share(cl, pop), "ci95_boot": boot_weighted_share(cl, pop, rs["boot_rule1"]),
            "bound_unsure_as_0": weighted_share(cells(LINKED, cs, "0"), pop), "bound_unsure_as_1": weighted_share(cells(LINKED, cs, "1"), pop),
            "population": int(sum(pop[k] for k in cl)), "population_cells_without_labels": [k for k, v in cl.items() if len(v) == 0]}
        for s in ("S4", "S5"):
            cl = cells((s,), cs)
            out.setdefault("left_out_same_event_share", {}).setdefault(s, {})[nm] = {
                "estimate": weighted_share(cl, pop), "ci95_boot": boot_weighted_share(cl, pop, rs["boot_s4_s5"]),
                "bound_unsure_as_0": weighted_share(cells((s,), cs, "0"), pop), "bound_unsure_as_1": weighted_share(cells((s,), cs, "1"), pop),
                "population": int(sum(pop[k] for k in cl))}
    if pop_same is not None:
        out["rule1_by_copy_group"] = copy_group_breakdown(d, {s: pop[f"{s}|X"] + pop[f"{s}|Y"] for s in LINKED}, pop_same)
    out["note_sensitivity"] = link_note_sensitivity(d, pop)
    if sec is not None:
        out["kappa"] = kappa_block(K, lab, sec, rs)
    return out


def check3(KD: pd.DataFrame, lab: pd.DataFrame) -> dict:
    d = KD.merge(lab.rename(columns={"id": "post_id"}), on="post_id")
    out = {"labels": d["label"].value_counts().to_dict(), "per_day": {}}
    comp_size = KD.groupby("hstory").size()
    for day, x in list(d.groupby("decision_day")) + [("total", d)]:
        dec = x[x["label"] == "1"]
        sz = dec.groupby("hstory").size()
        inside = d[d["hstory"] == sz.idxmax()] if len(sz) else d.iloc[:0]
        r = {"decision_posts": int(len(dec)), "stories": int(len(sz)),
             "share_in_largest_story": None if len(dec) == 0 else float(sz.max() / len(dec)),
             "largest_story_tied": bool(len(sz) > 1 and sz.sort_values().iloc[-1] == sz.sort_values().iloc[-2]),
             "singletons": int((comp_size.reindex(dec["hstory"]).to_numpy() == 1).sum()),
             "pairwise_recall": pairwise_recall(dec["hstory"], dec["decision_day"]),
             "non_decision_posts_in_largest_story": None if len(dec) == 0 else int((inside["label"] == "0").sum()),
             "unsure_posts_in_largest_story": None if len(dec) == 0 else int((inside["label"] == "?").sum()),
             "decision_posts_missed_by_keywords": int((~dec["in_keywords"].astype(bool)).sum()),
             "decision_posts_outside_story_48h": int((~dec["within_48h_of_story_start"].astype(bool)).sum()),
             "decision_posts_in_stories_spanning_two_or_more_days": int((dec["decision_days_in_story"] > 1).sum()),
             "unsure": int((x["label"] == "?").sum()), "unlabelled": int((x["label"] == "").sum())}
        if day == "total":
            for k in ("share_in_largest_story", "largest_story_tied", "non_decision_posts_in_largest_story", "unsure_posts_in_largest_story"):
                r.pop(k)
        out["per_day"][day] = r
    return out


def decision_note_sensitivity(KD: pd.DataFrame, lab: pd.DataFrame) -> dict:
    """Descriptive: Check 3 with the rows whose note carries a tag counted as 1 and as 0 (each tag, and any of them)."""
    keep = ("decision_posts", "stories", "share_in_largest_story", "pairwise_recall", "singletons")
    out = {}
    for tag in DECISION_NOTE_TAGS + ("any",):
        m = lab["note"].map(lambda n: any(note_tag(n, t) for t in DECISION_NOTE_TAGS) if tag == "any" else note_tag(n, tag)).to_numpy(bool)
        r = {"rows": int(m.sum()), "rows_by_label": lab.loc[m, "label"].value_counts().to_dict()}
        for forced in ("1", "0"):
            x = lab.copy()
            x.loc[m, "label"] = forced
            r[f"counted_as_{forced}"] = {day: {k: v for k, v in res.items() if k in keep} for day, res in check3(KD, x)["per_day"].items()}
        out[tag] = r
    return out


def check4(rb, K: pd.DataFrame, lab: pd.DataFrame, pop: dict) -> dict:
    mem, z, _ = load_neighbours(rb)
    ml = mutual_pairs(z["mnn"], z["mbest"], float(z["mthr"]))
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    lk = rb.pio.read_parquet(rb.OUTS / "g10" / "links.parquet")
    cl = {tuple(sorted((int(pos[a]), int(pos[b])))) for a, b in zip(lk["doc_a"], lk["doc_b"])}
    day = mem["local_day"].to_numpy()
    disc = {p for p in ml | cl if min(day[p[0]], day[p[1]]) <= rb.DISC_END}
    d = K.merge(lab.rename(columns={"id": "pair_id"}), on="pair_id")
    d["pair"] = [tuple(sorted((int(pos[a]), int(pos[b])))) for a, b in zip(d["sheet_a"], d["sheet_b"])]
    d["margin_rule"] = d["pair"].isin(ml)
    d["cosine_rule"] = d["stratum"].isin(LINKED)
    y = d[d["label"].isin(["0", "1"])]
    n = y.groupby(["stratum", "cell"]).size()
    w = [pop[f"{s}|{c}"] / n[(s, c)] for s, c in zip(y["stratum"], y["cell"])]
    diff = d[d["margin_rule"] != d["cosine_rule"]]
    return {"margin_threshold": float(z["mthr"]), "links_margin_window": len(ml), "links_cosine_window": len(cl),
            "both_window": len(ml & cl), "margin_only_window": len(ml - cl), "cosine_only_window": len(cl - ml),
            "links_margin_discovery": len(ml & disc), "links_cosine_discovery": len(cl & disc), "both_discovery": len(ml & cl & disc),
            "weighted_auc_cosine": weighted_auc(y["cosine"], y["label"].astype(int), w),
            "weighted_auc_margin": weighted_auc(y["margin"], y["label"].astype(int), w),
            "labelled_pairs_for_auc": len(y),
            "rules_differ": {"cosine_only": diff[diff["cosine_rule"]]["label"].value_counts().to_dict(),
                             "margin_only": diff[diff["margin_rule"]]["label"].value_counts().to_dict(),
                             "by_stratum": {f"{a}|{b}": int(v) for (a, b), v in diff.groupby(["stratum", "label"]).size().items()}}}


def report() -> int:
    import run_r_block as rb
    idt = identity(False)
    require_clean(idt)
    out = OUT / "report_checks.json"
    if out.exists():
        raise SystemExit("report_checks.json exists; never overwritten")
    sh = json.loads((OUT / "sheets.json").read_text(encoding="utf-8"))
    import news_score as ns
    for f, h in sh["files"].items():
        if f.startswith("key_") and ns.sha256(OUT / f) != h:
            raise SystemExit(f"{f}: SHA-256 differs from sheets.json")
    K = pd.read_csv(OUT / "key_links.csv", dtype={"pair_id": str})
    KD = pd.read_csv(OUT / "key_decisions.csv", dtype={"post_id": str, "hstory": int})
    no_kappa = "--no-kappa" in sys.argv
    lab = read_labels(arg("--links"), "pair_id")
    sec = None if no_kappa else read_labels(arg("--second"), "pair_id")
    dl = read_labels(arg("--decisions"), "post_id")
    if set(lab["id"]) != set(K["pair_id"]) or (sec is not None and not set(sec["id"]) <= set(K["pair_id"])) or set(dl["id"]) != set(KD["post_id"]):
        raise SystemExit("ids in the returned sheets differ from the keys")
    rs = streams()
    res = {"label": "D27 Checks 1, 3, 4 (descriptive)" + ("; kappa in its own file" if no_kappa else ""), "run": idt,
           "inputs": {p.name: ns.sha256(p) for p in ([arg("--links")] + ([] if no_kappa else [arg("--second")]) + [arg("--decisions")])},
           "check1": check1(K, lab, sec, sh["discovery_population"], rs, sh["population_same_copy_group"]), "check3": check3(KD, dl),
           "check3_note_sensitivity": decision_note_sensitivity(KD, dl)}
    if "--no-check4" not in sys.argv:
        res["check4"] = check4(rb, K, lab, sh["discovery_population"])
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


def kappa_only() -> int:
    import news_score as ns
    idt = identity(False)
    require_clean(idt)
    out = OUT / "kappa_checks.json"
    if out.exists():
        raise SystemExit("kappa_checks.json exists; never overwritten")
    K = pd.read_csv(OUT / "key_links.csv", dtype={"pair_id": str})
    lab, sec = read_labels(arg("--links"), "pair_id"), read_labels(arg("--second"), "pair_id")
    if set(lab["id"]) != set(K["pair_id"]) or not set(sec["id"]) <= set(K["pair_id"]):
        raise SystemExit("ids in the returned sheets differ from the key")
    res = {"label": "D27 Check 1 kappa (descriptive)", "run": idt, "inputs": {p.name: ns.sha256(p) for p in (arg("--links"), arg("--second"))},
           "kappa": kappa_block(K, lab, sec, streams())}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


def main() -> int:
    if "--neighbours" in sys.argv:
        return neighbours("--smoke" in sys.argv)
    if "--sheets" in sys.argv:
        return sheets()
    if "--check2" in sys.argv:
        return check2()
    if "--report" in sys.argv:
        return report()
    if "--kappa" in sys.argv:
        return kappa_only()
    raise SystemExit("mode: --neighbours [--smoke] | --sheets | --check2 | --report --links F [--second F | --no-kappa] --decisions F"
                     " | --kappa --links F --second F")


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
