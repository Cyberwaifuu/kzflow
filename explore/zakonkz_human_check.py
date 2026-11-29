# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

CLASSES = (-1, 0, 1)
B, SEED = 9999, 20261212
SHEET_SHA = "bdd0fd729e48a3b95a911310b8fc3a8b2dc70c9a7627379dc62ca104aef5f4e2"
KEY_SHA = "d1f9ce8dd6421d80c704d4631bd231e6388505d4a40cb722bbf7b0064612643d"
PARTNER = re.compile(r"партн[её]рский\s+материал|серіктестік\s+материал", re.I)
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


EXPECTED = {"tone": {-1: 2, 0: 91, 1: 7}, "doubt": 4}


def sheet_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS)]


def label_sheet(path: Path) -> tuple[str, list[list[str]]]:
    """The one sheet whose header row has item, tone and doubt (case-insensitive)."""
    hits = []
    for name in sheet_names(path):
        rows = read_xlsx(path, name)
        if rows and {"item", "tone", "doubt"} <= {h.strip().lower() for h in rows[0]}:
            hits.append((name, rows))
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} sheets have item, tone and doubt headers, not 1")
    return hits[0]


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path, sheet: str) -> list[list[str]]:
    """Rows of one sheet as strings (shared, inline and plain values); standard library only."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rid = next(s.get(RNS) for s in wb.find("m:sheets", NS) if s.get("name") == sheet)
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels if r.get("Id") == rid)
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        rows = []
        for r in ET.fromstring(z.read(target)).find("m:sheetData", NS).findall("m:row", NS):
            cells = {}
            for c in r.findall("m:c", NS):
                t, v = c.get("t"), c.find("m:v", NS)
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
                else:
                    val = v.text if v is not None and v.text is not None else ""
                cells[_col(c.get("r"))] = val
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
        return rows


def to_tone(s: str) -> int:
    v = float(str(s).strip().replace("−", "-").replace("+", ""))
    if v not in (-1.0, 0.0, 1.0):
        raise ValueError(f"tone {s!r}")
    return int(v)


def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == k) * np.mean(b == k) for k in CLASSES))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def gwet_ac1(a, b, *, cohen_pe: bool = False) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    if cohen_pe:
        pe = float(sum(np.mean(a == k) * np.mean(b == k) for k in CLASSES))
    else:
        pi = [(np.mean(a == k) + np.mean(b == k)) / 2 for k in CLASSES]
        pe = float(sum(p * (1 - p) for p in pi) / (len(CLASSES) - 1))
    return (po - pe) / (1 - pe)


def agreement(h, m) -> dict:
    h, m = np.asarray(h), np.asarray(m)
    tab = pd.crosstab(pd.Categorical(h, CLASSES), pd.Categorical(m, CLASSES), dropna=False)
    return {"n": int(len(h)), "percent_agreement": float(np.mean(h == m)), "cohen_kappa": kappa(h, m), "gwet_ac1": gwet_ac1(h, m),
            "confusion_rows_human_cols_model": {str(i): {str(j): int(tab.loc[i, j]) for j in CLASSES} for i in CLASSES},
            "human_counts": {str(k): int(np.sum(h == k)) for k in CLASSES}, "model_counts": {str(k): int(np.sum(m == k)) for k in CLASSES}}


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None


def part_a(P: pd.DataFrame) -> dict:
    res = {"pairs": int(len(P)), "posts": int(P["item"].nunique()),
           "posts_with_nonzero_human_tone": int(P.drop_duplicates("item")["h_post"].ne(0).sum()),
           "comments_human_tone_counts": {str(k): int((P["h_comment"] == k).sum()) for k in CLASSES},
           "r_human": corr(P["h_post"], P["h_comment"]), "r_model": corr(P["S_post"], P["S_comment"])}
    items = P["item"].unique()
    rows_of = {i: np.flatnonzero(P["item"].to_numpy() == i) for i in items}
    rng = np.random.default_rng(SEED)
    dh, dm = [], []
    for _ in range(B):
        idx = np.concatenate([rows_of[i] for i in rng.choice(items, size=len(items), replace=True)])
        s = P.iloc[idx]
        dh.append(corr(s["h_post"], s["h_comment"]))
        dm.append(corr(s["S_post"], s["S_comment"]))
    for tag, d in (("human", dh), ("model", dm)):
        v = np.array([x for x in d if x is not None])
        res[f"ci95_{tag}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
        res[f"draws_constant_{tag}"] = int(B - len(v))
    return res


def main() -> int:
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    import zakonkz_human_sheet as zh
    od = rb.OUTS / "zakonkz_human"
    out = od / "human_check.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((od / "post_tone_sheet.csv", SHEET_SHA), (od / "post_tone_key.csv", KEY_SHA), (rb.V5, rb.V5_SHA),
                   (rb.NEWS, rb.NEWS_SHA), (rb.SENT, rb.SENT_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    filled = od / "post_tone_sheet_filled.xlsx"
    sheet_name, rows = label_sheet(filled)
    head = [h.strip().lower() for h in rows[0]]
    ci = {c: head.index(c) for c in ("item", "tone", "doubt")}
    lab = []
    for r in rows[1:]:
        r = r + [""] * (len(head) - len(r))
        if not r[ci["item"]].strip():
            continue
        lab.append({"item": r[ci["item"]].strip(), "tone": to_tone(r[ci["tone"]]), "doubt": r[ci["doubt"]].strip()})
    lab = pd.DataFrame(lab)
    if sorted(lab["item"]) != [f"Z{i:03d}" for i in range(1, 101)]:
        raise SystemExit("items are not Z001–Z100, each once")
    if not lab["doubt"].isin(["", "?"]).all():
        raise SystemExit(f"doubt values other than «?»: {sorted(set(lab['doubt']) - {'', '?'})}")
    lab["doubt"] = lab["doubt"] == "?"
    got = {"tone": {k: int((lab["tone"] == k).sum()) for k in CLASSES}, "doubt": int(lab["doubt"].sum())}
    if got != EXPECTED:
        raise SystemExit(f"labels differ from the owner's stated counts: {got} ≠ {EXPECTED}")
    key = pd.read_csv(od / "post_tone_key.csv", encoding="utf-8")
    sheet = pd.read_csv(od / "post_tone_sheet.csv", encoding="utf-8")            # the built sheet, for the partner flag
    sheet["partner"] = sheet["text"].map(lambda s: bool(PARTNER.search(str(s))))
    lab = lab.merge(key, on="item", how="left").merge(sheet[["item", "partner"]], on="item", how="left")
    news = rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "local_day", "S", "p_m1", "p_0", "p_p1"]).set_index("doc_id")
    lab = lab.join(news, on="doc_id")
    assert lab["local_day"].between(*ns.WINDOW).all()
    lab["model_class"] = np.array(CLASSES)[lab[["p_m1", "p_0", "p_p1"]].to_numpy().argmax(1)]
    # comments under the drawn posts
    lc = zh.labelled_comments(rb)
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "channel_or_portal", "local_day"])
    L = lc.merge(v5, left_on="doc_id_v3", right_on="doc_id", how="inner")
    assert L["local_day"].between(*ns.WINDOW).all()
    zc = L[(L["channel_or_portal"] == zh.CH) & (L["source"] == "telegram_comment")].copy()
    raw = rb.pio.read_parquet(ns.RAW / "zakonkz_comments.parquet", columns=["id", "parent_post_id"]).set_index("id")["parent_post_id"]
    zc["post_sid"] = zc["source_id"].str.rsplit(":", n=1).str[1].astype(int).map(raw).map(lambda p: f"{zh.CH}:{int(p)}")
    zc = zc[zc["post_sid"].isin(set(lab["source_id"]))]
    n_under = int(len(zc))
    zc["on_topic"] = ~zc["label_topic"].astype(str).str.contains("off_topic")
    sent = rb.pio.read_parquet(rb.SENT, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    P = zc[zc["on_topic"]].merge(lab[["item", "source_id", "tone", "doubt", "S"]], left_on="post_sid", right_on="source_id")
    P = P.rename(columns={"tone": "h_post", "label_sentiment": "h_comment", "S": "S_post"})
    P["S_comment"] = P["doc_id"].map(sent)
    P["h_comment"] = P["h_comment"].astype(int)
    if P["S_comment"].isna().any():
        raise SystemExit("a comment has no model score")
    res = {"label": "@zakonkz post-tone check (optional human check of F3); descriptive, no label change", "run": r12.identity(),
           "labels": {"file_sha256": ns.sha256(filled), "sheet": sheet_name, "items": 100, "tone_counts": {str(k): int((lab["tone"] == k).sum()) for k in CLASSES},
                      "doubt_items": int(lab["doubt"].sum()), "partner_items": lab.loc[lab["partner"], "item"].tolist()},
           "comments_under_drawn_posts": n_under, "on_topic_comments_under_drawn_posts": int(zc["on_topic"].sum()),
           "a": {"with_doubt_items": part_a(P), "without_doubt_items": part_a(P[~P["doubt"]])},
           "b": {"with_doubt_items": agreement(lab["tone"], lab["model_class"]),
                 "without_doubt_items": agreement(lab.loc[~lab["doubt"], "tone"], lab.loc[~lab["doubt"], "model_class"]),
                 "partner_subgroup": [{"item": r["item"], "human": int(r["tone"]), "model": int(r["model_class"]), "doubt": bool(r["doubt"])}
                                      for _, r in lab[lab["partner"]].iterrows()]},
           "notes": ["the label distribution was seen before any comparison with the model (91 of 100 posts 0)",
                     "model comment tone = S of the v5 sentiment scores; model post tone = S and argmax of the corrected p of the news scores"]}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    print(json.dumps({k: v for k, v in res.items() if k != "run"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
