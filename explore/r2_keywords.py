# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = r"(?<!\w)"
# theme -> language -> [(term label, pattern)]; «*» in a label = stem
LISTS = {
    "exchange rate": {
        "ru": ["обменн*", "девальвац*", "валют*", "курс* тенге", "курс* доллар*", "курс* рубл*", "курс* юан*", "курс* евро",
               "ослаблени* тенге", "укреплени* тенге"],
        "kz": ["бағам*", "айырбас*", "девальвац*", "валюта*"]},
    "oil and fuel": {
        "ru": ["бензин*", "АИ-92", "АИ-95", "дизел*", "ГСМ", "топлив*", "АЗС", "нефт*", "нефтепродукт*", "НПЗ", "баррел*"],
        "kz": ["бензин*", "дизель*", "отын*", "ЖҚМ", "мұнай*", "баррель*"]},
    "tariffs and utilities": {
        "ru": ["тариф*", "ЖКХ", "коммунал*"],
        "kz": ["тариф*", "тұрғын үй-коммуналдық", "коммуналдық*"]},
    "inflation and prices": {
        "ru": ["инфляц*", "ИПЦ", "подорожан*", "дороговизн*", "рост* цен*", "снижени* цен*", "потребительск* цен*",
               "стоимост* жизни", "аренд* жиль*", "аренд* квартир*", "повышени* цен*", "дорожа*", "цены вырос*"],
        "kz": ["инфляц*", "ТБИ", "қымбатта*", "бағалардың өсу*", "тұтыну бағалар*", "өмір сүру құн*"]},
    "base rate": {"ru": ["базов* ставк*"], "kz": ["базалық мөлшерлеме*"]},
    "taxes": {
        "ru": ["налог*", "НДС", "ИПН", "КПН", "упрощ[её]нк*", "самозанят*"],
        "kz": ["салық*", "ҚҚС", "ЖТС", "КТС"]},
    "wages and pensions": {
        "ru": ["зарплат*", "оклад*", "пенси*", "ЕНПФ", "заработн* плат*", "пособи*"],
        "kz": ["жалақы*", "еңбекақы*", "зейнетақы*", "БЖЗҚ", "жәрдемақы*"]},
}
ADDED = {"курс* тенге": "=", "ослаблени* тенге": "+", "укреплени* тенге": "+", "нефт*": "+", "нефтепродукт*": "+",
         "НПЗ": "+", "баррел*": "+", "мұнай*": "+", "баррель*": "+", "аренд* жиль*": "+", "аренд* квартир*": "+",
         "повышени* цен*": "+ (owner)", "дорожа*": "+ (owner)", "цены вырос*": "+ (owner)", "заработн* плат*": "+",
         "пособи*": "+", "жәрдемақы*": "+", "базов* ставк*": "point 4", "базалық мөлшерлеме*": "point 4"}
def lists_of(theme: str, terms) -> set:
    """The lists (ru, kz) the matched term labels of a theme come from; a label in both lists counts for both."""
    out = set()
    for t in terms:
        out |= {lg for lg in ("ru", "kz") if t in LISTS[theme][lg]}
    return out


VAT = re.compile(r"^(ндс|налог\w*|ққс|салық\w*)$", re.IGNORECASE)
TRADE = re.compile(W + r"(пошлин\w*|трамп\w*|баж\w*)", re.IGNORECASE)
TOKEN = re.compile(r"[\w-]+")


def _word(w: str, stems: bool, bagam_v1: bool = False) -> str:
    if w == "бағам*":                                       # edit c; narrowed 2026-11-28: not бағамен, бағамыз
        if not stems:
            return "бағам(?!\\w)"
        return "бағам(?!да)\\w*" if bagam_v1 else "бағам(?!да|ен|ыз)\\w*"
    stem = w.endswith("*")
    core = w.rstrip("*").replace("-", "\\-")
    if "[её]" in w:
        core = core.replace("\\[", "[").replace("\\]", "]")
    return core + ("\\w*" if (stem and stems) else "") + ("" if stem and stems else "(?!\\w)")


def compile_term(term: str, *, stems: bool = True, bagam_v1: bool = False) -> re.Pattern:
    parts = term.split()
    return re.compile(W + r"\s+".join(_word(p, stems, bagam_v1) for p in parts), re.IGNORECASE)


def build(stems: bool = True, bagam_v1: bool = False) -> dict:
    """bagam_v1=True: the list as first approved (бағам* excluding only бағамда*), for the comparison of 2026-11-28."""
    return {th: [(t, compile_term(t, stems=stems, bagam_v1=bagam_v1)) for lg in ("ru", "kz") for t in v[lg]]
            for th, v in LISTS.items()}


PATTERNS = build()


def _vat_near(text: str, start: int, end: int) -> bool:
    before = TOKEN.findall(text[:start])[-3:]
    after = TOKEN.findall(text[end:])[:3]
    return any(VAT.match(t) for t in before + after)


def match(text, patterns: dict | None = None) -> dict:
    """theme -> sorted matched term labels (after the exclusions); empty themes left out."""
    if not isinstance(text, str):
        return {}
    t = text.replace("\xa0", " ")
    out = {}
    for th, pats in (patterns or PATTERNS).items():
        hits = set()
        for label, rx in pats:
            for m in rx.finditer(t):
                if th == "base rate" and _vat_near(t, m.start(), m.end()):      # edit a
                    continue
                hits.add(label)
                break
        if th == "tariffs and utilities" and hits and TRADE.search(t) and any(h.startswith("тариф") for h in hits):
            hits = set()                                                         # edit b
        if hits:
            out[th] = sorted(hits)
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r2_themes as th
    import run_1_2 as r12
    import run_r_block as rb
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="smoke: scratch directory")
    ap.add_argument("--limit", type=int, help="smoke: first n posts and comments only")
    ap.add_argument("--coverage-only", metavar="TAG", help="rerun of the coverage after a list change: writes "
                    "keyword_coverage_<TAG>.json, draws no sample, compares with the first list (бағам*)")
    a = ap.parse_args()
    if a.limit and not a.out:
        raise SystemExit("--limit needs --out")
    d_out = a.out or rb.OUTS / "topics_checks"
    out = d_out / (f"keyword_coverage_{a.coverage_only}.json" if a.coverage_only else "keyword_coverage.json")
    csv = d_out / ("_none_" if a.coverage_only else "keyword_precision_sample.csv")
    if out.exists() or csv.exists():
        raise SystemExit("keyword outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "actor_type", "language", "local_day", "p_on_topic", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    frames = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        frames.append(dn[["doc_id", "source_id", "language", "local_day", "text"]])
    news = pd.concat(frames, ignore_index=True)
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    news = news.assign(p_on_topic=news["doc_id"].map(rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "p_on_topic"]).set_index("doc_id")["p_on_topic"]),
                       actor_type="news", source="news_post")
    on = v5[v5["p_on_topic"] >= rb.THR]
    posts = pd.concat([on[on["source"] == "telegram_post"], news[news["p_on_topic"] >= rb.THR]], ignore_index=True)
    if a.limit:
        posts = posts.sample(n=a.limit, random_state=1).reset_index(drop=True)
    posts["themes"] = [match(t) for t in posts["text"]]
    if a.coverage_only:
        v1 = build(bagam_v1=True)
        ex = {"exchange rate": v1["exchange rate"]}
        posts["ex_v1"] = [("exchange rate" in match(t, ex)) for t in posts["text"]]
    P, com, _ = rb.load()
    sid2doc = v5[v5["source"] == "telegram_comment"].set_index("source_id")["doc_id"]
    com = com.assign(comment_doc=(com["channel"] + ":" + com["id"].astype(str)).map(sid2doc))
    cmt = on[on["source"] == "telegram_comment"].set_index("doc_id")
    com = com[com["comment_doc"].isin(cmt.index)]
    psid = com["channel"] + ":" + com["parent_post_id"].astype(str)
    pinfo = P.set_index("source_id")
    com = com.assign(parent_doc=pinfo["doc_id"].reindex(psid).to_numpy(), parent_host=pinfo["host"].reindex(psid).to_numpy())
    under = com[com["parent_host"].isin(["government", "news"])]
    no_parent_doc = int(under["parent_doc"].isna().sum())
    under = under[under["parent_doc"].notna()]
    texts = pd.concat([v5[["doc_id", "text"]], news[["doc_id", "text"]]]).drop_duplicates("doc_id").set_index("doc_id")["text"]
    parent_themes = {d: match(texts.get(d)) for d in under["parent_doc"].unique()}
    if a.coverage_only:
        parent_ex_v1 = {d: "exchange rate" in match(texts.get(d), ex) for d in under["parent_doc"].unique()}
    mass = pd.DataFrame({"doc_id": under["comment_doc"].to_numpy(), "layer": "mass",
                         "language": cmt["language"].reindex(under["comment_doc"]).to_numpy(),
                         "local_day": cmt["local_day"].reindex(under["comment_doc"]).to_numpy(),
                         "themes": [parent_themes[d] for d in under["parent_doc"]]})
    pl = pd.DataFrame({"doc_id": posts["doc_id"], "layer": posts["actor_type"], "language": posts["language"],
                       "local_day": posts["local_day"], "themes": posts["themes"]})
    allx = pd.concat([pl, mass], ignore_index=True)
    long = allx.assign(theme=allx["themes"].map(lambda d: list(d) or ["other"])).explode("theme")
    res = {"label": "R2 keyword version (D20): coverage only, no series", "run": r12.identity(),
           "inputs_sha256": {"v5_scored_v1": rb.V5_SHA, "news_scores": rb.NEWS_SHA},
           "lists": LISTS, "marks": ADDED, "documents": allx["layer"].value_counts().to_dict(),
           "documents_with_any_theme": allx[allx["themes"].map(bool)]["layer"].value_counts().to_dict(),
           "comments_under_government_news_dropped_no_parent_document": no_parent_doc,
           "comments_under_blogger_posts_excluded": int((com["parent_host"] == "blogger").sum()),
           "panel_check": th.panel_check(long[long["theme"] != "other"], th.LAYERS_RECORD),
           "size_table": th.size_table(long, (*th.LAYERS_RECORD, "news")),
           "term_hits": {t: pd.Series([x for d in allx.loc[allx["layer"] != "mass", "themes"] for x in d.get(t, [])]).value_counts().to_dict()
                         for t in th.NAMED}}
    res["matched_posts_by_language"] = {t: {lg: int((posts["themes"].map(lambda d, t=t: t in d) & (posts["language"] == lg)).sum())
                                            for lg in ("ru", "kz")} for t in th.NAMED}
    if a.coverage_only:
        now = posts["themes"].map(lambda d: "exchange rate" in d)
        rem = posts[posts["ex_v1"] & ~now]
        m_now = mass["themes"].map(lambda d: "exchange rate" in d).to_numpy()
        m_v1 = np.array([parent_ex_v1[d] for d in under["parent_doc"]])
        res["exchange_rate_narrowing_vs_first_list"] = {
            "documents_removed_by_layer": {**rem["actor_type"].value_counts().to_dict(), "mass": int((m_v1 & ~m_now).sum())},
            "documents_removed_by_language": rem["language"].value_counts().to_dict(),
            "documents_matching_first_list_by_layer": {**posts[posts["ex_v1"]]["actor_type"].value_counts().to_dict(), "mass": int(m_v1.sum())}}
        orig = pd.read_csv(d_out / "keyword_precision_sample.csv", dtype=str)
        ex_rows = orig[orig["theme"] == "exchange rate"]
        res["precision_sample_exchange_rows_no_longer_matching"] = sorted(
            ex_rows.loc[~ex_rows["doc_id"].map(lambda d: "exchange rate" in match(texts.get(d))), "sample_id"].astype(int).tolist())
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(out, sha(out))
        return 0
    # precision sample: posts only, 10 Russian and 10 Kazakh per theme (all Kazakh if fewer), seed from the spec
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = []
    for t in th.NAMED:
        for lg in ("ru", "kz"):
            pool = posts[posts["themes"].map(lambda d: t in d) & (posts["language"] == lg)].sort_values("doc_id")
            k = min(10, len(pool))
            pick = pool.iloc[np.sort(rng.choice(len(pool), size=k, replace=False))] if k else pool
            for _, r in pick.iterrows():
                rows.append({"theme": t, "language": lg, "layer": r["actor_type"], "doc_id": r["doc_id"], "local_day": r["local_day"],
                             "matched_terms": "; ".join(r["themes"][t]), "text": r["text"][:1500], "correct": ""})
            res.setdefault("sample_pools", {})[f"{t}|{lg}"] = int(len(pool))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    smp = pd.DataFrame(rows)
    smp.insert(0, "sample_id", range(1, len(smp) + 1))
    smp.to_csv(csv, index=False, encoding="utf-8")
    print(out, sha(out))
    print(csv, sha(csv), len(smp))
    return 0


SAMPLE_SEED = 20261205


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
