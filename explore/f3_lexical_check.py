# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

WORD = re.compile(r"[^\W\d_]+")


def words(text, min_len: int = 5) -> set:
    if not isinstance(text, str):
        return set()
    return {w for w in (m.group(0).lower().replace("ё", "е") for m in WORD.finditer(text)) if len(w) >= min_len}


def shares_nothing(comment, parent, *, min_len: int = 5) -> bool:
    return not (words(comment, min_len) & words(parent, min_len))


def stems(text, stem_len: int | None = 5) -> set:
    return {w[:stem_len] if stem_len else w for w in words(text)}


def shares_no_stem(comment, parent, *, stem_len: int | None = 5) -> bool:
    return not (stems(comment, stem_len) & stems(parent, stem_len))


STEM = "--stem" in sys.argv


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "checks_2026-11-28" / ("f3_stem.json" if STEM else "f3_lexical.json")
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    c, counts = r12.pairs_table(posts, com)
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source_id", "local_day", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    text = v5.set_index("source_id")["text"]
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        assert dn["local_day"].min() >= ns.WINDOW[0] and dn["local_day"].max() <= ns.WINDOW[1]
        text = pd.concat([text, dn.set_index("source_id")["text"]])
    text = text[~text.index.duplicated()]
    ctext = (c["channel"] + ":" + c["id"].astype(str)).map(text)
    ptext = c["post"].map(text)
    rule = shares_no_stem if STEM else shares_nothing
    c = c.assign(no_shared=[rule(a, b) for a, b in zip(ctext, ptext)],
                 no_long_word=[not words(a) for a in ctext], parent_text_missing=ptext.isna().to_numpy())
    res = {"label": "F3 check for lexical copying; secondary, outside BH" + (" (stem rule)" if STEM else ""), "run": r12.identity(),
           "word_rule": ("stems = first five letters of words of ≥ 5 letters; comment qualifies if its stems and the parent's are disjoint"
                         if STEM else "letters only, lower-cased, ё→е, ≥ 5 letters; comment qualifies if its words and the parent's are disjoint"),
           "parts": {}}
    for part in ("discovery", "check"):
        m = c[(c["part"] == part) & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR)]
        q = m[m["no_shared"]]
        res["parts"][part] = {"main_pairs": int(len(m)), "pairs_sharing_no_word": int(len(q)),
                              "share_sharing_no_word": float(len(q) / len(m)),
                              "of_which_comment_has_no_long_word": int(q["no_long_word"].sum()),
                              "parent_text_missing": int(m["parent_text_missing"].sum()),
                              "by_host": q["host"].value_counts().to_dict(),
                              "fit": r12.fit(q, f"F3_lexical|{part}", perm=True),
                              "fit_excluding_comments_without_long_words": r12.fit(q[~q["no_long_word"]], f"F3_lexical_long|{part}")}
    if "--smoke" in sys.argv:
        print(json.dumps({"smoke": "ok", "parts": {k: {a: b for a, b in v.items() if a not in ("fit", "fit_excluding_comments_without_long_words", "by_host")}
                                                   for k, v in res["parts"].items()}}))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
