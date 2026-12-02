# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

OUTS = Path.home() / "Projects" / "diss" / "explore_outputs"
OD = OUTS / "article_A"
SUF = "_v2"                                   # v2 (2026-12-01): a recorded p of 0 is shown «< 0.0001»; v1 files kept
P0 = 0.0001                                   # a bootstrap p of 0 of 9,999 draws, as primaries_summary_v2 records it
SESSION = {"step1": {"F2": 0.001, "F3": 0.0033, "G9": 0.0033}, "step2": {"F2": 0.0003, "F3": 0.0015, "G9": 0.059},
           "pooled": {"H1": 0.0001, "H4": 0.0045, "F2": 0.0007, "F3": 0.0035, "G9": 0.0035, "H3": 0.041}}
LAYERS = (("government", "government"), ("news", "news"), ("blogger", "bloggers"))


class Src:
    """Recorded JSON outputs; every value read is noted with file, SHA-256 and key."""

    def __init__(self):
        self.files, self.data = {}, {}

    def get(self, f: str, *keys):
        if f not in self.data:
            p = OUTS / f
            self.files[f] = hashlib.sha256(p.read_bytes()).hexdigest()
            self.data[f] = json.loads(p.read_text(encoding="utf-8"))
        v = self.data[f]
        for k in keys:
            v = v[k]
        return v, (f, self.files[f], "/".join(str(k) for k in keys))


S = Src()


def fp(p) -> str:
    if p is None:
        return ""
    return "< 0.0001" if p < 0.0001 else f"{float(f'{p:.3g}'):g}" if p >= 0.001 else f"{p:.3g}"


def f2d(x, d=2) -> str:
    return "" if x is None else f"{x:.{d}f}"


def ratio(x) -> str:
    return "" if x is None else f"×{x:.3f}"


def ci(lo, hi, fmt) -> str:
    return "" if lo is None or hi is None else f"[{fmt(lo)}, {fmt(hi)}]"


class Table:
    def __init__(self, name, columns):
        self.name, self.columns, self.rows, self.prov, self.missing = name, columns, [], [], []

    def add(self, row: dict, prov: dict):
        self.rows.append(row)
        for col in self.columns:
            refs = prov.get(col, [])
            if row.get(col, "") == "" and col not in prov.get("_blank_ok", []):
                self.missing.append(f"{row[self.columns[0]]} / {col}")
            self.prov.append({"table": self.name, "row": row[self.columns[0]], "column": col, "value": row.get(col, ""),
                              "sources": " | ".join(f"{f} (sha256 {h}) key {k}" for f, h, k in refs if f),
                              "note": " | ".join(k for f, h, k in refs if not f)})

    def write(self):
        with (OD / f"{self.name}{SUF}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=self.columns)
            w.writeheader()
            w.writerows(self.rows)
        with (OD / f"{self.name}{SUF}_provenance.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["table", "row", "column", "value", "sources", "note"])
            w.writeheader()
            w.writerows(self.prov)
        md = ["| " + " | ".join(self.columns) + " |", "|" + "---|" * len(self.columns)]
        md += ["| " + " | ".join(str(r.get(c, "")) for c in self.columns) + " |" for r in self.rows]
        (OD / f"{self.name}{SUF}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        return "\n".join(md)


def note(text):
    return ("", "", text)


def main() -> int:
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    OD.mkdir(parents=True, exist_ok=True)
    if any((OD / n).exists() for n in (f"table_main{SUF}.csv", f"facts{SUF}.json", f"tables_report{SUF}.json")):
        raise SystemExit("outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    flags = []

    # --- table_corpus
    T = Table("table_corpus", ["layer", "channels", "channels with comments open", "posts", "share of posts",
                               "comments (by parent-post window)", "share of comments"])
    pc, r_pc = S.get("r0/r0_inventory.json", "per_channel")
    posts, r_posts = S.get("r0/r0_inventory.json", "posts_in_window_by_host")
    com, r_com = S.get("r0/r0_inventory.json", "comment_parent_hosts")
    tp, tc = sum(posts.values()), sum(com.values())
    for h, lab in LAYERS:
        ch = [c for c in pc if c["host"] == h]
        T.add({"layer": lab, "channels": len(ch), "channels with comments open": sum(c["comments_enabled_in_window"] for c in ch),
               "posts": f"{posts[h]:,}", "share of posts": f"{posts[h] / tp:.3f}", "comments (by parent-post window)": f"{com[h]:,}",
               "share of comments": f"{com[h] / tc:.4f}"},
              {"channels": [r_pc, note("count of per_channel rows with this host")],
               "channels with comments open": [r_pc, note("count of comments_enabled_in_window = true")],
               "posts": [(r_posts[0], r_posts[1], f"{r_posts[2]}/{h}")], "share of posts": [r_posts, note("posts / sum of the three layers")],
               "comments (by parent-post window)": [(r_com[0], r_com[1], f"{r_com[2]}/{h}")],
               "share of comments": [r_com, note("comments / sum of the three layers")]})
    T.add({"layer": "total", "channels": len(pc), "channels with comments open": sum(c["comments_enabled_in_window"] for c in pc),
           "posts": f"{tp:,}", "share of posts": "1.000", "comments (by parent-post window)": f"{tc:,}", "share of comments": "1.0000"},
          {"channels": [r_pc], "channels with comments open": [r_pc], "posts": [r_posts], "share of posts": [note("by definition")],
           "comments (by parent-post window)": [r_com], "share of comments": [note("by definition")]})
    for want, got, what in ((34, len(pc), "channels"), (27473, posts["government"], "government posts"), (28603, posts["news"], "news posts"),
                            (44381, posts["blogger"], "blogger posts"), (196, com["government"], "government comments"),
                            (149713, com["news"], "news comments"), (75485, com["blogger"], "blogger comments")):
        if want != got:
            flags.append(f"{what}: task lists {want}, r0/r0_inventory.json gives {got}")
    tables = [T]

    # --- BH recomputation
    v2, r_v2 = S.get("primaries_summary_v2.json", "rows")
    p_rec = {r["id"]: r["p"] for r in v2 if r.get("p") is not None}
    g9d, r_g9d = S.get("g9/g9_discovery.json", "G9_main", "coef", "on_topic")
    g10, r_g10 = S.get("g10/g10_discovery.json", "G10_main")
    p10 = dict(p_rec)
    p10["G9"], p10["G10"] = g9d["p"], g10["p"]
    ids10 = list(p10)
    q1 = dict(zip(ids10, (float(x) for x in rm.bh([p10[i] for i in ids10]))))
    f2c, r_f2c = S.get("r_block/check/f2_check.json", "F2_check", "coef", "kz")
    f3c, r_f3c = S.get("r_block/check/f3_check.json", "F3_check")
    g9c, r_g9c = S.get("g9/g9_check_v2.json", "G9_main", "coef", "on_topic")
    pc2 = {"F2": f2c["p"] or P0, "F3": f3c["p_perm"], "G9": g9c["p"]}
    carried = [i for i in ("F2", "F3", "G9") if q1[i] <= 0.05]
    q2 = dict(zip(carried, (float(x) for x in rm.bh([pc2[i] for i in carried]))))
    hs, r_hs = S.get("h/h_family_summary.json", "discovery")
    hids = ["H1", "H2", "H3", "H4"]
    qh1 = dict(zip(hids, (float(x) for x in rm.bh([hs[i]["p"] for i in hids]))))
    hc, r_hc = S.get("h/h_family_summary.json", "check")
    hcar = [i for i in hids if qh1[i] <= 0.05]
    qh2 = dict(zip(hcar, (float(x) for x in rm.bh([hc[i]["p"] for i in hcar]))))
    pool = {**p10, **{i: hs[i]["p"] for i in hids}}
    qp = dict(zip(pool, (float(x) for x in rm.bh(list(pool.values())))))
    rec_h, _ = S.get("h/h_family_summary.json", "step1_bh_q")
    rec_h2, _ = S.get("h/h_family_summary.json", "step2_bh_q")
    rec_pool, r_pool = S.get("h/h_family_summary.json", "pooled_14", "bh_q")
    for i in hids:
        if abs(qh1[i] - rec_h[i]) > 1e-12:
            flags.append(f"H step 1 q {i}: recomputed {qh1[i]} ≠ h_family_summary.json {rec_h[i]}")
    for i in hcar:
        if abs(qh2[i] - rec_h2[i]) > 1e-12:
            flags.append(f"H step 2 q {i}: recomputed {qh2[i]} ≠ h_family_summary.json {rec_h2[i]}")
    for i in pool:
        if abs(qp[i] - rec_pool[i]) > 1e-12:
            flags.append(f"pooled q {i}: recomputed {qp[i]} ≠ h_family_summary.json {rec_pool[i]}")
    def off(q, v):                      # reported values carry two significant digits; «< 0.0001» is entered as 0.0001
        if q is None:
            return True
        if v == 0.0001:
            return not q < 0.0001
        return abs(q - v) > 0.5 * 10 ** (math.floor(math.log10(v)) - 1)
    for step, qq in (("step1", q1), ("step2", q2), ("pooled", qp)):
        for i, v in SESSION[step].items():
            if off(qq.get(i), v):
                flags.append(f"{step} q {i}: recomputed {qq.get(i)} vs session report {v}")
    if f2c["p"] == 0.0:
        flags.append("F2 check p is recorded as 0.0 (r_block/check/f2_check.json, F2_check/coef/kz/p); entered as 0.0001 for BH, as primaries_summary_v2 does for discovery")
    bh_note = note("q recomputed with explore/r_models.py bh(); p-values: " + ", ".join(f"{k} {v}" for k, v in p10.items()))

    def label(step1_q, carried_q, same_sign):
        if step1_q > 0.05:
            return "not detected"
        return "held in both halves" if (carried_q is not None and carried_q <= 0.05 and same_sign) else "discovery only"

    # --- table_main
    M = Table("table_main", ["statistic", "what is measured", "discovery estimate [95% CI]", "discovery p", "BH q in its family",
                             "check estimate [95% CI]", "check p", "BH q (check)", "label", "q pooled over 14 primaries"])
    h1d, r_h1d = S.get("h/h1_discovery.json", "H1_primary")
    h1c, r_h1c = S.get("h/h1_check.json", "H1_primary")
    M.add({"statistic": "H1", "what is measured": "median share of a story's comments written before its first blogger post (stories started by government or news)",
           "discovery estimate [95% CI]": f"{f2d(h1d['median_share'])} {ci(*h1d['ci95_median'], f2d)}", "discovery p": fp(h1d["p_sign"]),
           "BH q in its family": fp(qh1["H1"]), "check estimate [95% CI]": f"{f2d(h1c['median_share'])} {ci(*h1c['ci95_median'], f2d)}",
           "check p": fp(h1c["p_sign"]), "BH q (check)": fp(qh2.get("H1")),
           "label": label(qh1["H1"], qh2.get("H1"), hc["H1"]["sign"] == hs["H1"]["sign"]), "q pooled over 14 primaries": fp(qp["H1"])},
          {"discovery estimate [95% CI]": [r_h1d, note("median_share, ci95_median (bootstrap over stories)")], "discovery p": [r_h1d, note("p_sign")],
           "BH q in its family": [r_hs, note("H family step 1, bh() on p of H1–H4")], "check estimate [95% CI]": [r_h1c],
           "check p": [r_h1c, note("p_sign")], "BH q (check)": [r_hc, note("H family step 2 among H1, H3, H4")], "label": [r_hs, r_hc],
           "q pooled over 14 primaries": [bh_note], "what is measured": [note("text")]})
    for hid, f_d, f_c, what in (("H3", "h/h3_discovery.json", "h/h3_check.json", "ratio of median half-lives (time to half of 7-day comments), economic over other posts, same channel and day"),):
        d, rd = S.get(f_d, "H3_main")
        c, rc = S.get(f_c, "H3_main")
        M.add({"statistic": hid, "what is measured": what,
               "discovery estimate [95% CI]": f"{ratio(d['ratio_of_median_half_lives'])} {ci(*d['ratio_ci95_cr1'], ratio)}", "discovery p": fp(d["p"]),
               "BH q in its family": fp(qh1[hid]), "check estimate [95% CI]": f"{ratio(c['ratio_of_median_half_lives'])} {ci(*c['ratio_ci95_cr1'], ratio)}",
               "check p": fp(c["p"]), "BH q (check)": fp(qh2.get(hid)), "label": label(qh1[hid], qh2.get(hid), hc[hid]["sign"] == hs[hid]["sign"]),
               "q pooled over 14 primaries": fp(qp[hid])},
              {"discovery estimate [95% CI]": [rd, note("ratio_of_median_half_lives, ratio_ci95_cr1 (CR1 by channel)")], "discovery p": [rd, note("p: wild cluster restricted bootstrap")],
               "BH q in its family": [r_hs], "check estimate [95% CI]": [rc], "check p": [rc], "BH q (check)": [r_hc], "label": [r_hs, r_hc],
               "q pooled over 14 primaries": [bh_note], "what is measured": [note("text")]})
    d, rd = S.get("h/h4_discovery.json", "H4_main", "on_topic")
    c, rc = S.get("h/h4_check.json", "H4_main", "on_topic")
    M.add({"statistic": "H4", "what is measured": "rate ratio of distinct commenters within 24 h, economic over other posts of the same channel and day",
           "discovery estimate [95% CI]": f"{ratio(d['rate_ratio'])} {ci(*d['rate_ratio_ci95'], ratio)}", "discovery p": fp(d["p"]),
           "BH q in its family": fp(qh1["H4"]), "check estimate [95% CI]": f"{ratio(c['rate_ratio'])} {ci(*c['rate_ratio_ci95'], ratio)}",
           "check p": fp(c["p"]), "BH q (check)": fp(qh2.get("H4")), "label": label(qh1["H4"], qh2.get("H4"), hc["H4"]["sign"] == hs["H4"]["sign"]),
           "q pooled over 14 primaries": fp(qp["H4"])},
          {"discovery estimate [95% CI]": [rd, note("rate_ratio, rate_ratio_ci95 (test inversion)")], "discovery p": [rd], "BH q in its family": [r_hs],
           "check estimate [95% CI]": [rc], "check p": [rc], "BH q (check)": [r_hc], "label": [r_hs, r_hc], "q pooled over 14 primaries": [bh_note],
           "what is measured": [note("text")]})
    f2d_, r_f2d = S.get("r_block/discovery/f2.json", "F2_pooled")
    e = math.exp
    M.add({"statistic": "F2", "what is measured": "comments within 24 h, Kazakh over Russian post of the same newsroom pair (atameken, zakon)",
           "discovery estimate [95% CI]": f"{ratio(e(f2d_['estimate']))} {ci(e(f2d_['ci95'][0]), e(f2d_['ci95'][1]), ratio)}",
           "discovery p": fp(f2d_["p"]), "BH q in its family": fp(q1["F2"]),
           "check estimate [95% CI]": f"{ratio(e(f2c['estimate']))} {ci(e(f2c['ci95_week_percentile'][0]), e(f2c['ci95_week_percentile'][1]), ratio)}",
           "check p": fp(f2c["p"]), "BH q (check)": fp(q2.get("F2")),
           "label": label(q1["F2"], q2.get("F2"), (f2c["estimate"] < 0) == (f2d_["estimate"] < 0)), "q pooled over 14 primaries": fp(qp["F2"])},
          {"discovery estimate [95% CI]": [r_f2d, note("exp of estimate and ci95 (week-bootstrap percentile)")],
           "discovery p": [r_f2d, (r_v2[0], r_v2[1], "rows/F2/p"), note("recorded p 0.0 (0 of 9,999 draws): shown «< 0.0001»; entered as 0.0001 in BH")],
           "BH q in its family": [bh_note, note("10-primary step 1")], "check estimate [95% CI]": [r_f2c, note("exp of estimate and ci95_week_percentile")],
           "check p": [r_f2c, note("recorded p 0.0: shown «< 0.0001»; entered as 0.0001 in BH")], "BH q (check)": [note("step 2 among F2, F3, G9; bh()")],
           "label": [note("from the recomputed steps and the signs")], "q pooled over 14 primaries": [bh_note], "what is measured": [note("text")]})
    f3d, r_f3d = S.get("1_2/discovery/f3_main.json", "F3")
    M.add({"statistic": "F3", "what is measured": "slope of comment tone on post tone (model scores), channel × post-day cells",
           "discovery estimate [95% CI]": f"{f2d(f3d['b'], 3)} {ci(*f3d['ci95_post'], lambda x: f2d(x, 3))}", "discovery p": fp(f3d["p_perm"]),
           "BH q in its family": fp(q1["F3"]), "check estimate [95% CI]": f"{f2d(f3c['b'], 3)} {ci(*f3c['ci95_post'], lambda x: f2d(x, 3))}",
           "check p": fp(f3c["p_perm"]), "BH q (check)": fp(q2.get("F3")),
           "label": label(q1["F3"], q2.get("F3"), (f3c["b"] > 0) == (f3d["b"] > 0)), "q pooled over 14 primaries": fp(qp["F3"])},
          {"discovery estimate [95% CI]": [r_f3d, note("b, ci95_post (CR1 by post)")], "discovery p": [r_f3d, note("p_perm: block permutation, B 1,000")],
           "BH q in its family": [bh_note], "check estimate [95% CI]": [r_f3c], "check p": [r_f3c], "BH q (check)": [note("step 2 among F2, F3, G9; bh()")],
           "label": [note("from the recomputed steps and the signs")], "q pooled over 14 primaries": [bh_note], "what is measured": [note("text")]})
    M.add({"statistic": "G9", "what is measured": "rate ratio of comments within 24 h, economic over other posts of the same channel and day",
           "discovery estimate [95% CI]": f"{ratio(g9d['rate_ratio'])} {ci(e(g9d['ci95_score_inverted'][0]), e(g9d['ci95_score_inverted'][1]), ratio)}",
           "discovery p": fp(g9d["p"]), "BH q in its family": fp(q1["G9"]),
           "check estimate [95% CI]": f"{ratio(g9c['rate_ratio'])} {ci(e(g9c['ci95_score_inverted'][0]), e(g9c['ci95_score_inverted'][1]), ratio)}",
           "check p": fp(g9c["p"]), "BH q (check)": fp(q2.get("G9")),
           "label": label(q1["G9"], q2.get("G9"), (g9c["estimate"] < 0) == (g9d["estimate"] < 0)), "q pooled over 14 primaries": fp(qp["G9"])},
          {"discovery estimate [95% CI]": [r_g9d, note("rate_ratio; exp of ci95_score_inverted (test inversion)")], "discovery p": [r_g9d],
           "BH q in its family": [bh_note], "check estimate [95% CI]": [r_g9c], "check p": [r_g9c], "BH q (check)": [note("step 2 among F2, F3, G9; bh()")],
           "label": [note("from the recomputed steps and the signs")], "q pooled over 14 primaries": [bh_note], "what is measured": [note("text")]})
    tables.append(M)

    # --- table_h1_split
    H = Table("table_h1_split", ["group", "stories", "median share before the first blogger post [95% CI]", "% of stories with a positive share",
                                 "median share under blogger posts", "open group without @zakonkz: stories", "without @zakonkz: median",
                                 "without @zakonkz: % positive"])
    for part, f in (("discovery", "h/d24_h1_availability.json"), ("check", "h/d24_h1_availability_check.json")):
        for g, lab in (("first_channel_had_comments", "open"), ("first_channel_had_no_comments", "closed")):
            v, r = S.get(f, "groups", g)
            row = {"group": f"{lab}, {part}", "stories": f"{v['stories']:,}",
                   "median share before the first blogger post [95% CI]": f"{f2d(v['median_share'])} {ci(*v['ci95_median'], f2d)}",
                   "% of stories with a positive share": f"{100 * v['share_of_stories_positive']:.1f}",
                   "median share under blogger posts": f2d(v["median_share_under_blogger"])}
            prov = {k: [r] for k in row}
            if lab == "open":
                z, rz = S.get(f, "groups", g, "leave_one_channel_out", "@zakonkz")
                row.update({"open group without @zakonkz: stories": f"{z['stories']:,}", "without @zakonkz: median": f2d(z["median_share"]),
                            "without @zakonkz: % positive": f"{100 * z['share_of_stories_positive']:.1f}"})
                prov.update({k: [rz] for k in ("open group without @zakonkz: stories", "without @zakonkz: median", "without @zakonkz: % positive")})
            else:
                prov["_blank_ok"] = ["open group without @zakonkz: stories", "without @zakonkz: median", "without @zakonkz: % positive"]
            H.add(row, prov)
    tables.append(H)

    # --- table_tone_check
    K = Table("table_tone_check", ["posts", "manual label", "model −1", "model 0", "model +1", "percent agreement", "Cohen's κ", "Gwet's AC1"])
    for key, lab in (("with_doubt_items", "all 100"), ("without_doubt_items", "without the 4 «?»")):
        v, r = S.get("zakonkz_human/human_check.json", "b", key)
        for i, cls in enumerate(("-1", "0", "1")):
            m = v["confusion_rows_human_cols_model"][cls]
            K.add({"posts": f"{lab} (n = {v['n']})", "manual label": {"-1": "−1", "0": "0", "1": "+1"}[cls],
                   "model −1": m["-1"], "model 0": m["0"], "model +1": m["1"],
                   "percent agreement": f2d(v["percent_agreement"]) if i == 0 else "", "Cohen's κ": f2d(v["cohen_kappa"]) if i == 0 else "",
                   "Gwet's AC1": f2d(v["gwet_ac1"]) if i == 0 else ""},
                  {"model −1": [r], "model 0": [r], "model +1": [r], "percent agreement": [r], "Cohen's κ": [r], "Gwet's AC1": [r],
                   "manual label": [r], "_blank_ok": [] if i == 0 else ["percent agreement", "Cohen's κ", "Gwet's AC1"]})
    tables.append(K)
    model_note = ("model label = argmax of the corrected class probabilities of xlmr_ft (frozen sentiment model "
                  "cv_pinned/models/sentiment_v1/final/xlmr_ft, explore/news_score.py:44, scored in news_scores.parquet; "
                  "explore/zakonkz_human_check.py lab['model_class'])")

    # --- write
    md = {}
    for t in tables:
        md[t.name] = t.write()
    (OD / f"table_tone_check_model{SUF}.txt").write_text(model_note + "\n", encoding="utf-8")

    # --- facts for the definitions
    F = {}

    def fact(name, f, *keys):
        v, r = S.get(f, *keys)
        F[name] = {"value": v, "source": r[0], "sha256": r[1], "key": r[2]}
    fact("split", "r0/r0_inventory.json", "split")
    fact("channels_enabled", "r0/r0_inventory.json", "channels_comments_enabled")
    fact("per_channel", "r0/r0_inventory.json", "per_channel")
    fact("g10_threshold", "g10/g10_discovery.json", "threshold_cosine")
    fact("g10_null_pairs", "g10/g10_discovery.json", "null_pairs")
    fact("g10_links", "g10/g10_discovery.json", "links")
    fact("g10_stories", "g10/g10_discovery.json", "stories")
    fact("h1_counts_discovery", "h/h1_discovery.json", "counts")
    fact("h1_counts_check", "h/h1_check.json", "counts")
    fact("h1_primary_discovery", "h/h1_discovery.json", "H1_primary")
    fact("h1_primary_check", "h/h1_check.json", "H1_primary")
    fact("h3_counts_discovery", "h/h3_discovery.json", "counts")
    fact("h3_main_discovery", "h/h3_discovery.json", "H3_main")
    fact("h3_main_check", "h/h3_check.json", "H3_main")
    fact("h3_counts_check", "h/h3_check.json", "counts")
    fact("h3_curve", "h/h3_discovery.json", "pooled_comment_time_curve")
    fact("h4_hash_check", "h/h4_discovery.json", "hash_check")
    fact("h4_main_discovery", "h/h4_discovery.json", "H4_main")
    fact("h4_main_check", "h/h4_check.json", "H4_main")
    fact("h4_counts_discovery", "h/h4_discovery.json", "counts")
    fact("d25_item1", "h/d25_fast_comments.json", "item1")
    fact("d25_item2", "h/d25_fast_comments.json", "item2")
    fact("f2_discovery", "r_block/discovery/f2.json", "F2_pooled")
    fact("f2_per_newsroom", "r_block/discovery/f2.json", "per_newsroom")
    fact("f2_check", "r_block/check/f2_check.json", "F2_check")
    fact("f3_discovery", "1_2/discovery/f3_main.json", "F3")
    fact("f3_check", "r_block/check/f3_check.json", "F3_check")
    fact("tone_sheet", "zakonkz_human/post_tone_sheet_report.json", "allocation")
    fact("tone_sheet_terciles", "zakonkz_human/post_tone_sheet_report.json", "tercile_sizes")
    fact("tone_sheet_frame", "zakonkz_human/post_tone_sheet_report.json", "frame_posts")
    fact("tone_labels", "zakonkz_human/human_check.json", "labels")
    fact("decision_days", "h/decision_days.json", "layers")
    fact("decision_dates", "h/decision_days.json", "decision_days")
    fact("decision_comparison_days", "h/decision_days.json", "comparison_days")
    fact("g9_discovery", "g9/g9_discovery.json", "G9_main")
    F["bh"] = {"value": {"family10_p": p10, "step1_q": q1, "step2_p": pc2, "step2_q": q2, "H_step1_q": qh1, "H_step2_q": qh2,
                         "pooled_p": pool, "pooled_q": qp}, "source": "recomputed with explore/r_models.py bh() from recorded p", "sha256": "", "key": ""}
    (OD / f"facts{SUF}.json").write_text(json.dumps(F, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    rep = {"label": "article A tables (read-only)", "run": r12.identity(), "sources": S.files, "flags": flags,
           "missing_cells": {t.name: t.missing for t in tables}, "tables_markdown": md}
    (OD / f"tables_report{SUF}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for p in sorted(OD.glob(f"*{SUF}*")):
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    print(json.dumps({"flags": flags, "missing": rep["missing_cells"]}, ensure_ascii=False, indent=1))
    return 0


PREC_F = "topics_checks/keyword_precision.json"
PREC_SHA = "bd050f8a60dd21f2457fe53f2dcac80a5207df4c45063aca53819019fbdcd623"     # results-map row 72
R0_SHA = "572e5694fee262ffb871726587b4cc82a0b1835163b5219f4c397df263efa6d9"       # the r0 file behind table_corpus_v2


def channel_order(rows: list[dict]) -> list[dict]:
    rank = {h: i for i, (h, _) in enumerate(LAYERS)}
    return sorted(rows, key=lambda r: (rank[r["host"]], r["channel"].casefold()))


def extra() -> int:
    import news_score as ns
    import r2_themes as th
    import run_1_2 as r12
    names = ("table_topic_precision", "table_channels")
    if any((OD / f"{n}{SUF}{e}").exists() for n in names for e in (".csv", ".md", "_provenance.csv")) \
            or (OD / f"tables_extra_report{SUF}.json").exists():
        raise SystemExit("outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for f, h in ((PREC_F, PREC_SHA), ("r0/r0_inventory.json", R0_SHA)):
        if hashlib.sha256((OUTS / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f}: SHA-256 ≠ record")
    flags = []

    # --- table_topic_precision
    P = Table("table_topic_precision", ["topic", "Russian", "Kazakh", "weighted", "weighted by government channels"])
    themes, r_th = S.get(PREC_F, "themes")
    if set(themes) != set(th.NAMED) or len(th.NAMED) != 7:
        raise SystemExit(f"themes in the record {sorted(themes)} ≠ r2_themes.NAMED")
    gone, _ = S.get(PREC_F, "rows_no_longer_matching")
    if gone:
        flags.append(f"rows no longer matching: {gone}")
    weights = {}
    for t in th.NAMED:
        v = themes[t]
        if v["marked_n"] != {"ru": 10, "kz": 10}:
            flags.append(f"{t}: marked_n {v['marked_n']} (task: 10 Russian + 10 Kazakh)")
        k = f"{r_th[2]}/{t}"
        ref = lambda key: (r_th[0], r_th[1], f"{k}/{key}")     # noqa: E731
        P.add({"topic": t, "Russian": f2d(v["precision"]["ru"]), "Kazakh": f2d(v["precision"]["kz"]),
               "weighted": f2d(v["weighted_precision"]), "weighted by government channels": f2d(v["government_weighted_precision"])},
              {"topic": [(r_th[0], r_th[1], k), note("theme name as recorded")], "Russian": [ref("precision/ru"), ref("marked_n/ru")],
               "Kazakh": [ref("precision/kz"), ref("marked_n/kz")],
               "weighted": [ref("weighted_precision"), ref("overall_weights_after"),
                            note("Russian and Kazakh shares among the theme's on-topic matched posts, all layers")],
               "weighted by government channels": [ref("government_weighted_precision"), ref("government_weights_after"),
                                                   note("Russian and Kazakh shares among the theme's on-topic matched government posts")]})
        weights[t] = {k2: v[k2] for k2 in ("overall_pool_after", "overall_weights_after", "government_pool_after", "government_weights_after",
                                            "enters_F5_by_precision", "enters_F4_by_precision")}

    # --- table_channels
    C = Table("table_channels", ["layer", "channel", "posts in window", "comments open", "comments collected (by parent-post window)"])
    pc, r_pc = S.get("r0/r0_inventory.json", "per_channel")
    posts, r_posts = S.get("r0/r0_inventory.json", "posts_in_window_by_host")
    com, r_com = S.get("r0/r0_inventory.json", "comment_parent_hosts")
    lab = dict(LAYERS)
    rows = channel_order(pc)
    if len(rows) != 34 or len({r["channel"] for r in rows}) != 34:
        raise SystemExit(f"{len(rows)} channel rows, not 34 distinct")
    for r in rows:
        i = next(j for j, x in enumerate(pc) if x["channel"] == r["channel"])
        ref = lambda key: (r_pc[0], r_pc[1], f"{r_pc[2]}/{i}/{key}")     # noqa: E731
        C.add({"layer": lab[r["host"]], "channel": r["channel"], "posts in window": f"{r['posts']:,}",
               "comments open": "yes" if r["comments_enabled_in_window"] else "no",
               "comments collected (by parent-post window)": f"{r['comments_collected_in_window']:,}"},
              {"layer": [ref("host")], "channel": [ref("channel")], "posts in window": [ref("posts")],
               "comments open": [ref("comments_enabled_in_window"), note("table_corpus rule")],
               "comments collected (by parent-post window)": [ref("comments_collected_in_window")]})
    totals = {}
    for h, _ in LAYERS:
        ch = [r for r in rows if r["host"] == h]
        totals[h] = {"channels": len(ch), "open": sum(r["comments_enabled_in_window"] for r in ch),
                     "posts": sum(r["posts"] for r in ch), "comments": sum(r["comments_collected_in_window"] for r in ch)}
        if totals[h]["posts"] != posts[h] or totals[h]["comments"] != com[h]:
            raise SystemExit(f"{h}: channel sums {totals[h]} ≠ table_corpus sources ({posts[h]} posts, {com[h]} comments)")
    corpus = {"government": (7, 3, 27473, 196), "news": (9, 5, 28603, 149713), "blogger": (18, 15, 44381, 75485)}
    for h, want in corpus.items():
        got = tuple(totals[h][k] for k in ("channels", "open", "posts", "comments"))
        if got != want:
            raise SystemExit(f"{h}: {got} ≠ table_corpus_v2 {want}")

    md = {t.name: t.write() for t in (P, C)}
    rep = {"label": "article A extra tables (full article; read-only)", "run": r12.identity(), "sources": S.files, "flags": flags,
           "missing_cells": {t.name: t.missing for t in (P, C)}, "precision_weights": weights,
           "channel_totals_by_layer": totals, "tables_markdown": md}
    (OD / f"tables_extra_report{SUF}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for n in names:
        for e in (".csv", ".md", "_provenance.csv"):
            p = OD / f"{n}{SUF}{e}"
            print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    p = OD / f"tables_extra_report{SUF}.json"
    print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    print(json.dumps({"flags": flags, "missing": rep["missing_cells"]}, ensure_ascii=False))
    print("\n\n".join(md.values()))
    return 0


if __name__ == "__main__":
    rc = extra() if sys.argv[1:] == ["--extra"] else main() if not sys.argv[1:] else sys.exit(f"unknown arguments {sys.argv[1:]}")
    sys.stdout.flush()
    os._exit(rc)
