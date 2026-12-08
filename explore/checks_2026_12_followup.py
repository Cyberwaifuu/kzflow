# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import checks_2026_12 as ck  # noqa: E402

FOLLOWUP = ck.OUT / "followup"
BOOT_STREAM = 7
LINK_TAGS = ("digest", "conflict", "generic", "same occasion", "figures differ", "no event")
DECISION_TAGS = ("digest", "guidance", "briefing", "venue not stated", "error")
NOTE_SPELLINGS = {"some occassion": "same occasion"}
LANG_GROUPS = ("ru-ru", "kz-kz", "parallel or mixed")


def boot_rng():
    return np.random.default_rng(np.random.SeedSequence(ck.SEED).spawn(BOOT_STREAM + 1)[BOOT_STREAM])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def second_sheet_order(n_links: int, n_second: int, rng, *, replay: bool = True) -> np.ndarray:
    """Positions, within the second-sheet rows taken in pair_id order, in the order the second sheet lists them: the
    link_order stream first draws the link permutation and the side swaps (ck.sheets), then this permutation.
    """
    if replay:
        rng.permutation(n_links)
        rng.random(n_links)
    return rng.permutation(n_second)


def unchanged(exp: pd.DataFrame, ret: pd.DataFrame, id_col: str, cols, *, exact: bool = True) -> dict:
    """Rows, per column, whose returned cell equals the generated one (matched by id). Numbers within 1e-9."""
    m = exp.merge(ret, on=id_col, suffixes=("_g", "_r"))
    out = {}
    for c in cols:
        g, r = m[c + "_g"], m[c + "_r"]
        if pd.api.types.is_numeric_dtype(g):
            out[c] = int(((g.astype(float) - pd.to_numeric(r, errors="coerce")).abs() < 1e-9).sum())
            continue
        g, r = g.fillna("").astype(str), r.fillna("").astype(str)
        if not exact:
            g, r = g.str.strip().str.lower(), r.str.strip().str.lower()
        out[c] = int((g == r).sum())
    return out


def sheet_table(p: Path) -> tuple[pd.DataFrame, list]:
    import openpyxl
    wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
    rows = list(wb["labels"].iter_rows(values_only=True))
    names = wb.sheetnames
    wb.close()
    h = [None if x is None else str(x).strip() for x in rows[0]]
    return pd.DataFrame([list(r) + [None] * (len(h) - len(r)) for r in rows[1:] if r and r[0] is not None], columns=h), names


def normalise_note(note, spellings: dict = NOTE_SPELLINGS) -> str:
    """A tag written with another spelling, as in the returned sheets, counted as the tag of the clarifications."""
    import re
    n = str(note or "")
    for a, b in spellings.items():
        n = re.sub(re.escape(a), b, n, flags=re.IGNORECASE)
    return n


def tag_counts(notes, tags) -> dict:
    return {t: int(sum(ck.note_tag(n, t) for n in notes)) for t in tags}


def normalised_rows(lab: pd.DataFrame) -> dict:
    out = {}
    for a, b in NOTE_SPELLINGS.items():
        rows = lab.loc[lab["note"].str.lower().str.contains(a, regex=False), "id"].tolist()
        if rows:
            out[a] = {"to": b, "code_points": " ".join(f"U+{ord(c):04X}" for c in a), "rows": sorted(rows)}
    return out


def label_block(lab: pd.DataFrame, tags, *, normalise: bool = False) -> dict:
    r = {"labels": lab["label"].value_counts().to_dict(), "empty_label_ids": lab.loc[lab["label"] == "", "id"].tolist(),
         "notes_nonempty": int((lab["note"].str.strip() != "").sum()), "note_tags": tag_counts(lab["note"], tags)}
    if normalise:
        r["note_tags_normalised"] = tag_counts(lab["note"].map(normalise_note), tags)
        r["normalisation"] = normalised_rows(lab)
    return r


def generated_link_sheet(rb, K: pd.DataFrame) -> pd.DataFrame:
    mem = ck.load_mem(rb)
    txt = ck.texts_for(rb, list(K["sheet_a"]) + list(K["sheet_b"]))
    lang = ck.languages(rb, list(txt.index))
    th = ((mem["ts"] - mem["ts"].min()).dt.total_seconds() / 3600).set_axis(mem["doc_id"])
    return pd.DataFrame({"pair_id": K["pair_id"], "text A": txt[K["sheet_a"]].to_numpy(), "text B": txt[K["sheet_b"]].to_numpy(),
                         "language A": lang[K["sheet_a"]].to_numpy(), "language B": lang[K["sheet_b"]].to_numpy(),
                         "time gap (hours)": np.round(np.abs(th[K["sheet_a"]].to_numpy() - th[K["sheet_b"]].to_numpy()), 1)})


def sheet_check(exp: pd.DataFrame, path: Path, id_col: str, cols) -> dict:
    ret, names = sheet_table(path)
    return {"file": path.name, "sha256": sha(path), "sheets": names, "rows_generated": len(exp), "rows_returned": len(ret),
            "same_id_set": set(exp[id_col]) == set(ret[id_col]), "same_order": exp[id_col].tolist() == ret[id_col].tolist(),
            "cells_unchanged": unchanged(exp, ret, id_col, cols)}


def validate(links: Path, second: Path, decisions: Path) -> dict:
    import run_r_block as rb
    K = pd.read_csv(ck.OUT / "key_links.csv", dtype={"pair_id": str}).sort_values("pair_id").reset_index(drop=True)
    KD = pd.read_csv(ck.OUT / "key_decisions.csv", dtype={"post_id": str})
    F = generated_link_sheet(rb, K)
    cols = ["text A", "text B", "language A", "language B", "time gap (hours)"]
    F2 = F[K["in_second"].astype(bool).to_numpy()].reset_index(drop=True)
    F2 = F2.iloc[second_sheet_order(len(F), len(F2), ck.streams()["link_order"])].reset_index(drop=True)
    t = ck.texts_for(rb, KD["doc_id"].tolist())
    FD = pd.DataFrame({"post_id": KD["post_id"], "channel": KD["channel"], "decision day": KD["decision_day"],
                       "local time": KD["local_time"], "text": t[KD["doc_id"]].to_numpy()})
    res = {"links": {**sheet_check(F, links, "pair_id", cols), **label_block(ck.read_labels(links, "pair_id"), LINK_TAGS)},
           "second": {**sheet_check(F2, second, "pair_id", cols), **label_block(ck.read_labels(second, "pair_id"), LINK_TAGS, normalise=True)},
           "decisions": {**sheet_check(FD, decisions, "post_id", ["channel", "decision day", "local time", "text"]),
                         **label_block(ck.read_labels(decisions, "post_id"), DECISION_TAGS)}}
    for k, r in res.items():
        r["passed"] = bool(r["same_id_set"] and r["same_order"] and all(v == r["rows_generated"] for v in r["cells_unchanged"].values())
                           and r["rows_generated"] == r["rows_returned"] and not r["empty_label_ids"])
    return res


def language_group(lp: str) -> str:
    return lp if lp in ("ru-ru", "kz-kz", "kz-ru") else "parallel or mixed"


def counts(x: pd.DataFrame) -> dict:
    y = x[x["label"].isin(["0", "1"])]
    k = int((y["label"] == "1").sum())
    return {"n_labelled_0_1": len(y), "same_event": k, "unsure": int((x["label"] == "?").sum()),
            "share": None if len(y) == 0 else k / len(y), "wilson95": ck.wilson(k, len(y))}


def boot_cell_weighted(cells: dict, rng, b: int = ck.B, *, skip_empty: bool = True) -> dict:
    """Population-weighted share over cells {name: (population, 0/1 labels)}, percentile bootstrap within cells."""
    ks = [k for k, v in cells.items() if len(v[1]) or not skip_empty]
    w = np.array([cells[k][0] for k in ks], float)
    ys = [cells[k][1] for k in ks]
    est = float((w * np.array([y.mean() if len(y) else 0.0 for y in ys])).sum() / w.sum())
    draws = np.array([(w * np.array([y[rng.integers(0, len(y), len(y))].mean() if len(y) else 0.0 for y in ys])).sum() / w.sum()
                      for _ in range(b)])
    return {"estimate": est, "ci95_boot": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "population": int(sum(v[0] for v in cells.values())),
            "population_without_labels": {k: v[0] for k, v in cells.items() if not len(v[1])}}


def languages_numbers(links: Path) -> dict:
    sh = json.loads((ck.OUT / "sheets.json").read_text(encoding="utf-8"))
    K = pd.read_csv(ck.OUT / "key_links.csv", dtype={"pair_id": str})
    lab = ck.read_labels(links, "pair_id")
    d = K.merge(lab.rename(columns={"id": "pair_id"}), on="pair_id")
    d["lgroup"] = d["lang_pair"].map(language_group)
    pop, comp, rng = sh["discovery_population"], sh["cell_Y_composition"], boot_rng()
    res = {"inputs": {p.name: sha(p) for p in (ck.OUT / "key_links.csv", links, ck.OUT / "sheets.json")},
           "bootstrap_stream": f"SeedSequence({ck.SEED}).spawn({BOOT_STREAM + 1})[{BOOT_STREAM}]", "B": ck.B, "cells": {}}
    for s in ck.STRATA:
        for c in ("X", "Y"):
            x = d[(d["stratum"] == s) & (d["cell"] == c)]
            r = {"population": pop[f"{s}|{c}"], **counts(x)}
            if c == "Y":
                pg = {}
                for lp, n in comp[s].items():
                    pg[language_group(lp)] = pg.get(language_group(lp), 0) + n
                r["by_language_pair"] = {g: {"population": pg.get(g, 0), **counts(x[x["lgroup"] == g])} for g in LANG_GROUPS}
            res["cells"][f"{s}|{c}"] = r

    def y01(x):
        return (x.loc[x["label"].isin(["0", "1"]), "label"] == "1").to_numpy(float)

    def sub(s, col, v):
        return d[(d["stratum"] == s) & (d[col] == v)]
    res["stratum_cell_weighted"] = {s: boot_cell_weighted({c: (pop[f"{s}|{c}"], y01(sub(s, "cell", c))) for c in ("X", "Y")}, rng)
                                    for s in ck.LINKED}
    by = {s: res["cells"][f"{s}|Y"]["by_language_pair"] for s in ck.LINKED}
    res["rule1_cross_language_kz_ru"] = boot_cell_weighted({s: (pop[f"{s}|X"], y01(sub(s, "cell", "X"))) for s in ck.LINKED}, rng)
    res["rule1_same_language_ru_ru_kz_kz"] = boot_cell_weighted(
        {f"{s}|{g}": (by[s][g]["population"], y01(sub(s, "lgroup", g))) for s in ck.LINKED for g in ("ru-ru", "kz-kz")}, rng)
    res["rule1_parallel_or_mixed"] = boot_cell_weighted(
        {s: (by[s]["parallel or mixed"]["population"], y01(sub(s, "lgroup", "parallel or mixed"))) for s in ck.LINKED}, rng)
    return res


def tie_counts(E: np.ndarray, ts_h: np.ndarray, chan: np.ndarray, best: np.ndarray, *, window_h: float = ck.WINDOW_H,
               block: int = 512, window: bool = True) -> np.ndarray:
    """Per post, the candidates (other channel, within 48 h) whose cosine equals its best one; 0 without a candidate."""
    n = len(E)
    out = np.zeros(n, int)
    for s in range(0, n, block):
        e = min(n, s + block)
        lo = np.searchsorted(ts_h, ts_h[s] - window_h, "left") if window else 0
        hi = np.searchsorted(ts_h, ts_h[e - 1] + window_h, "right") if window else n
        S = E[s:e] @ E[lo:hi].T
        mask = chan[s:e, None] == chan[None, lo:hi]
        if window:
            mask |= np.abs(ts_h[s:e, None] - ts_h[None, lo:hi]) > window_h
        S[mask] = -np.inf
        v = best[s:e]
        out[s:e] = np.where(np.isfinite(v), (S == v[:, None]).sum(1), 0)
    return out


def links_per_post(doc_a, doc_b) -> pd.Series:
    return pd.concat([pd.Series(doc_a), pd.Series(doc_b)]).value_counts()


def ties() -> dict:
    import r3_pairs as r3
    import run_r_block as rb
    mem, z, meta = ck.load_neighbours(rb)
    lk = rb.pio.read_parquet(rb.OUTS / "g10" / "links.parquet")
    per_post = links_per_post(lk["doc_a"], lk["doc_b"])
    is_news = mem["doc_id"].isin(set(z["news_doc_id"])).to_numpy()
    E = np.zeros((len(mem), 384), dtype=np.float32)
    st = r3.store_rows(mem.loc[~is_news, "doc_id"].tolist())
    E[~is_news] = np.stack(st.reindex(mem.loc[~is_news, "doc_id"]).to_numpy())
    E[is_news] = pd.Series(list(z["E_news"]), index=z["news_doc_id"]).reindex(mem.loc[is_news, "doc_id"]).to_numpy().tolist()
    E = r3.norm(E.astype(np.float32))
    ts_h = ((mem["ts"] - mem["ts"].min()).dt.total_seconds() / 3600).to_numpy()
    chan = pd.factorize(mem["channel"])[0]
    cp = ck.candidate_pass(E, ts_h, chan)
    if not ((cp["nn"] == z["nn"]).all() and np.array_equal(cp["best"], z["best"])):
        raise SystemExit("recomputed nearest candidates differ from neighbours.npz")
    best, thr = z["best"], float(z["thr"])
    nt = tie_counts(E, ts_h, chan, best)
    tie = nt > 1
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    linked = np.zeros(len(mem), bool)
    linked[pos[lk["doc_a"]].to_numpy()] = True
    linked[pos[lk["doc_b"]].to_numpy()] = True
    return {"neighbours_npz_sha256": meta["npz_sha256"], "recomputed_nn_and_best_equal_npz": True,
            "posts_in_links": int(per_post.size), "max_links_per_post": int(per_post.max()), "posts_with_2plus_links": int((per_post > 1).sum()),
            "posts": len(mem), "posts_with_tied_best_candidate": int(tie.sum()), "tied_with_best_at_or_above_tau": int((tie & (best >= thr)).sum()),
            "tied_and_linked": int((tie & linked).sum()),
            "tie_sizes": {int(k): int(v) for k, v in pd.Series(nt[tie]).value_counts().sort_index().items()}}


def cross_table(a: pd.Series, b: pd.Series, *, both_answered: bool = True) -> dict:
    """First annotator by second over pairs both labelled 0 or 1."""
    if both_answered:
        keep = a.isin(["0", "1"]) & b.isin(["0", "1"])
        a, b = a[keep], b[keep]
    else:
        a, b = a.where(a.isin(["0", "1"]), "0"), b.where(b.isin(["0", "1"]), "0")
    return {f"first {x} / second {y}": int(((a == x) & (b == y)).sum()) for x in ("1", "0") for y in ("1", "0")}


def agreement(links: Path, second: Path) -> dict:
    K = pd.read_csv(ck.OUT / "key_links.csv", dtype={"pair_id": str})
    a = ck.read_labels(links, "pair_id")
    b = ck.read_labels(second, "pair_id")
    norm = normalised_rows(b)
    b["note"] = b["note"].map(normalise_note)
    j = b.merge(a, on="id", suffixes=("_b", "_a")).merge(K[["pair_id", "stratum", "cell"]], left_on="id", right_on="pair_id")
    both = j[j["label_a"].isin(["0", "1"]) & j["label_b"].isin(["0", "1"])]
    uns = j[(j["label_a"] == "?") | (j["label_b"] == "?")]
    dis = both[both["label_a"] != both["label_b"]]
    return {"inputs": {p.name: sha(p) for p in (links, second, ck.OUT / "key_links.csv", ck.OUT / "kappa_checks.json")},
            "normalisation": norm, "pairs": len(j), "pairs_both_0_1": len(both),
            "table_first_by_second": cross_table(j["label_a"], j["label_b"]),
            "pairs_with_unsure": {"either": len(uns), "first_only": int(((j["label_a"] == "?") & (j["label_b"] != "?")).sum()),
                                  "second_only": int(((j["label_b"] == "?") & (j["label_a"] != "?")).sum()),
                                  "both": int(((j["label_a"] == "?") & (j["label_b"] == "?")).sum()),
                                  "unsure_pair_strata": uns["stratum"].value_counts().to_dict(),
                                  "unsure_pair_other_label": {f"first {x} / second {y}": int(v) for (x, y), v in uns.groupby(["label_a", "label_b"]).size().items()}},
            "agreement_per_stratum": {s: {"pairs_both_0_1": int((both["stratum"] == s).sum()),
                                          "agree": int(((both["stratum"] == s) & (both["label_a"] == both["label_b"])).sum())} for s in ck.STRATA},
            "disagreements": {"n": len(dis),
                              "by_stratum_and_direction": {f"{s} first {x} / second {y}": int(v) for (s, x, y), v in dis.groupby(["stratum", "label_a", "label_b"]).size().items()},
                              "with_tag_from_either": {t: int(sum(ck.note_tag(p, t) or ck.note_tag(q, t) for p, q in zip(dis["note_a"], dis["note_b"]))) for t in LINK_TAGS},
                              "with_tag_first": tag_counts(dis["note_a"], LINK_TAGS), "with_tag_second": tag_counts(dis["note_b"], LINK_TAGS),
                              "with_any_note_from_either": int(((dis["note_a"].str.strip() != "") | (dis["note_b"].str.strip() != "")).sum()),
                              "with_no_note": int(((dis["note_a"].str.strip() == "") & (dis["note_b"].str.strip() == "")).sum())},
            "second_sheet_note_tags_normalised": tag_counts(b["note"], LINK_TAGS)}


MODES = {"--validate": ("validation.json", lambda: validate(ck.arg("--links"), ck.arg("--second"), ck.arg("--decisions"))),
         "--languages": ("languages.json", lambda: languages_numbers(ck.arg("--links"))),
         "--ties": ("ties.json", ties),
         "--agreement": ("agreement.json", lambda: agreement(ck.arg("--links"), ck.arg("--second")))}


def main() -> int:
    mode = [m for m in MODES if m in sys.argv]
    if len(mode) != 1:
        raise SystemExit("mode: --validate --links F --second F --decisions F | --languages --links F | --ties"
                         " | --agreement --links F --second F; optional --smoke DIR")
    smoke = "--smoke" in sys.argv
    idt = ck.identity(smoke)
    if not smoke:
        ck.require_clean(idt)
    out = (ck.arg("--smoke") if smoke else FOLLOWUP) / MODES[mode[0]][0]
    if out.exists():
        raise SystemExit(f"{out.name} exists; never overwritten")
    res = {"label": f"D30 follow-up {mode[0][2:]} (read-only, descriptive)", "run": idt,
           "followup_script_sha256": sha(Path(__file__)), **MODES[mode[0]][1]()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, sha(out))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
