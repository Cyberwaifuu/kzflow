# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement_v13 as ag  # noqa: E402
import parquet_io as pio  # noqa: E402
import stage_done as sd  # noqa: E402
import wave2_kappa as wk  # noqa: E402

BOOT_B = ag.BOOT_B
BOOT_SEED = ag.BOOT_SEED
STATS = ("kappa", "alpha", "ac1", "alpha_ordinal")


def kripp_alpha_nominal(a, b, cats: tuple) -> float | None:
    """α Криппендорфа, номинальная метрика, два кодировщика без пропусков: 1 - (N - 1)*D_o / Σ_{c≠k} n_c n_k."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("разная длина")
    n = len(a)
    if n == 0:
        return None
    N = 2 * n
    counts = [a.count(c) + b.count(c) for c in cats]
    D = sum(x != y for x, y in zip(a, b))
    denom = N * N - sum(v * v for v in counts)
    if denom <= 0:
        return None
    return 1.0 - (N - 1) * 2 * D / denom


def kripp_alpha_ordinal(a, b, cats: tuple) -> float | None:
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("разная длина")
    if not a:
        return None
    q = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((q, q))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1
        o[idx[y], idx[x]] += 1
    n_c = o.sum(axis=1)
    N = float(n_c.sum())
    cum = np.r_[0.0, np.cumsum(n_c)]
    d2 = np.zeros((q, q))
    for i in range(q):
        for j in range(q):
            lo, hi = min(i, j), max(i, j)
            d2[i, j] = (cum[hi + 1] - cum[lo] - (n_c[i] + n_c[j]) / 2) ** 2
    de = float((np.outer(n_c, n_c) * d2).sum())
    if de <= 0:
        return None
    return 1.0 - (N - 1) * float((o * d2).sum()) / de


def sentiment_stats(f: pd.DataFrame) -> dict:
    """κ, α и AC1 тональности на документах, которые оба разметчика отнесли к экономике (подмножество agreement_v13)."""
    so, sc_, cats, _ = ag.stat_pairs(f)["sentiment"]
    return {"n": len(so), "kappa": wk.cohen_kappa(so, sc_, cats), "alpha": kripp_alpha_nominal(so, sc_, cats),
            "ac1": wk.gwet_ac1(so, sc_, wk.SENT_CATS), "alpha_ordinal": kripp_alpha_ordinal(so, sc_, cats)}


def bootstrap(f: pd.DataFrame, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(f)
    draws: dict = {k: [] for k in STATS}
    undefined = {k: 0 for k in STATS}
    for _ in range(B):
        g = f.iloc[rng.integers(0, n, size=n)]
        s = sentiment_stats(g)
        for k in STATS:
            if s[k] is None:
                undefined[k] += 1
            else:
                draws[k].append(s[k])
    out = {}
    for k in STATS:
        lo, hi = (np.quantile(draws[k], [0.025, 0.975]) if draws[k] else (None, None))
        out[k] = {"lo": None if lo is None else float(lo), "hi": None if hi is None else float(hi), "undefined": undefined[k], "defined": len(draws[k])}
    return out


def population_frame(out_dir: Path = ag.AGREE_DIR) -> pd.DataFrame:
    if not ag.frozen_ok(out_dir):
        raise SystemExit("метки владельца не заморожены или снимок изменён")
    key = ag.verify_sealed_key(out_dir)
    rec = json.loads((out_dir / ag.FROZEN_RECORD_NAME).read_text(encoding="utf-8"))
    fdir = out_dir / ag.LABELLING_DIRNAME / ag.FROZEN_DIRNAME
    owner = pio.read_parquet(fdir / rec["labels_file"])
    events = (fdir / rec["events_file"]).read_text(encoding="utf-8").splitlines()
    coder = pio.read_parquet(out_dir / ag.RETURNS_DIRNAME / ag.IMPORT_NAME)
    order_ids = key["item_id"].tolist()
    if list(owner["doc_id"]) != order_ids or list(coder["doc_id"]) != order_ids:
        raise SystemExit("позиции снимка или импорта не совпадают с порядком пакета")
    pop = ag.prefix_population(order_ids, ag.done_by_deadline(ag.last_saves_owner(events)), ag.done_by_deadline(ag.last_saves_coder(coder)))
    if not pop["defined"]:
        raise SystemExit("популяция не определена")
    n = pop["n"]
    return pd.DataFrame({"o_rel": owner["label_relevance"].iloc[:n].to_numpy(), "c_rel": coder["label_relevance"].iloc[:n].to_numpy(),
                         "o_sent": owner["label_sentiment"].iloc[:n].astype(int).to_numpy(), "c_sent": coder["label_sentiment"].iloc[:n].astype(int).to_numpy(),
                         "layer": key["actor_type"].iloc[:n].to_numpy(), "stratum": key["stratum"].iloc[:n].to_numpy(),
                         "weight": key["weight"].iloc[:n].to_numpy(dtype=float)})


def run(out: Path, recorded: Path = ag.RESULTS_PATH) -> dict:
    import relevance_v0 as rv
    f = population_frame()
    s = sentiment_stats(f)
    boot = bootstrap(f)
    rec = json.loads(Path(recorded).read_text(encoding="utf-8"))["primary"]["statistics"]["sentiment"]
    if not (s["kappa"] == rec["estimate"] and [boot["kappa"]["lo"], boot["kappa"]["hi"]] == rec["ci"] and s["n"] == rec["n"]):
        raise SystemExit("записанная κ тональности или её интервал не воспроизведены: ничего не записано")
    summary = {"run_identity": rv.run_identity(), "population": {"n_documents": int(len(f)), "n_both_economic": s["n"]},
               "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "method": "percentile; documents of the population resampled; the both-economic subset recomputed; the same resamples as the recorded kappa"},
               "reproduced_kappa": {"estimate": s["kappa"], "ci": [boot["kappa"]["lo"], boot["kappa"]["hi"]]},
               "alpha_nominal": {"estimate": s["alpha"], "ci": [boot["alpha"]["lo"], boot["alpha"]["hi"]], "undefined_resamples": boot["alpha"]["undefined"]},
               "ac1": {"estimate": s["ac1"], "ci": [boot["ac1"]["lo"], boot["ac1"]["hi"]], "undefined_resamples": boot["ac1"]["undefined"]},
               "note": "labels only; no model score; aggregates only"}
    rv.write_summary(summary, Path(out))
    return summary


def run_ordinal(out: Path, recorded: Path = ag.RESULTS_PATH) -> dict:
    """Порядковая α (добавлена после номинальной): та же популяция и ресэмплы; κ и номинальная α воспроизводятся."""
    import relevance_v0 as rv
    f = population_frame()
    s, boot = sentiment_stats(f), bootstrap(f)
    rec = json.loads(Path(recorded).read_text(encoding="utf-8"))["primary"]["statistics"]
    if not (s["kappa"] == rec["sentiment"]["estimate"] and [boot["kappa"]["lo"], boot["kappa"]["hi"]] == rec["sentiment"]["ci"]):
        raise SystemExit("записанная κ тональности не воспроизведена: ничего не записано")
    summary = {"run_identity": rv.run_identity(), "population": {"n_documents": int(len(f)), "n_both_economic": s["n"]},
               "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "method": "as agreement_item16.json"},
               "alpha_nominal_reproduced": {"estimate": s["alpha"], "ci": [boot["alpha"]["lo"], boot["alpha"]["hi"]]},
               "alpha_ordinal": {"estimate": s["alpha_ordinal"], "ci": [boot["alpha_ordinal"]["lo"], boot["alpha_ordinal"]["hi"]],
                                 "undefined_resamples": boot["alpha_ordinal"]["undefined"]},
               "linear_kappa_recorded": {"estimate": rec["sentiment_linear"]["estimate"], "ci": rec["sentiment_linear"]["ci"]},
               "note": "ordinal alpha added on 2026-11-06 after the nominal value was seen; descriptive; labels only"}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Пункт аудита 16: α Криппендорфа и AC1 для тональности")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ordinal", action="store_true", help="только порядковая α (добавлена после номинальной)")
    a = p.parse_args(argv)
    if a.ordinal:
        s = run_ordinal(a.out)
        print(f"порядковая α: {a.out}; {s['alpha_ordinal']['estimate']:.3f}", flush=True)
        sd.verified("agreement item 16 ordinal", [] if a.out.is_file() else [f"нет {a.out}"])
        return 0
    s = run(a.out)
    print(f"пункт 16: {a.out}; κ воспроизведена; α {s['alpha_nominal']['estimate']:.3f}; AC1 {s['ac1']['estimate']:.3f}", flush=True)
    sd.verified("agreement item 16", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
