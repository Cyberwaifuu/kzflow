from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Callable

import relevance_bilstm as rb
import relevance_cv as rcv
import relevance_diagnostics as rdg
import relevance_encoders as renc
import relevance_select as rs
import relevance_v0 as rv

REPORT_PATH: Path = rv.PROJECT_ROOT / "docs" / "RELEVANCE_CLASSIFIER_V0_2026-10-01.md"
GEN_RE = re.compile(r"<!-- gen:(?P<name>[\w.\-]+) -->(?P<body>.*?)<!-- /gen -->", re.S)
OPEN_RE = re.compile(r"<!-- gen:[\w.\-]+ -->")
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*%?")
COST_MIN_BLOCK: int = 20
ABLATION_VARIANT: str = "ru"
FAMILY_ORDER: tuple[str, ...] = ("M1", *(f"M3 {e}" for e in renc.ENCODERS), "M2")
# Блок errata - единственное место, где набранные числа разрешены: поправки цитируют
# цифры других документов, которые ни одна сводка не рендерит. Блок явный и узкий:
ERRATA_RE = re.compile(r"^## Errata \((?P<date>\d{4}-\d{2}-\d{2})\)[ \t]*\r?\n(?:[ \t]*\r?\n)*"
                       r"<!-- errata (?P=date) -->(?P<body>.*?)<!-- /errata -->", re.S | re.M)
ERRATA_MARK_RE = re.compile(r"<!-- /?errata\b[^>]*-->")
CODE_SPAN_RE = re.compile(r"`[^`\n]*`")
_LETTER_RE = re.compile(r"[^\W\d_]")
FENCE_RE = re.compile(r"```(?P<lang>[\w+-]*)[^\n]*\n(?P<body>.*?)```", re.S)
CODE_LANGS: frozenset[str] = frozenset({"powershell", "ps1", "pwsh", "bash", "sh", "shell", "python", "py", "cmd", "bat"})
_COMMENT_START_RE = re.compile(r"(?:^|(?<=\s))#")
# Что в прозе числом не считается целиком: gen и errata (блоки кода - FENCE_RE).
BLOCK_MASKS: tuple[re.Pattern, ...] = (GEN_RE, ERRATA_RE)
# Оценки времени шагов §C2.0, набранные до прогонов 2026-10-02; рендерятся блоком
# c2.run_times рядом со временем, записанным в сводках. Иске дейінгі уақыт бағалары.
PLANNED_RUN_TIMES: tuple[tuple[str, str, str], ...] = (
    ("1", "checkpoint-1 summary and OOV", "about 6 min"),
    ("2", "M1 cross-validation", "about 3 min"),
    ("3", "M3: encode, then cross-validate", "about 1 h in total"),
    ("4", "M2: BiLSTM cross-validation", "about 1–3 h"),
    ("5", "selection", "about 1 min"),
)
# Что не считается числом после маскировки `кода`: даты, хэши, ссылки, нумерация.
MASKS: tuple[re.Pattern, ...] = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}\b"),
    re.compile(r"§[\w.\-–]+"),
    re.compile(r"\b[Cc]heckpoints?[\s-]+\d+(?:\s*[–/,-]\s*\d+)*"),
    re.compile(r"\b[Ii]tems?\s+\d+(?:\s*[–,-]\s*\d+)*(?:\s+and\s+\d+)?"),
    re.compile(r"\bпп?\.\s*\d+(?:\s*[–,-]\s*\d+)*"),
    re.compile(r"\b[Ww]ave\s+\d+"),
    re.compile(r"^\s*\d+\.\s", re.M),
    re.compile(r"\bR\.\d+\b"),
)


class Summaries:
    """Сводки JSON каталога (по имени файла без .json); нет файла - None."""

    def __init__(self, directory: Path = rv.SUMMARY_DIR):
        self.dir = Path(directory)
        self._cache: dict[str, dict | None] = {}

    def get(self, name: str) -> dict | None:
        if name not in self._cache:
            path = self.dir / f"{name}.json"
            self._cache[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return self._cache[name]

    def cv_files(self) -> list[tuple[str, dict]]:
        """Сводки CV в порядке M1, M3 (по энкодерам), M2; смоуки пропускаются."""
        names = ["cv_m1"] + [f"cv_m3_{e}" for e in renc.ENCODERS] + ["cv_m2"]
        return [(n, s) for n in names if (s := self.get(n)) is not None]


def _f(x, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(pair, nd: int = 3) -> str:
    return "—" if not pair or pair[0] is None else f"[{pair[0]:.{nd}f}, {pair[1]:.{nd}f}]"


def _range(values, nd: int = 2) -> str:
    v = [x for x in values if x is not None]
    return "—" if not v else f"{min(v):.{nd}f}–{max(v):.{nd}f}"


def _int(x) -> str:
    return f"{int(x):,}"


def _sf(x, nd: int = 3) -> str:
    """Число со знаком (разности). / Таңбалы сан."""
    return "—" if x is None else f"{x:+.{nd}f}"


def _vci(d: dict, key: str) -> str:
    """Значение и CI из записи метрик: «0.620 [0.569, 0.671]»."""
    return f"{_f(d.get(key))} {_ci(d.get(f'{key}_ci'))}"


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(h.replace("|", "\\|") for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(out)


def _pending(name: str) -> str:
    return f"_pending: `{name}.json` is not produced yet._"


def _short(label: str, variant: str | None = None) -> str:
    """m3|e5-small|long=b|kw=self -> M3 e5-small (b) kw=self [mean]."""
    parts = label.split("|")
    model = parts[0].upper()
    fields = dict(p.split("=", 1) for p in parts if "=" in p)
    enc = f" {parts[1]}" if model == "M3" else ""
    long = f" ({fields['long']})" if "long" in fields else ""
    return f"{model}{enc}{long} kw={fields.get('kw', '?')}" + (f" {variant}" if variant else "")


# Константы кода
CONSTS: dict[str, Callable[[], str]] = {
    "recall_target": lambda: f"{rcv.RECALL_TARGET:.2f}",
    "fixed_threshold": lambda: f"{rcv.FIXED_THRESHOLD:.1f}",
    "max_tokens": lambda: str(rv.MAX_TOKENS),
    "long_tokens": lambda: str(renc.LONG_TOKENS),
    "n_folds": lambda: str(rv.N_FOLDS),
    "fold_seed": lambda: str(rv.FOLD_SEED),
    "min_cell": lambda: str(rv.MIN_CELL),
    "inner_splits": lambda: str(rcv.INNER_SPLITS),
    "bootstrap_b": lambda: f"{rcv.BOOTSTRAP_B:,}",
    "v5_sample_per_cell": lambda: str(rcv.V5_SAMPLE_PER_CELL),
    "memory_limit_gb": lambda: f"{rcv.MEMORY_LIMIT_MB / 1024:.1f}",
    "hidden": lambda: str(rb.HIDDEN),
    "max_epochs": lambda: str(rb.MAX_EPOCHS),
    "patience": lambda: str(rb.PATIENCE),
    "list_n": lambda: str(rs.LIST_N),
    "snippet": lambda: str(rs.SNIPPET),
    "cost_min_block": lambda: str(COST_MIN_BLOCK),
}


# Checkpoint 1
def c1_labels(s: Summaries) -> str:
    c1 = s.get("checkpoint1_summary")
    if c1 is None:
        return _pending("checkpoint1_summary")
    lab, san = c1["labels"], c1["sanity"]
    rows = [[src, _int(v["n"]), _int(v["on"]),
             ", ".join(f"conf {k} → {n}" for k, n in sorted(lab["on_by_confidence"][src].items()))]
            for src, v in lab["by_source"].items()]
    rows.append(["all", _int(san["rows_in"]), _int(sum(v["on"] for v in lab["by_source"].values())), ""])
    return (_table(["source", "documents", "on-topic", "on-topic by confidence"], rows) + "\n\n"
            + _table(["joined to v5", "parallel documents", "training units", "posts (parent null → 0)",
                      "stored layer ≠ v5 layer", "stored language ≠ v5 language"],
                     [[_int(san["rows_joined_v5"]), _int(san["parallel_docs"]), _int(san["training_units"]),
                       _int(san["parent_null_posts"]), _int(san["stored_layer_ne_v5_layer"]),
                       _int(san["stored_lang_ne_v5_lang"])]]))


def c1_lang_layer_source(s: Summaries) -> str:
    c1 = s.get("checkpoint1_summary")
    if c1 is None:
        return _pending("checkpoint1_summary")
    cells = c1["labels"]["by_lang_v5_layer_source"]
    langs = ["ru", "kz", "parallel", "mixed", "other"]
    rows = []
    for src in ("gold", "recall"):
        for layer in ("government", "blogger", "mass"):
            row = [src, layer]
            for lang in langs:
                c = cells.get(f"{src}|{layer}|{lang}")
                row.append("—" if c is None else f"{c['on']} / {c['off']}")
            rows.append(row)
    return _table(["source", "layer"] + [f"{lang} (on / off)" for lang in langs], rows)


def c1_frame_g(s: Summaries) -> str:
    c1 = s.get("checkpoint1_summary")
    if c1 is None:
        return _pending("checkpoint1_summary")
    g = c1["frame_g"]
    rows = [[st["stratum"], _int(st["N"]), _int(st["n"]), f"{st['days']} ({st['days_reached']})",
             f"{st['pi_min']:g}–{st['pi_max']:g}", _int(st["zero_pi_units"]),
             f"{100 * st['zero_pi_share']:.1f} %" + (f", {st['zero_pi_days'][0]}…{st['zero_pi_days'][1]}"
                                                    if st["zero_pi_days"] else "")]
            for st in g["strata"]]
    mc = g["mc_check"] or {}
    facts = [["eligible v1 documents", _int(g["population_eligible_v1"])],
             ["population with π > 0 (Frame G)", _int(g["population_pi_gt_0"])],
             ["coverage gap (π = 0) by stratum", ", ".join(f"{k} {v}" for k, v in g["gap_by_stratum"].items())],
             ["gold weights 1/π, min / max / sum", f"{g['weights']['min']:g} / {g['weights']['max']:g} / "
                                                  f"{g['weights']['sum']:,.0f}"],
             ["Kish n_eff by layer / all", ", ".join(f"{k} {v}" for k, v in g["kish_neff_by_layer"].items())
              + f" / {g['kish_neff_all']}"]]
    if mc:
        facts += [["Monte-Carlo runs, seconds", f"{mc['runs']:,}, {mc['seconds']}"],
                  ["share |z| > 3 (normal)", f"{mc['share_abs_z_gt_3']} ({mc['expected_share_abs_z_gt_3_normal']})"],
                  ["max |z|; max |freq − π| (max MC SE)",
                   f"{mc['max_abs_z']}; {mc['max_abs_freq_minus_pi']} ({mc['max_mc_se']})"],
                  ["π = 0 units ever selected; π = 1 units not always selected",
                   f"{mc['pi0_units_ever_selected']}; {mc['pi1_units_not_always_selected']}"],
                  ["largest channel in any run / cap", f"{mc['max_docs_one_channel']} / {mc['channel_cap']}"]]
    return (_table(["stratum", "N_h", "n_h", "days (reached)", "π min–max", "π = 0 units", "π = 0 share, days"], rows)
            + "\n\n" + _table(["fact", "value"], facts))


def c1_frame_r(s: Summaries) -> str:
    c1 = s.get("checkpoint1_summary")
    if c1 is None:
        return _pending("checkpoint1_summary")
    r = c1["frame_r"]
    rows = []
    for layer in ("government", "blogger", "mass"):
        row = [layer]
        for lang in ("ru", "kz", "mixed"):
            k = f"{layer}|{lang}"
            row.append(f"{r['pool_10_280'][k]:,} / {r['n_h'].get(k, 0)} ({r['weight_by_cell'].get(k, 0):,.1f})")
        row += [r["gap"].get(f"{layer}|other", 0), r["kish_neff_by_layer"][layer]]
        rows.append(row)
    return (_table(["layer", "ru N/n (w)", "kz N/n (w)", "mixed N/n (w)", "other (gap)", "Kish n_eff"], rows)
            + f"\n\nAll recall documents: Kish n_eff {r['kish_neff_all']}.")


def c1_fold_merge(s: Summaries) -> str:
    c1 = s.get("checkpoint1_summary")
    if c1 is None:
        return _pending("checkpoint1_summary")
    f = c1["folds"]
    before = f.get("cell_sizes_before_merge")
    if before is None:
        return _pending("checkpoint1_summary (cell_sizes_before_merge)")
    rows = [[src, dst, before[src], before.get(dst, 0), f["cell_sizes"][dst],
             ", ".join(f"`{d['doc_id_v3']}` ({d['language']})" for d in f["merged_docs"][src])]
            for src, dst in f["merges"].items()]
    small = min(f["cell_sizes"].items(), key=lambda kv: kv[1])
    return (_table(["merged cell", "into", "documents", "target before", "target after", "documents merged"], rows)
            + f"\n\nSmallest cell after merging: {small[0]} = {small[1]}. "
              f"Group violations: {len(f['group_violations'])}.")


def c1_folds(s: Summaries) -> str:
    c1 = s.get("checkpoint1_summary")
    if c1 is None:
        return _pending("checkpoint1_summary")
    rows = []
    for t in c1["folds"]["table"]:
        lay, on, lang = t["by_layer"], t["on_by_layer"], t["by_lang_v5"]
        rows.append([t["fold"], t["n"], t["on_topic"],
                     f"{t['by_source'].get('gold', 0)} / {t['by_source'].get('recall', 0)}",
                     " / ".join(str(lay.get(k, 0)) for k in ("government", "blogger", "mass")),
                     " / ".join(str(on.get(k, 0)) for k in ("government", "blogger", "mass")),
                     " / ".join(str(lang.get(k, 0)) for k in ("ru", "kz", "parallel", "mixed")),
                     t["units_after_split"]])
    return _table(["fold", "n", "on", "gold / recall", "gov / blog / mass", "on: gov / blog / mass",
                   "ru / kz / parallel / mixed", "units"], rows)


def c1_model_config(s: Summaries) -> str:
    """Конфигурации моделей - из кода (rv.MODEL_CONFIG), не из прозы."""
    rows = []
    for model in ("M1", "M2", "M3"):
        for key, value in rv.MODEL_CONFIG[model].items():
            if key == "encoders":
                value = "; ".join(f"{n}: {e['repo']} @ {e['revision'][:8]}, prefix “{e['prefix']}”"
                                  for n, e in value.items())
            rows.append([model, key, value])
    rows += [["all", key, rv.MODEL_CONFIG[key]] for key in ("threshold", "calibration", "training_weights")]
    rows.append(["all", "keyword sets", "; ".join(f"{k}: {v}" for k, v in rv.KEYWORD_SETS.items())])
    return _table(["model", "item", "value"], rows)


def c1_smoke(s: Summaries) -> str:
    rows = []
    for name in renc.ENCODERS:
        sm = s.get(f"smoke_{name}")
        if sm is None:
            continue
        lt, est = sm["labelled_truncation"], sm["v5_estimate"]
        rows.append([name, sm["sanity"]["rows_in"], f"{sm['memory']['after_encode']['peak_working_set_mb']:,.0f}",
                     sm["timing"]["units_per_s"], est["hours_by_units"],
                     f"{lt['truncated']} of {lt['units']} ("
                     + ", ".join(f"{k} {v['truncated']}/{v['units']}" for k, v in lt["by_layer"].items()) + ")",
                     " / ".join(f"{k} {v:,}" for k, v in est["truncated_units_by_layer"].items())])
    if not rows:
        return _pending("smoke_<encoder>")
    return _table(["encoder", "v5 docs", "peak working set MB", "units/s", "all v5, hours",
                   "labelled units truncated at max tokens", "v5 units truncated (estimate)"], rows)


def r_oov(s: Summaries) -> str:
    o = s.get("oov_bilstm")
    if o is None:
        return _pending("oov_bilstm")
    rows = [["before: tokens of the labelled units", f"{o['labelled_vocab_tokens']:,}",
             f"{100 * o['oov_before']:.2f} %", f"{100 * o['docs_with_oov_before']:.1f} %",
             " / ".join(f"{100 * o['by_layer'][k]['oov_before']:.1f} %" for k in ("government", "blogger", "mass"))],
            ["after: full matrix", f"{o['full_matrix_rows']:,}", f"{100 * o['oov_after']:.2f} %", "—",
             " / ".join(f"{100 * o['by_layer'][k]['oov_after']:.1f} %" for k in ("government", "blogger", "mass"))]]
    return (_table(["vocabulary", "rows", "OOV tokens", "units with ≥ 1 OOV token", "gov / blog / mass"], rows)
            + f"\n\nSample: {o['sanity']['docs']:,} v5 documents ({o['sanity']['units']:,} units, "
              f"{o['tokens']:,} tokens). Tokenizer's own `<unk>`: {100 * o['tokenizer_unk_share']:.2f} %.")


# Checkpoint 2
def _duration(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds < 3600 else f"{seconds / 3600:.2f} h"


def c2_run_times(s: Summaries) -> str:
    """Шаги §C2.0: оценка до прогона (PLANNED_RUN_TIMES) и время, записанное в сводках:"""
    def configs(name: str) -> float | None:
        sm = s.get(name)
        return None if sm is None else sum(float(c.get("seconds", 0)) for c in sm.get("configs", {}).values())

    def encode(enc: str) -> float | None:
        sm = s.get(f"encode_{enc}")
        return None if sm is None else sum(float(v.get("seconds", 0)) for v in sm.get("variants", {}).values())

    m2 = s.get("cv_m2")
    parts3 = [encode(e) for e in renc.ENCODERS] + [configs(f"cv_m3_{e}") for e in renc.ENCODERS]
    recorded = {
        "1": "not recorded in the summaries",
        "2": _pending("cv_m1") if configs("cv_m1") is None else _duration(configs("cv_m1")),
        "3": "pending: encode or cv summaries missing" if None in parts3 else _duration(sum(parts3)),
        "4": _pending("cv_m2") if m2 is None else _duration(float(m2.get("seconds_total", 0))),
        "5": "not recorded in the summaries",
    }
    return _table(["step", "command", "planned before the run", "run time recorded in the summaries"],
                  [[step, what, planned, recorded[step]] for step, what, planned in PLANNED_RUN_TIMES])


def c2_identity(s: Summaries) -> str:
    rows = []
    for name in (["checkpoint1_summary", "oov_bilstm", "cv_m1"] + [f"encode_{e}" for e in renc.ENCODERS]
                 + [f"cv_m3_{e}" for e in renc.ENCODERS] + ["cv_m2", "selection", "diagnostics", "final_model",
                                                            "scoring_run", "scoring_finalize", "scoring",
                                                            "scoring_gap"]):
        sm = s.get(name)
        if sm is None:
            rows.append([f"`{name}.json`", "missing", "", ""])
            continue
        ident = sm.get("run_identity")
        if ident is None:
            rows.append([f"`{name}.json`", "no run_identity (written before it existed)", "", ""])
        else:
            rows.append([f"`{name}.json`", f"`{ident['git_commit'][:7]}`", "yes" if ident["git_dirty"] else "no",
                         "yes" if ident["code_clean"] else "**no**"])
    return _table(["summary", "commit", "tracked files dirty", "code clean"], rows)


def c2_keyword_evidence(s: Summaries) -> str:
    src = next((sm for _, sm in s.cv_files() if "keyword_evidence" in sm), None)
    if src is None:
        return _pending("cv_m1")
    ke = src["keyword_evidence"]
    rows = [[k, v["docs"], v["self_only"], v["parent_only"], v["both"], v["neither"]] for k, v in ke["by_source"].items()]
    gold_none = ", ".join(f"`{d['doc_id']}`" + (" (on)" if d["on_topic"] else " (off)")
                          for d in ke["gold_without_keyword_evidence"])
    return (_table(["source", "documents", "n_keywords_self > 0 only", "parent pass only", "both", "neither"], rows)
            + f"\n\nGold documents with neither: {gold_none or 'none'}.")


def c2_encoders(s: Summaries) -> str:
    rows, mem = [], []
    for name in renc.ENCODERS:
        e = s.get(f"encode_{name}")
        if e is None:
            continue
        san, m = e["sanity"], e["memory"]
        rows.append([name, e["max_input_tokens"], e["model_config"]["max_position_embeddings"],
                     e["st_default_max_seq_length"], f"{san['units_over_256']} ({san['long_on_topic']} on)",
                     san["units_over_512"], f"{e['self_check_max_abs_diff']:.1e}",
                     " / ".join(f"{e['v5_estimate']['hours'][v]}" for v in e["variants"]), e["load_s"]])
        mem.append([name, m["system_before"]["free_mb"],
                    f"{m['before_load']['working_set_mb']:,.0f} / {m['before_load']['private_mb']:,.0f}",
                    f"{m['load_window']['peak_working_set_mb']:,.0f} / {m['load_window']['peak_private_mb']:,.0f}"]
                   + [f"{e['variants'][v]['steady_memory_window']['peak_working_set_mb']:,.0f} / "
                      f"{e['variants'][v]['steady_memory_window']['peak_private_mb']:,.0f}"
                      if v in e["variants"] else "—" for v in renc.VARIANTS] + [e["batch_size"]])
    if not rows:
        return _pending("encode_<encoder>")
    return (_table(["encoder", "max input (tokens)", "max_position_embeddings", "ST default max_seq_length",
                    "labelled units > max tokens", "> long tokens", "self-check max |diff|",
                    "v5 hours a / b / c", "load s"], rows)
            + "\n\nMemory, MB (working set / private):\n\n"
            + _table(["encoder", "free RAM at start", "before load", "load peak", "steady peak (a)",
                      "steady peak (b)", "steady peak (c)", "batch"], mem))


def c2_long_texts(s: Summaries) -> str:
    rows = []
    for name in renc.ENCODERS:
        cv = s.get(f"cv_m3_{name}")
        if cv is None:
            continue
        lt = cv["long_texts"]
        block = lt[lt["rule_config"]]
        rule = lt.get("rule", {})
        for v, b in block.items():
            d = b.get("paired_ap_diff_long_vs_a")
            rows.append([name, v, _f(b["all_units"]["ap"]), _f(b["long_units"]["ap"]), _f(b["long_units"]["macro_f1"]),
                         _f(b["long_units"]["recall_on"]), _range(b["long_units"]["unit_threshold_by_fold"].values()),
                         "—" if d is None else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]",
                         "**selected**" if rule.get("choice") == v else ""])
    if not rows:
        return _pending("cv_m3_<encoder>")
    return _table(["encoder", "variant", "AP all units", "AP long units", "macro-F1 long @thr", "on-recall long @thr",
                   "unit threshold (folds)", "ΔAP long vs (a) [95 % CI]", "rule"], rows)


def _result_rows(s: Summaries, fn) -> list[list]:
    rows = []
    for _, cv in s.cv_files():
        for label, cfg in cv["configs"].items():
            for v, e in cfg["variants"].items():
                rows.append(fn(label, v, e, cfg))
    return rows


def c2_results_accuracy(s: Summaries) -> str:
    def row(label, v, e, cfg):
        u = e["unweighted"]
        final = (cfg.get("final_threshold_all_620") or {}).get(v)
        return [_short(label, v), _range(e["thresholds_by_fold"].values()), _f(final, 2),
                f"{_f(u['precision_on'])} {_ci(u['precision_on_ci'])}",
                _range(e["precision_on_by_fold"].values(), 3), _f(u["recall_on"]), _f(u["macro_f1"]),
                _f(e["macro_f1_at_0.5"]), _f(u["ap"]),
                f"{_f(e['frame_G']['precision_on'])} {_ci(e['frame_G']['precision_on_ci'])}"]
    rows = _result_rows(s, row)
    if not rows:
        return _pending("cv_m*")
    return _table(["configuration", "threshold (folds)", "threshold (all 620)", "precision on [95 % CI]",
                   "precision by fold", "recall on", "macro-F1 @thr", "macro-F1 @0.5", "AP",
                   "Frame G precision [95 % CI]"], rows)


def c2_results_guards(s: Summaries) -> str:
    def row(label, v, e, cfg):
        rec, fr, vs = e["recall_sample_offtopic_flagged"], e["frame_R"], e.get("v5_sample") or {}
        return [_short(label, v), _range(e["thresholds_by_fold"].values()),
                _f(e["unweighted"]["precision_on"]), _f(e["unweighted"]["recall_on"]),
                f"{e['k_of_K'][0]}/{e['k_of_K'][1]}", f"{e['k_of_K_conf3'][0]}/{e['k_of_K_conf3'][1]}",
                f"{rec[0]}/{rec[1]}", f"{_f(fr['flagged_share'])} {_ci(fr['flagged_share_ci'])}",
                f"{_f(fr['fp_share'])} {_ci(fr['fp_share_ci'])}",
                f"{_f(vs.get('share_mean'))} ({_range([vs.get('share_min'), vs.get('share_max')], 3)})",
                _f(cfg.get("v5_hours_estimate"), 2)]
    rows = _result_rows(s, row)
    if not rows:
        return _pending("cv_m*")
    return _table(["configuration", "threshold (folds)", "precision @thr", "recall @thr", "k/K", "k/K conf 3",
                   "recall sample: off-topic flagged",
                   "Frame R: pool share flagged [95 % CI]", "Frame R: false-positive share [95 % CI]",
                   "v5 sample above threshold, mean (fold range)", "v5 scoring hours"], rows)


def c2_v5_cells(s: Summaries) -> str:
    def row(label, v, e, cfg):
        cells = (e.get("v5_sample") or {}).get("share_by_cell", {})
        return [_short(label, v), _range(e["thresholds_by_fold"].values())] + [
            _f(cells.get(c)) for c in ("government|kw", "government|nokw", "blogger|kw", "blogger|nokw",
                                       "mass|kw", "mass|nokw")]
    rows = _result_rows(s, row)
    if not rows:
        return _pending("cv_m*")
    return _table(["configuration", "threshold (folds)", "gov kw", "gov no kw", "blog kw", "blog no kw",
                   "mass kw", "mass no kw"], rows)


def c2_sample(s: Summaries) -> str:
    src = next((sm for _, sm in s.cv_files() if "v5_sample" in sm), None)
    if src is None:
        return _pending("cv_m1")
    v = src["v5_sample"]
    rows = [[c, v["docs_by_cell"].get(c, 0), f"{v['v5_docs_by_cell'][c]:,}"] for c in sorted(v["v5_docs_by_cell"])]
    return (_table(["cell (layer | keyword gate)", "sample documents", "v5 documents (labelled excluded)"], rows)
            + f"\n\nSeed {v['seed']}; {v['docs']:,} documents, {v['units']:,} units; v5 build "
              f"`{', '.join(v['build_run_id'])}`.")


def _selection(s: Summaries) -> dict | None:
    return s.get("selection")


def c2_selection(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    rows = [[f"**{c['label']}**" if c["label"] == sel["selected"] else c["label"], _f(c["precision_on"]),
             _f(c["recall_on"]), _f(c["macro_f1"]), f"{c['k_of_K'][0]}/{c['k_of_K'][1]}", _f(c["frame_R_fp_share"]),
             _f(c["cost_hours"], 2), c["n_keyword_features"],
             "winner" if c["label"] == sel["winner_by_precision"] else
             (f"indistinguishable {_ci(sel['indistinguishable_ci'][c['label']])}"
              if c["label"] in sel["indistinguishable"] else "")] for c in sel["candidates"]]
    flags = "; ".join(f"{g['metric']}: {g['runner_up']}" for g in sel["guard_flags"]) or "none"
    return (_table(["candidate", "precision @thr", "recall @thr", "macro-F1 @thr", "k/K", "Frame R FP share",
                    "v5 hours", "keyword features", "precision vs winner (95 % CI of difference)"], rows)
            + f"\n\nWinner by precision: `{sel['winner_by_precision']}`. **Selected: `{sel['selected']}`.** "
              f"Guard flags: {flags}. Candidates: {sel['candidates_n']}; bootstrap B = {sel['B']:,}.")


def c2_lists(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    L = sel["lists"]
    off = [[f"`{r['doc_id']}`", r["layer"], r["source"], r["lang_v5"], _f(r["score"]), _f(r["fold_threshold"]),
            r["text_150"].replace("|", "/").replace("\n", " ")] for r in L["offtopic_flagged"]]
    v5 = [[f"`{r['doc_id']}`", r["layer"], r["doc_type"], r["lang_v5"], r["share_of_folds_flagging"],
           r["text_150"].replace("|", "/").replace("\n", " ")] for r in L["v5_nokw_flagged"]]
    return (f"Off-topic labelled documents flagged: {L['offtopic_flagged_total']}; random {len(off)}:\n\n"
            + _table(["doc", "layer", "source", "language", "score", "fold threshold", "first characters"], off)
            + f"\n\nv5 sample documents outside the keyword gate flagged by the majority of fold models: "
              f"{L['v5_nokw_flagged_total']} of {L['v5_nokw_sample_docs']}; random {len(v5)}:\n\n"
            + _table(["doc", "layer", "doc type", "language", "share of folds flagging", "first characters"], v5))


def c2_low_scores(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    rows = []
    for label, a in sel["low_score_analysis"].items():
        rows.append([label, a["cutoff"], f"{a['n_below']} of {a['n_on']}",
                     ", ".join(f"{k}: {v}" for k, v in a["quantiles"].items()),
                     ", ".join(f"{k} {v}" for k, v in a["below_by_layer"].items()),
                     ", ".join(f"{k} {v}" for k, v in a["below_by_source"].items()),
                     ", ".join(f"{k} {v}" for k, v in (a.get("below_by_lang_v5") or {}).items())])
    if not rows:
        return "_no e5-small candidates in the selection._"
    first = next(iter(sel["low_score_analysis"].values()))
    hist = first["histogram"]
    bins = [f"{a:g}–{b:g}" for a, b in zip(hist["edges"][:-1], hist["edges"][1:])]
    folds = [[f, d["threshold"], d["on_topic"], d["on_below_cutoff"], d["on_below_own_threshold"]]
             for f, d in first["by_fold"].items()]
    below = [[f"`{r['doc_id']}`", r["layer"], r["source"], r["lang_v5"], r["word_count"], r["fold"], _f(r["score"]),
              _f(r["score_platt"]), _f(r["fold_threshold"])] for r in first["below"]]
    first_label = next(iter(sel["low_score_analysis"]))
    return (_table(["configuration", "cutoff = max fold threshold", "on-topic below cutoff",
                    "on-topic score quantiles", "below: by layer", "below: by source", "below: by language"], rows)
            + f"\n\nDetail for `{first_label}`. Score histogram (on / off):\n\n"
            + _table(["bin"] + bins, [["on-topic"] + hist["on_topic"], ["off-topic"] + hist["off_topic"]])
            + "\n\n" + _table(["fold", "threshold", "on-topic", "below cutoff", "below own threshold"], folds)
            + "\n\n" + _table(["doc", "layer", "source", "language", "words", "fold", "score", "score after Platt",
                               "fold threshold"], below))


def c2_calibration(s: Summaries) -> str:
    sel = _selection(s)
    targets = []
    if sel is not None:
        targets.append(sel["selected"])
        targets += [lab for lab in sel["low_score_analysis"] if lab not in targets][:1]
    out = []
    for target in targets:
        base, _, variant = target.rpartition("|par=")
        cfg = next((cv["configs"][base] for _, cv in s.cv_files() if base in cv["configs"]), None)
        if cfg is None:
            continue
        cal = cfg["variants"][variant]["calibration"]
        rows = []
        for kind in ("raw", "platt"):
            for b in cal[f"reliability_{kind}"]:
                rows.append([kind, b["bin"], b["n"], _f(b["mean_pred"]), _f(b["observed"])])
        out.append(f"`{target}`: Brier {_f(cal['brier_raw'])} → {_f(cal['brier_platt'])} after Platt; "
                   f"ECE {_f(cal['ece_raw'])} → {_f(cal['ece_platt'])}.\n\n"
                   + _table(["scores", "bin", "documents", "mean predicted", "observed on-topic"], rows))
    return "\n\n".join(out) if out else _pending("selection")


def c2_breakdowns(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    base, _, variant = sel["selected"].rpartition("|par=")
    cfg = next((cv["configs"][base] for _, cv in s.cv_files() if base in cv["configs"]), None)
    if cfg is None:
        return _pending("cv_m*")
    e = cfg["variants"][variant]
    rows = [[kind, k, r["n"], r["n_on"], _f(r["precision_on"]), _f(r["recall_on"]), _f(r["macro_f1"]), _f(r["ap"])]
            for kind, key in (("layer", "by_layer"), ("v5 language", "by_lang_v5"), ("source", "by_source"))
            for k, r in e[key].items()]
    return (f"`{sel['selected']}`, threshold (folds) {_range(e['thresholds_by_fold'].values())}:\n\n"
            + _table(["by", "value", "documents", "on-topic", "precision @thr", "recall @thr", "macro-F1 @thr", "AP"],
                     rows))


# Checkpoint 2 целиком: кандидаты, рамки, семьи, стоимость, предложение
def _candidate_labels(s: Summaries) -> set[str] | None:
    """Метки кандидатов отбора (M3 - вариант длинных текстов по правилу); нет selection - None."""
    sel = _selection(s)
    return None if sel is None else {c["label"] for c in sel["candidates"]}


def _candidate_rows(s: Summaries, fn) -> list[list]:
    """Как _result_rows, но только кандидаты отбора; нет selection - все конфигурации."""
    keep = _candidate_labels(s)
    rows = []
    for _, cv in s.cv_files():
        for label, cfg in cv["configs"].items():
            for v, e in cfg["variants"].items():
                if keep is None or f"{label}|par={v}" in keep:
                    rows.append(fn(label, v, e, cfg))
    return rows


def _config_eval(s: Summaries, label: str) -> tuple[dict, dict] | None:
    """(конфигурация, запись варианта) для метки «...|par=<вариант>»; нет - None."""
    base, _, variant = label.rpartition("|par=")
    cfg = next((cv["configs"][base] for _, cv in s.cv_files() if base in cv["configs"]), None)
    return None if cfg is None or variant not in cfg["variants"] else (cfg, cfg["variants"][variant])


def _family(label: str) -> str:
    """m3|e5-small|... -> «M3 e5-small»; m1|... -> «M1». / Модель тобы."""
    parts = label.split("|")
    return f"M3 {parts[1]}" if parts[0] == "m3" else parts[0].upper()


def _family_best(sel: dict) -> dict[str, dict]:
    """
    Лучший кандидат каждой семьи по out-of-fold precision (главный критерий отбора),
    ничья - порядок «дешевле и проще» правила. Порядок кандидатов в файле не важен.
    """
    best: dict[str, tuple[tuple, dict]] = {}
    for c in sel["candidates"]:
        key = (-c["precision_on"], c["cost_hours"], c["n_keyword_features"], rs.PARALLEL_RANK[c["variant"]])
        fam = _family(c["label"])
        if fam not in best or key < best[fam][0]:
            best[fam] = (key, c)
    return {fam: c for fam, (_, c) in best.items()}


def _ordered_families(best: dict[str, dict]) -> list[tuple[str, dict]]:
    return [(f, best[f]) for f in FAMILY_ORDER if f in best] + [(f, c) for f, c in best.items() if f not in FAMILY_ORDER]


def c2_results_frames(s: Summaries) -> str:
    def row(label, v, e, cfg):
        u, g, r = e["unweighted"], e["frame_G"], e["frame_R"]
        return [_short(label, v), _range(e["thresholds_by_fold"].values()), _vci(u, "precision_on"),
                _vci(u, "recall_on"), _vci(u, "macro_f1"), _vci(g, "precision_on"), _vci(g, "recall_on"),
                _vci(r, "precision_on"), _vci(r, "recall_on")]
    rows = _candidate_rows(s, row)
    if not rows:
        return _pending("cv_m*")
    return _table(["configuration", "threshold (folds)", "precision [95 % CI]", "recall [95 % CI]",
                   "macro-F1 @thr [95 % CI]", "Frame G precision", "Frame G recall", "Frame R precision",
                   "Frame R recall"], rows)


def c2_confusion_calibration(s: Summaries) -> str:
    def row(label, v, e, cfg):
        c, cal = e["unweighted"].get("confusion") or {}, e.get("calibration") or {}
        return [_short(label, v), _range(e["thresholds_by_fold"].values())] + [c.get(k, "—") for k in ("tp", "fp", "fn", "tn")] + [
            f"{_f(cal.get('brier_raw'))} → {_f(cal.get('brier_platt'))}",
            f"{_f(cal.get('ece_raw'))} → {_f(cal.get('ece_platt'))}"]
    rows = _candidate_rows(s, row)
    if not rows:
        return _pending("cv_m*")
    return _table(["configuration", "threshold (folds)", "TP", "FP", "FN", "TN", "Brier raw → Platt",
                   "ECE raw → Platt"], rows)


def c2_reliability(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    found = [(fam, c, _config_eval(s, c["label"])) for fam, c in _ordered_families(_family_best(sel))]
    found = [(fam, c, ev) for fam, c, ev in found if ev is not None]
    if not found:
        return _pending("cv_m*")
    bins: list[str] = []
    for _, _, (_, e) in found:
        for kind in ("raw", "platt"):
            bins += [b["bin"] for b in e["calibration"][f"reliability_{kind}"] if b["bin"] not in bins]
    bins.sort()
    rows = []
    for fam, c, (_, e) in found:
        for kind in ("raw", "platt"):
            by_bin = {b["bin"]: b for b in e["calibration"][f"reliability_{kind}"]}
            rows.append([fam, f"`{c['label']}`", kind]
                        + [f"{_f(by_bin[b]['observed'])} ({by_bin[b]['n']})" if b in by_bin else "—" for b in bins])
    return ("Observed on-topic share (documents) per bin of predicted score; best candidate of each model family "
            "by out-of-fold precision.\n\n" + _table(["family", "configuration", "scores"] + bins, rows))


def c2_breakdowns_families(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    found = [(fam, c, _config_eval(s, c["label"])) for fam, c in _ordered_families(_family_best(sel))]
    found = [(fam, c, ev) for fam, c, ev in found if ev is not None]
    if not found:
        return _pending("cv_m*")
    first = found[0][2][1]
    rows = []
    for kind, key in (("layer", "by_layer"), ("v5 language", "by_lang_v5"), ("source", "by_source")):
        for val, r in first[key].items():
            rows.append([kind, val, r["n"], r["n_on"]]
                        + [f"{_f((e[key].get(val) or {}).get('precision_on'))} / {_f((e[key].get(val) or {}).get('recall_on'))}"
                           for _, _, (_, e) in found])
    legend = "; ".join(f"{fam}: `{c['label']}`, threshold (folds) {_range(e['thresholds_by_fold'].values())}"
                       for fam, c, (_, e) in found)
    return (f"Best candidate of each family by out-of-fold precision — {legend}.\n\n"
            + _table(["by", "value", "documents", "on-topic"] + [f"{fam}: precision / recall" for fam, _, _ in found],
                     rows))


def c2_parallel_halves(s: Summaries) -> str:
    keep = _candidate_labels(s)
    rows = []
    for _, cv in s.cv_files():
        for label, cfg in cv["configs"].items():
            if keep is not None and not any(f"{label}|par={v}" in keep for v in cfg["variants"]):
                continue
            ph = cfg.get("parallel_halves")
            if not ph:
                continue
            rows.append([_short(label), ph["docs"], _f(ph["mean_kz"]), _f(ph["mean_ru"]),
                         _sf(ph["mean_diff_kz_minus_ru"]), ph["kz_gt_ru"], _f(ph["max_abs_diff"]),
                         _sf(ph["mean_diff_on"]), _sf(ph["mean_diff_off"])])
    if not rows:
        return _pending("cv_m*")
    return _table(["configuration", "parallel documents", "mean p kz half", "mean p ru half", "mean kz − ru",
                   "documents kz > ru", "max |kz − ru|", "mean kz − ru, on-topic", "mean kz − ru, off-topic"], rows)


def c2_ablation(s: Summaries) -> str:
    keep = _candidate_labels(s)
    v = ABLATION_VARIANT
    rows = []
    for _, cv in s.cv_files():
        stems: dict[str, dict[str, dict]] = {}
        for label, cfg in cv["configs"].items():
            if v not in cfg["variants"] or (keep is not None and f"{label}|par={v}" not in keep):
                continue
            stem, _, kw = label.rpartition("|kw=")
            stems.setdefault(stem, {})[kw] = cfg["variants"][v]
        for stem, by_kw in stems.items():
            ref = by_kw.get("self+parent")
            for kw, e in by_kw.items():
                u, fr = e["unweighted"], e["frame_R"]
                if kw == "self+parent":
                    d_p = d_fp = "ref"
                else:
                    d_p = _sf(None if ref is None else u["precision_on"] - ref["unweighted"]["precision_on"])
                    d_fp = _sf(None if ref is None else fr["fp_share"] - ref["frame_R"]["fp_share"])
                off = e["recall_sample_offtopic_flagged"]
                rows.append([_short(f"{stem}|kw={kw}", v), _range(e["thresholds_by_fold"].values()),
                             _f(u["precision_on"]), _f(u["recall_on"]), f"{e['k_of_K'][0]}/{e['k_of_K'][1]}",
                             f"{off[0]}/{off[1]}", _vci(fr, "fp_share"), d_p, d_fp])
    if not rows:
        return _pending("cv_m*")
    return (f"Parallel variant `{v}`; the other variant is in the tables above.\n\n"
            + _table(["configuration", "threshold (folds)", "precision @thr", "recall @thr", "k/K",
                      "recall sample: off-topic flagged", "Frame R false-positive share [95 % CI]",
                      "Δ precision vs self+parent", "Δ Frame R FP share vs self+parent"], rows))


def steady_throughput(enc: dict) -> dict[str, float | None]:
    """
    Токенов в секунду по варианту: медиана блоков выборки v5 с >= COST_MIN_BLOCK
    единиц (нет таких - всех блоков); нет блоков - None.
    """
    out: dict[str, float | None] = {}
    for v, rec in enc["variants"].items():
        blocks = [b for b in rec["timing"]["v5sample"].values() if b["seconds"] > 0]
        big = [b for b in blocks if b["units"] >= COST_MIN_BLOCK] or blocks
        out[v] = statistics.median(b["tokens"] / b["seconds"] for b in big) if big else None
    return out


def steady_v5_hours(enc: dict) -> dict[str, float | None]:
    tps = steady_throughput(enc)
    timing = {v: rec["timing"]["v5sample"] for v, rec in enc["variants"].items()}
    su, vu = enc["v5_sample"]["units_by_cell"], enc["v5_sample"]["v5_units_by_cell"]
    out: dict[str, float | None] = {}
    for v in timing:
        if tps.get("a") is None or tps[v] is None:
            out[v] = None
            continue
        total = 0.0
        for cell, n_v5 in vu.items():
            short = timing["a"].get(f"{cell}|short", {}).get("tokens", 0) / tps["a"]
            long = timing[v].get(f"{cell}|long", {}).get("tokens", 0) / tps[v]
            total += n_v5 / su[cell] * (short + long)
        out[v] = total / 3600
    return out


def c2_cost(s: Summaries) -> str:
    rows, lines, steady_all, changed = [], [], {}, False
    for name in renc.ENCODERS:
        e = s.get(f"encode_{name}")
        if e is None:
            continue
        tps, steady = steady_throughput(e), steady_v5_hours(e)
        steady_all[name] = steady
        for v, rec in e["variants"].items():
            t = rec["timing"]["v5sample"].values()
            units, tokens, secs = sum(b["units"] for b in t), sum(b["tokens"] for b in t), sum(b["seconds"] for b in t)
            first = next((b for blocks in rec["timing"].values() for b in blocks.values()), None)
            rows.append([name, v, _int(units), _int(tokens), _f(secs, 1), f"{tokens / secs:,.0f}" if secs else "—",
                         f"{first['tokens'] / first['seconds']:,.0f}" if first and first["seconds"] else "—",
                         f"{tps[v]:,.0f}" if tps[v] is not None else "—",
                         _f(e["v5_estimate"]["hours"].get(v), 2), _f(steady[v], 2)])
        rule = ((s.get(f"cv_m3_{name}") or {}).get("long_texts") or {}).get("rule")
        if rule:
            cost = {v: steady.get(v) for v in ("b", "c")}
            if any(c is None for c in cost.values()):
                lines.append(f"{name}: ({rule['choice']}) recorded, steady cost unavailable")
                continue
            alt = rcv.choose_long_variant(rule["lower_bounds"], cost, rule["fits_memory"])
            changed |= alt != rule["choice"]
            lines.append(f"{name}: ({rule['choice']}) recorded, ({alt}) steady — "
                         + ("unchanged" if alt == rule["choice"] else "**changes**"))
    if not rows:
        return _pending("encode_<encoder>")
    text = (_table(["encoder", "variant", "v5-sample units encoded", "tokens", "seconds", "tokens/s overall",
                    "tokens/s first timed block (labelled set)", "tokens/s median v5-sample block",
                    "v5 hours recorded (selection input)", "v5 hours at median throughput"], rows)
            + "\n\nLong-text choice with recorded vs steady costs: " + ("; ".join(lines) or "no rule") + ".")
    sel = _selection(s)
    if sel is None:
        return text
    if changed:
        return text + " A long-text choice changes, so the selection must be re-run (`relevance_select.py`); it is not recomputed here."
    cand = {c["label"]: c for c in sel["candidates"]}

    def cost_of(label: str) -> float:
        parts = label.split("|")
        if parts[0] != "m3" or parts[1] not in steady_all:
            return cand[label]["cost_hours"]
        long = dict(p.split("=", 1) for p in parts if "=" in p)["long"]
        hours = steady_all[parts[1]].get(long)
        return cand[label]["cost_hours"] if hours is None else hours

    pool = [sel["winner_by_precision"]] + sel["indistinguishable"]
    alt_sel = min(pool, key=lambda lab: (cost_of(lab), cand[lab]["n_keyword_features"],
                                         rs.PARALLEL_RANK[cand[lab]["variant"]]))
    return (text + f" Selection with steady costs: `{alt_sel}` — "
            + ("unchanged" if alt_sel == sel["selected"] else "**changes**") + ".")


def c2_proposal(s: Summaries) -> str:
    sel = _selection(s)
    if sel is None:
        return _pending("selection")
    cols = [("selected", sel["selected"])]
    if sel["winner_by_precision"] != sel["selected"]:
        cols.append(("winner by precision", sel["winner_by_precision"]))
    base, _, variant = sel["selected"].rpartition("|par=")
    stem, _, kw = base.rpartition("|kw=")
    if kw != "none":
        cols.append(("selected, no keyword evidence", f"{stem}|kw=none|par={variant}"))
    found = [(title, lab, _config_eval(s, lab)) for title, lab in cols]
    found = [(t, lab, ev) for t, lab, ev in found if ev is not None]
    if not found:
        return _pending("cv_m*")

    def vs_winner(lab: str) -> str:
        if lab == sel["winner_by_precision"]:
            return "winner"
        ci = sel["indistinguishable_ci"].get(lab)
        return f"indistinguishable {_ci(ci)}" if ci else "outside the pool"

    metrics = [
        ("configuration", lambda lab, cfg, e: f"`{lab}`"),
        ("threshold (folds)", lambda lab, cfg, e: _range(e["thresholds_by_fold"].values(), 4)),
        ("threshold (all 620, inner CV)",
         lambda lab, cfg, e: _f((cfg.get("final_threshold_all_620") or {}).get(lab.rpartition("|par=")[2]), 4)),
        ("precision @thr [95 % CI]", lambda lab, cfg, e: _vci(e["unweighted"], "precision_on")),
        ("recall @thr [95 % CI]", lambda lab, cfg, e: _vci(e["unweighted"], "recall_on")),
        ("macro-F1 @thr [95 % CI]", lambda lab, cfg, e: _vci(e["unweighted"], "macro_f1")),
        ("Frame G precision [95 % CI]", lambda lab, cfg, e: _vci(e["frame_G"], "precision_on")),
        ("Frame G recall [95 % CI]", lambda lab, cfg, e: _vci(e["frame_G"], "recall_on")),
        ("Frame R precision [95 % CI]", lambda lab, cfg, e: _vci(e["frame_R"], "precision_on")),
        ("k/K; conf 3", lambda lab, cfg, e: f"{e['k_of_K'][0]}/{e['k_of_K'][1]}; "
                                          f"{e['k_of_K_conf3'][0]}/{e['k_of_K_conf3'][1]}"),
        ("recall sample: off-topic flagged",
         lambda lab, cfg, e: f"{e['recall_sample_offtopic_flagged'][0]}/{e['recall_sample_offtopic_flagged'][1]}"),
        ("Frame R recall [95 % CI]", lambda lab, cfg, e: _vci(e["frame_R"], "recall_on")),
        ("Frame R false-positive share [95 % CI]", lambda lab, cfg, e: _vci(e["frame_R"], "fp_share")),
        ("v5 sample above threshold", lambda lab, cfg, e: _f((e.get("v5_sample") or {}).get("share_mean"))),
        ("Brier raw → Platt", lambda lab, cfg, e: f"{_f(e['calibration'].get('brier_raw'))} → "
                                                f"{_f(e['calibration'].get('brier_platt'))}"),
        ("v5 scoring hours", lambda lab, cfg, e: _f(cfg.get("v5_hours_estimate"), 2)),
        ("keyword features", lambda lab, cfg, e: rcv.n_keyword_features(lab.rpartition("|par=")[0].rpartition("|kw=")[2])),
        ("precision vs winner (95 % CI of difference)", lambda lab, cfg, e: vs_winner(lab)),
    ]
    rows = [[name] + [fn(lab, cfg, e) for _, lab, (cfg, e) in found] for name, fn in metrics]
    return _table(["metric"] + [t for t, _, _ in found], rows)


# Диагностика перед скорингом v5 (relevance_diagnostics)
ROLE: dict[str, str] = {"region": "region", "layer_judged": "layer (judged)",
                        "layer_descriptive": "layer (descriptive)"}


def _sci(pair, nd: int = 3) -> str:
    """CI со знаком: «[-0.049, +0.014]». / Таңбалы CI."""
    return "—" if not pair or pair[0] is None else f"[{pair[0]:+.{nd}f}, {pair[1]:+.{nd}f}]"


def c2_calibration_regions(s: Summaries) -> str:
    d = s.get("diagnostics")
    if d is None:
        return _pending("diagnostics")
    ri, cc, groups, v = d["run_identity"], d["cross_checks"], d["calibration_groups"], d["verdicts"]
    head = (f"Inputs: selection, cv summary and OOF of run `{d['input_commit'][:7]}`; diagnostics written by "
            f"`{ri['git_commit'][:7]}`, code clean: {'yes' if ri['code_clean'] else '**no**'}. Cross-check with the cv "
            f"summary: Brier after Platt {cc['brier_platt'][0]} vs {cc['brier_platt'][1]}, ECE {cc['ece_platt'][0]} vs "
            f"{cc['ece_platt'][1]}, share above threshold by cell max |diff| {cc['share_by_cell_max_abs_diff']}.")
    rows = []
    for g in groups:
        c = g["selected"]
        rows.append([g["name"], ROLE.get(g["scope"], g["scope"]), "yes" if g["weighted"] else "no", c["n"], c["n_on"],
                     _f(c["mean_p"]), _f(c["observed"]), f"{_sf(c['citl'])} {_sci(c.get('citl_ci'))}",
                     "**yes**" if rdg.material(c.get("citl_ci")) else "no", _f(c["brier"]), _f(c["ece"])])
    status = {r["group"]: r["status"] for r in v["keyword_regions"]}
    rows2 = [[g["name"], f"{_sf(g['selected']['citl'])} {_sci(g['selected'].get('citl_ci'))}",
              f"{_sf(g['no_keywords']['citl'])} {_sci(g['no_keywords'].get('citl_ci'))}",
              f"{_sf(g['abs_citl_diff'])} {_sci(g['abs_citl_diff_ci'])}",
              f"{_f(g['selected']['brier'])} / {_f(g['no_keywords']['brier'])}",
              f"{_f(g['selected']['ece'])} / {_f(g['no_keywords']['ece'])}", status.get(g["name"], "—")]
             for g in groups if g["scope"] == "region"]
    not_better = [r["group"] for r in v["keyword_regions"] if r["status"] != "better"]
    kw = (f"**raised** — self+parent not shown better calibrated than no keyword features in {', '.join(not_better)}"
          if v["keyword_flag"] else "not raised — self+parent better calibrated in every region")
    layer = (f"**raised** — Frame G layers with CITL ≠ 0: {', '.join(v['layer_material'])}"
             if v["layer_flag"] else "not raised — no Frame G layer with CITL ≠ 0")
    flags = (f"Keyword flag: {kw}. Regions where the selected configuration's CITL ≠ 0: "
             f"{', '.join(v['selected_material_regions']) or 'none'}. Layer flag: {layer}. "
             f"Frame R layers with CITL ≠ 0 (descriptive): {', '.join(v['descriptive_material']) or 'none'}.")
    return (head + f"\n\nSelected `{d.get('selected', '?')}`, Platt-calibrated out-of-fold p:\n\n"
            + _table(["group", "role", "design-weighted", "documents", "on-topic", "mean p", "observed on-topic",
                      "CITL [95 % CI]", "CITL ≠ 0", "Brier", "ECE"], rows)
            + f"\n\nWith and without keyword features (`{d.get('no_keywords', '?')}`), per region:\n\n"
            + _table(["region", "CITL self+parent [95 % CI]", "CITL no keywords [95 % CI]",
                      "|CITL no keywords| − |CITL self+parent| [95 % CI]", "Brier self+parent / none",
                      "ECE self+parent / none", "self+parent"], rows2)
            + "\n\n" + flags)


def c2_v5_gate(s: Summaries) -> str:
    d = s.get("diagnostics")
    if d is None:
        return _pending("diagnostics")
    g = d["v5_gate"]

    def row(name: str, gate: str, r: dict, fold_range: str) -> list:
        return [name, gate, _int(r["v5_docs"]), _f(r["gate_share"]), f"{_f(r['share_above'])} {_ci(r.get('share_above_ci'))}",
                fold_range, _int(round(r["v5_docs_above"]))]

    rows = []
    for lay, tot in g["layers"].items():
        for c, r in g["cells"].items():
            if c.split("|")[0] == lay:
                rows.append(row(lay, "passed" if c.endswith("|kw") else "rejected", r,
                                _range([r["share_min"], r["share_max"]], 3)))
        rows.append(row(f"**{lay}**", "all", tot, "—"))
    rows.append(row("**all**", "all", g["total"], "—"))
    return (f"Selected configuration, parallel variant `{g['variant']}`: each fold model at its own threshold, mean over "
            f"the fold models; v5 documents exclude the labelled ones. 95 % CI: documents of the sample resampled within "
            f"each cell and one fold model drawn per replicate (sampling and model spread).\n\n"
            + _table(["layer", "keyword gate", "v5 documents", "share kept by the keyword gate",
                      "share above threshold [95 % CI]", "fold range", "v5 documents above threshold"], rows))


def c2_v0_limits(s: Summaries) -> str:
    d = s.get("diagnostics")
    if d is None:
        return _pending("diagnostics")
    g = {x["name"]: x["selected"] for x in d["calibration_groups"]}
    fr, rec = g["Frame R"], g["source recall"]
    return (f"v0 `p_on_topic` over-estimates in the keyword-rejected region: Frame R CITL {_sf(fr['citl'])} "
            f"{_sci(fr.get('citl_ci'))}, mean p {_f(fr['mean_p'])} vs observed on-topic {_f(fr['observed'])}; recall "
            f"sample unweighted CITL {_sf(rec['citl'])} {_sci(rec.get('citl_ci'))}. v0 `p_on_topic` must not be used as "
            f"weights for any series, and sums of v0 `p_on_topic` must not be reported as counts of on-topic documents.")


SMOKE_DIR: str = "score_smoke"


def _scoring_head(fm: dict, run: dict) -> str:
    ri = fm["run_identity"]
    ch = fm["checks"]
    return (f"Model: `{fm['encoder']}` @ `{fm['revision'][:8]}`, long-text ({fm['long_variant']}), parallel "
            f"`{fm['parallel_variant']}`, keyword set {fm['keyword_set']}; trained by `{ri['git_commit'][:7]}`, code clean: "
            f"{'yes' if ri['code_clean'] else '**no**'}. Threshold {_f(fm['threshold_raw'], 4)} on the raw score = "
            f"{_f(fm['threshold_p_on_topic'], 4)} on `p_on_topic`. Checks at training: threshold vs the cv summary "
            f"{ch['threshold_vs_cv_summary'][0]} vs {ch['threshold_vs_cv_summary'][1]}; head vs sklearn max |diff| "
            f"{ch['head_vs_sklearn_max_abs_diff']:.1e}; embeddings vs the CV-run cache max |diff| "
            f"{'—' if ch['embeddings_vs_cv_cache_max_abs_diff'] is None else format(ch['embeddings_vs_cv_cache_max_abs_diff'], '.1e')}. "
            f"Scoring: {_int(run['stats']['docs'])} documents in {run['stats']['batches']} batches "
            f"({run['stats']['computed']} computed, {run['stats']['reused']} reused), {run['seconds']} s, peak working set "
            f"{run['memory']['run_window']['peak_working_set_mb']:,.0f} MB.")


def c3_smoke(s: Summaries) -> str:
    names = ("final_model", "scoring_run", "scoring_finalize", "scoring")
    got = {n: s.get(f"{SMOKE_DIR}/{n}") for n in names}
    if any(v is None for v in got.values()):
        return _pending(f"{SMOKE_DIR}/…")
    fm, run, fin, ver = (got[n] for n in names)
    failed = [c["name"] for c in ver["checks"] if not c["ok"]]
    return (_scoring_head(fm, run) + f" Encoding and model time per document {run['seconds_per_doc']:.3f} s; projected "
            f"for all {_int(run['full_v5_rows'])} v5 rows: {run['projected_hours_full_v5']} h. Finalize: {_int(fin['rows'])} rows. "
            f"Verify (structure only, no share check on a subset): "
            + ("all checks passed." if ver["all_ok"] and not failed else f"**failed: {', '.join(failed)}**."))


def c3_scoring(s: Summaries) -> str:
    names = ("final_model", "scoring_run", "scoring_finalize", "scoring")
    got = {n: s.get(n) for n in names}
    if any(v is None for v in got.values()):
        return _pending("final_model, scoring_run, scoring_finalize, scoring")
    fm, run, fin, ver = (got[n] for n in names)
    md = ver.get("scored_metadata") or {}
    checks = [[c["name"], "OK" if c["ok"] else "**FAIL**", json.dumps(c["detail"], ensure_ascii=False)]
              for c in ver["checks"]]
    shares = [[c["name"].split(":", 1)[1], _f(c["detail"]["share"]), _ci(c["detail"]["ci"]),
               "yes" if c["ok"] else "**no**"] for c in ver["checks"] if c["name"].startswith("share_above:")]
    rt = ver["retention"]

    def ret_rows(block: dict, total: dict) -> list[list]:
        def r(name, gate, docs, gate_share, above, entering="—", dropping="—"):
            return [name, gate, _int(docs), _f(gate_share), _f(above / docs if docs else None), _int(above),
                    entering, dropping]

        def ent(x):
            return f"{_int(x['rejected_entering'])} ({_f(x['rejected_entering_share'])})"

        def drop(x):
            return f"{_int(x['passed_dropping'])} ({_f(x['passed_dropping_share'])})"

        rows = []
        for lay, x in block.items():
            n_pass, n_rej = x["gate_kept"], x["docs"] - x["gate_kept"]
            rows += [r(lay, "passed", n_pass, 1.0 if n_pass else None, n_pass - x["passed_dropping"], dropping=drop(x)),
                     r(lay, "rejected", n_rej, 0.0 if n_rej else None, x["rejected_entering"], entering=ent(x)),
                     r(f"**{lay}**", "all", x["docs"], x["gate_share"], x["classifier_kept"], ent(x), drop(x))]
        return rows + [r("**all**", "all", total["docs"], total["gate_share"], total["classifier_kept"],
                         ent(total), drop(total))]

    header = ["layer", "keyword gate", "v5 documents (not in training)", "share kept by the keyword gate",
              "share above threshold", "documents above threshold", "keyword-rejected entering (share of rejected)",
              "keyword-passed dropping out (share of passed)"]
    lo, hi = rt["words_range"]
    return (_scoring_head(fm, run) + f" Scored file: {_int(fin['rows'])} rows, written by `{str(md.get('commit'))[:7]}`. "
            + ("**All checks passed.**" if ver["all_ok"] else "**Some checks failed.**") + "\n\n"
            + _table(["check", "result", "detail"], checks)
            + "\n\nShare above the threshold against the reference fixed before the run (§C2.13):\n\n"
            + _table(["layer", "share above threshold, v5", "reference 95 % CI", "within"], shares)
            + "\n\nRetention against the keyword gate, by layer × keyword_pass:\n\n"
            + _table(header, ret_rows(rt["layers"], rt["total"]))
            + f"\n\nDocuments outside {lo}–{hi} words, by layer × keyword_pass (no labelled examples of that length; "
              f"extrapolated):\n\n" + _table(header, ret_rows(rt["outside_words"], rt["outside_words_total"])))


def c3_gap(s: Summaries) -> str:
    g = s.get("scoring_gap")
    if g is None:
        return _pending("scoring_gap")
    thr = {int(f): t for f, t in g["fold_thresholds"].items()}
    final_thr = g["threshold_raw"]

    def row(name: str, gate: str, r: dict, fold_range: bool) -> list:
        common = _f(r["common"]) + (f" ({_range([r['common_min'], r['common_max']], 3)})" if fold_range else "")
        return [name, gate, _int(r["v5_docs"]), _f(r["own"]), common, f"{_f(r['final'])} {_ci(r['final_ci'])}",
                _f(r["v5"]), _sf(r["step_threshold"]), _sf(r["step_model"]), _sf(r["step_sample"]), _sf(r["step_total"])]

    rows = []
    for lay, tot in g["layers"].items():
        for c, r in g["cells"].items():
            if c.split("|")[0] == lay:
                rows.append(row(lay, "passed" if c.endswith("|kw") else "rejected", r, True))
        rows.append(row(f"**{lay}**", "all", tot, False))
    t = g["total"]
    rows.append(row("**all**", "all", t, False))

    def part(key: str, name: str) -> str:
        share = f"{t[key] / t['step_total'] * 100:.0f} % of the gap" if t["step_total"] else "—"
        return f"{name} {_sf(t[key])} ({share})"

    cells, layers = list(g["cells"].values()), list(g["layers"].values())
    ri, cc = g["run_identity"], g["cross_checks"]
    return (f"Inputs: OOF of run `{g['input_commit'][:7]}`, scored file of `{g['scoring_commit'][:7]}`; written by "
            f"`{ri['git_commit'][:7]}`, code clean: {'yes' if ri['code_clean'] else '**no**'}. Fold thresholds on the raw "
            f"score (folds {', '.join(str(f) for f in sorted(thr))}): {', '.join(_f(thr[f], 4) for f in sorted(thr))}; the "
            f"final model's threshold {_f(final_thr, 4)} is above {sum(v < final_thr for v in thr.values())} of {len(thr)}. "
            f"Cross-checks: (1) against the §C2.13 reference max |diff| {cc['own_vs_reference_max_abs_diff']:.1e}; (4) "
            f"against verify, layers and total, max |diff| {cc['v5_vs_verify_max_abs_diff']:.1e}.\n\n"
            + _table(["layer", "keyword gate", "v5 documents", "(1) fold models, own thresholds",
                      "(2) fold models, final threshold (fold range)", "(3) final model, sample [95 % CI]",
                      "(4) final model, v5", "threshold (2)−(1)", "model (3)−(2)", "sample (4)−(3)", "total (4)−(1)"], rows)
            + f"\n\nTotal gap {_sf(t['step_total'])}: {part('step_threshold', 'threshold')}, {part('step_model', 'model')}, "
              f"{part('step_sample', 'sample')}. (3) within the fold range at the final threshold: "
              f"{sum(r['final_in_fold_range'] for r in cells)} of {len(cells)} cells. (4) within the 95 % CI of (3): "
              f"{sum(r['v5_in_final_ci'] for r in cells)} of {len(cells)} cells, "
              f"{sum(r['v5_in_final_ci'] for r in layers)} of {len(layers)} layers, total: "
              f"{'yes' if t['v5_in_final_ci'] else '**no**'}.")


RENDERERS: dict[str, Callable[[Summaries], str]] = {
    "c1.labels": c1_labels, "c1.lang_layer_source": c1_lang_layer_source, "c1.frame_g": c1_frame_g,
    "c1.frame_r": c1_frame_r, "c1.fold_merge": c1_fold_merge, "c1.folds": c1_folds, "c1.model_config": c1_model_config, "c1.smoke": c1_smoke,
    "r.oov": r_oov, "c2.identity": c2_identity, "c2.run_times": c2_run_times, "c2.keyword_evidence": c2_keyword_evidence,
    "c2.encoders": c2_encoders, "c2.long_texts": c2_long_texts, "c2.sample": c2_sample,
    "c2.results_accuracy": c2_results_accuracy, "c2.results_guards": c2_results_guards,
    "c2.v5_cells": c2_v5_cells, "c2.selection": c2_selection, "c2.lists": c2_lists,
    "c2.low_scores": c2_low_scores, "c2.calibration": c2_calibration, "c2.breakdowns": c2_breakdowns,
    "c2.results_frames": c2_results_frames, "c2.confusion_calibration": c2_confusion_calibration,
    "c2.reliability": c2_reliability, "c2.breakdowns_families": c2_breakdowns_families,
    "c2.parallel_halves": c2_parallel_halves, "c2.ablation": c2_ablation, "c2.cost": c2_cost,
    "c2.proposal": c2_proposal, "c2.calibration_regions": c2_calibration_regions, "c2.v5_gate": c2_v5_gate,
    "c2.v0_limits": c2_v0_limits, "c3.smoke": c3_smoke, "c3.scoring": c3_scoring, "c3.gap": c3_gap,
}


# render / check
def _render_block(name: str, s: Summaries) -> str:
    if name.startswith("const."):
        key = name.split(".", 1)[1]
        if key not in CONSTS:
            raise KeyError(f"неизвестная константа: {key}")
        return CONSTS[key]()
    if name not in RENDERERS:
        raise KeyError(f"неизвестный блок: {name}")
    return "\n" + RENDERERS[name](s) + "\n"


def _check_closed(text: str) -> None:
    opened = len(OPEN_RE.findall(text))
    closed = len(GEN_RE.findall(text))
    if opened != closed:
        raise ValueError(f"блоков gen открыто {opened}, закрыто {closed}")
    marks = len(ERRATA_MARK_RE.findall(text))
    blocks = len(ERRATA_RE.findall(text))
    if marks != 2 * blocks:
        raise ValueError(f"меток errata {marks}, блоков errata под заголовком «## Errata (дата)» {blocks}")


def render(text: str, s: Summaries) -> str:
    """Текст с обновлёнными блоками. / Блоктары жаңартылған мәтін."""
    _check_closed(text)
    return GEN_RE.sub(lambda m: f"<!-- gen:{m['name']} -->{_render_block(m['name'], s)}<!-- /gen -->", text)


def _blank(s: str) -> str:
    return re.sub(r"[^\n]", " ", s)


def _mask_code_span(m: re.Match) -> str:
    """В `коде` скрываются только слова с буквой (doc_id, пути, хэши, имена конфигураций);"""
    return re.sub(r"\S+", lambda t: _blank(t.group(0)) if _LETTER_RE.search(t.group(0)) else t.group(0),
                  m.group(0)).replace("`", " ")


def _mask_fenced(m: re.Match) -> str:
    """Блок кода: с языком команд видны только комментарии после «#», остальное скрыто;"""
    if m["lang"].lower() not in CODE_LANGS:
        return _blank(m.group(0))
    out = []
    for i, line in enumerate(m.group(0).split("\n")):
        start = _COMMENT_START_RE.search(line) if 0 < i else None
        if start is None or line.lstrip().startswith("```"):
            out.append(_blank(line))
        else:
            out.append(_blank(line[:start.end()]) + line[start.end():])
    return "\n".join(out)


def typed_numbers(text: str) -> list[tuple[int, str, str]]:
    """Числа в прозе вне блоков (gen, errata), в комментариях блоков кода и вне масок."""
    _check_closed(text)
    masked = FENCE_RE.sub(lambda m: _mask_fenced(m), text)
    for pattern in BLOCK_MASKS:
        masked = pattern.sub(lambda m: _blank(m.group(0)), masked)
    masked = CODE_SPAN_RE.sub(_mask_code_span, masked)
    for pattern in MASKS:
        masked = pattern.sub(lambda m: _blank(m.group(0)), masked)
    lines = text.splitlines()
    out = []
    for i, line in enumerate(masked.splitlines(), 1):
        for m in NUMBER_RE.finditer(line):
            out.append((i, m.group(0), lines[i - 1].strip()[:120]))
    return out


def check(text: str, s: Summaries) -> list[str]:
    """Устаревшие блоки и числа в прозе. Пустой список - отчёт чист."""
    problems = []
    _check_closed(text)
    for m in GEN_RE.finditer(text):
        if m["body"] != _render_block(m["name"], s):
            problems.append(f"блок {m['name']} устарел (render его обновит)")
    problems += [f"строка {i}: число «{tok}» в прозе: {line}" for i, tok, line in typed_numbers(text)]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Отчёт классификатора v0 из сводок")
    parser.add_argument("cmd", choices=("render", "check"))
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)
    s = Summaries()
    text = args.report.read_text(encoding="utf-8")
    if args.cmd == "render":
        new = render(text, s)
        tmp = args.report.with_suffix(".tmp")
        tmp.write_text(new, encoding="utf-8")
        tmp.replace(args.report)
        text = new
    problems = check(text, s)
    for p in problems:
        print(p)
    print(f"{args.report.name}: проблем {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
