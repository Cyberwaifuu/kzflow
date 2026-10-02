"""
Диагностика перед скорингом v5 - решения по checkpoint 2 (2026-10-02).
Только из готовых out-of-fold выходов прогона, без обучения; модель не меняется.
v5 скорингі алдындағы диагностика (тек дайын OOF шығыстарынан).

  1. Калибровка после Platt выбранной конфигурации и её варианта без ключевых
     признаков (тот же энкодер, вариант длинных текстов и parallel): по источникам
     gold и recall без весов; по рамкам G и R с весами дизайна; по слоям внутри
     рамок (G - для решения, R - описательно: on-topic мало). Для каждой группы:
     средний p, наблюдаемая доля on-topic, calibration-in-the-large (CITL = средний
     p - доля) с бутстрэп-CI (группы внутри страт источника, как у метрик рамок),
     Brier, ECE. «Существенно» - CI CITL не содержит 0.
  2. Флаги для автора (правило зафиксировано здесь до расчёта):
     - ключевые признаки: в каждом регионе (gold, recall, Frame G, Frame R)
       self+parent «лучше откалибрована», если парный CI разности
       |CITL без ключей| - |CITL self+parent| целиком выше 0; «хуже» - целиком
       ниже 0; иначе «not shown better». Флаг - если хоть в одном регионе не «лучше»;
     - слой: CITL выбранной конфигурации существенно ≠ 0 хотя бы в одном слое
       Frame G - флаг. Слои Frame R флаг не поднимают.
  3. Фиксированная выборка v5 (модели фолдов и их пороги): доля выше порога по
     слой x keyword_pass, перевзвешенная к v5, рядом с долей keyword-фильтра, с 95 %
     CI: бутстрэп документов выборки внутри ячеек, в каждой реплике - модель
     случайного фолда (разброс выборки и модели). Это эталон проверки скоринга v5,
     зафиксированный до прогона. Суммы и средние p_on_topic v0 не считаются: v0 -
     только для ранжирования (решение 2026-10-02).

Входы (selection, cv и OOF выбранной модели) - из одного прогона с чистым кодом, и
код, который их построил и которым они читаются, с тех пор не менялся (иначе
StaleArtifact): ни один отслеживаемый файл scripts/ не изменён и не удалён, и ни
один загруженный в этот процесс .py-файл проекта не является неотслеживаемым или
добавленным после коммита входов (кроме потребителей из NOT_INPUT_CODE).
Пишет logs/relevance_v0/diagnostics.json.

  venv\\Scripts\\python scripts\\relevance_diagnostics.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

import relevance_cv as rcv
import relevance_v0 as rv

OUT_PATH: Path = rv.SUMMARY_DIR / "diagnostics.json"
CALIBRATION_BINS: int = 10
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
REGIONS: tuple[str, ...] = ("source gold", "source recall", "Frame G", "Frame R")
# Потребители входов, а не их источник: генератор отчёта, этот скрипт и скоринг. Их
# версия записана в run_identity их собственных сводок (коммит HEAD, чистый код).
NOT_INPUT_CODE: frozenset[str] = frozenset({"scripts/relevance_report.py", "scripts/relevance_diagnostics.py",
                                            "scripts/relevance_score.py"})


# 1. Калибровка / Калибрлеу
def calibration(y, p, w=None, bins: int = CALIBRATION_BINS) -> dict:
    """
    Средний p, доля on-topic, CITL = их разность, Brier и ECE (равные бины [0, 1]),
    все - с весами w (None - без весов). Пусто или сумма весов 0 - None.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    total = float(w.sum()) if len(w) else 0.0
    out = {"n": int(len(y)), "n_on": int(y.sum()), "weight_sum": round(total, 4)}
    if total <= 0:
        return {**out, "mean_p": None, "observed": None, "citl": None, "brier": None, "ece": None}
    mean_p, observed = float((w * p).sum() / total), float((w * y).sum() / total)
    b = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for k in range(bins):
        wk = w[b == k].sum()
        if wk > 0:
            e += wk / total * abs((w * p)[b == k].sum() / wk - (w * y)[b == k].sum() / wk)
    return {**out, "mean_p": mean_p, "observed": observed, "citl": mean_p - observed,
            "brier": float((w * (p - y) ** 2).sum() / total), "ece": float(e)}


def _rounded(c: dict) -> dict:
    return {k: (rcv._r(v) if isinstance(v, float) else v) for k, v in c.items()}


def group_specs(docs: pd.DataFrame, frames: dict[str, pd.Series]) -> list[dict]:
    """Регионы (источники без весов, рамки с весами), затем слои Frame G и Frame R."""
    src, layer = docs["label_source"], docs["actor_type"]
    wg = docs.index.to_series().map(frames["G"])
    wr = docs.index.to_series().map(frames["R"])
    specs = [("source gold", "region", src == "gold", None), ("source recall", "region", src == "recall", None),
             ("Frame G", "region", wg.notna(), wg), ("Frame R", "region", wr.notna(), wr)]
    specs += [(f"Frame G | {lay}", "layer_judged", wg.notna() & (layer == lay), wg) for lay in LAYERS]
    specs += [(f"Frame R | {lay}", "layer_descriptive", wr.notna() & (layer == lay), wr) for lay in LAYERS]
    return [{"name": n, "scope": s, "mask": np.asarray(m, dtype=bool),
             "w": None if w is None else w.to_numpy(dtype=float)} for n, s, m, w in specs]


def calibration_groups(docs: pd.DataFrame, p_selected, p_no_keywords, frames: dict[str, pd.Series], *,
                       B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> list[dict]:
    y_all = docs["on_topic"].to_numpy(dtype=bool)
    ps_all, pa_all = np.asarray(p_selected, dtype=float), np.asarray(p_no_keywords, dtype=float)
    out = []
    for g in group_specs(docs, frames):
        m = g["mask"]
        y, ps, pa = y_all[m], ps_all[m], pa_all[m]
        w = np.ones(int(m.sum())) if g["w"] is None else g["w"][m]
        cs, ca = calibration(y, ps, w), calibration(y, pa, w)
        rec = {"name": g["name"], "scope": g["scope"], "weighted": g["w"] is not None,
               "selected": _rounded(cs), "no_keywords": _rounded(ca)}
        if cs["citl"] is None:
            rec["selected"]["citl_ci"] = rec["no_keywords"]["citl_ci"] = [None, None]
            rec["abs_citl_diff"], rec["abs_citl_diff_ci"] = None, [None, None]
        else:
            def stat(idx, y=y, ps=ps, pa=pa, w=w):
                tw = w[idx].sum()
                obs = (w[idx] * y[idx]).sum() / tw
                c_s, c_a = (w[idx] * ps[idx]).sum() / tw - obs, (w[idx] * pa[idx]).sum() / tw - obs
                return [c_s, c_a, abs(c_a) - abs(c_s)]

            boot = rcv.bootstrap_stats(docs[m].reset_index(), stat, B=B, seed=seed)
            rec["selected"]["citl_ci"], rec["no_keywords"]["citl_ci"] = rcv.ci(boot[:, 0]), rcv.ci(boot[:, 1])
            rec["abs_citl_diff"] = rcv._r(abs(ca["citl"]) - abs(cs["citl"]))
            rec["abs_citl_diff_ci"] = rcv.ci(boot[:, 2])
        out.append(rec)
    return out


def material(ci_pair) -> bool:
    """CI не содержит 0. / CI нөлді қамтымайды."""
    return bool(ci_pair) and ci_pair[0] is not None and (ci_pair[0] > 0 or ci_pair[1] < 0)


def verdicts(groups: list[dict]) -> dict:
    """Флаги для автора по правилу из шапки модуля. / Иесіне арналған белгілер."""
    regions = []
    for g in groups:
        if g["scope"] != "region":
            continue
        d = g["abs_citl_diff_ci"]
        status = ("better" if d[0] is not None and d[0] > 0 else
                  "worse" if d[1] is not None and d[1] < 0 else "not shown better")
        regions.append({"group": g["name"], "status": status,
                        "selected_citl_material": material(g["selected"]["citl_ci"])})
    layer_material = [g["name"] for g in groups if g["scope"] == "layer_judged" and material(g["selected"]["citl_ci"])]
    descriptive = [g["name"] for g in groups
                   if g["scope"] == "layer_descriptive" and material(g["selected"]["citl_ci"])]
    return {"keyword_regions": regions, "keyword_flag": any(r["status"] != "better" for r in regions),
            "selected_material_regions": [r["group"] for r in regions if r["selected_citl_material"]],
            "layer_material": layer_material, "layer_flag": bool(layer_material),
            "descriptive_material": descriptive}


# 2. Выборка v5 против keyword-фильтра
def v5_gate_table(sample: pd.DataFrame, res: rcv.CVResult, variant: str, info: dict, *,
                  B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    cells = sample.drop_duplicates("doc_id_v3").set_index("doc_id_v3")["cell"]
    flags = rcv.sample_flags(sample, res, variant)
    folds = sorted(flags)
    n_v5 = info["v5_docs_by_cell"]
    rows, arrays = {}, {}
    for c in sorted(cells.unique()):
        idx = cells.index[cells == c]
        arrays[c] = np.vstack([flags[f].reindex(idx).to_numpy(dtype=float) for f in folds])
        share = {int(f): float(a.mean()) for f, a in zip(folds, arrays[c])}
        s_mean, n = float(np.mean(list(share.values()))), int(n_v5[c])
        rows[c] = {"sample_docs": int(len(idx)), "v5_docs": n, "gate_share": 1.0 if c.endswith("|kw") else 0.0,
                   "share_above_by_fold": share, "share_above": s_mean, "share_min": min(share.values()),
                   "share_max": max(share.values()), "v5_docs_above": s_mean * n}
    rng = np.random.default_rng(seed)
    boot = {c: np.empty(B) for c in rows}
    for b in range(B):
        f = int(rng.integers(len(folds)))
        for c, a in arrays.items():
            boot[c][b] = a[f, rng.integers(0, a.shape[1], a.shape[1])].mean()
    for c in rows:
        rows[c]["share_above_ci"] = rcv.ci(boot[c])

    def combine(names: list[str]) -> dict:
        n = sum(rows[c]["v5_docs"] for c in names)
        above = sum(rows[c]["v5_docs_above"] for c in names)
        reps = sum(boot[c] * rows[c]["v5_docs"] for c in names) / n
        return {"v5_docs": n, "v5_docs_above": above, "share_above": above / n, "share_above_ci": rcv.ci(reps),
                "gate_share": sum(rows[c]["gate_share"] * rows[c]["v5_docs"] for c in names) / n}

    layers = {lay: combine([c for c in rows if c.split("|")[0] == lay])
              for lay in sorted({c.split("|")[0] for c in rows})}
    return {"variant": variant, "B": B, "seed": seed, "cells": rows, "layers": layers, "total": combine(list(rows))}


# 3. Происхождение входов
def changed_code(since: str, until: str | None = None, repo: Path = rv.PROJECT_ROOT) -> list[str]:
    """
    Отслеживаемые файлы scripts/, изменённые или удалённые между коммитом since и
    until (None - рабочее дерево), кроме NOT_INPUT_CODE. Добавленные файлы не
    """
    args = ["git", "-C", str(repo), "-c", "core.quotepath=off", "diff", "--name-only", "--diff-filter=a", since]
    args += ([until] if until else []) + ["--", "scripts/"]
    out = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return sorted(set(out.splitlines()) - NOT_INPUT_CODE - {""})


def _git_lines(repo: Path, *args: str) -> list[str]:
    out = subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=off", *args], capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout
    return [x for x in out.split("\0") if x]


def loaded_code_files(repo: Path = rv.PROJECT_ROOT, modules=None) -> list[str]:
    """
    .py-файлы проекта (вне venv/), загруженные в этот процесс (sys.modules или
    modules), - пути относительно repo. / Процеске жүктелген жоба файлдары.
    """
    repo = Path(repo).resolve()
    venv = repo / "venv"
    out = set()
    for m in (list(sys.modules.values()) if modules is None else modules):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        # Существующий файл: у части модулей torch __file__ - относительное имя без файла.
        if p.suffix == ".py" and repo in p.parents and venv not in p.parents and p.is_file():
            out.add(p.relative_to(repo).as_posix())
    return sorted(out)


def new_loaded_code(since: str | None, *, repo: Path = rv.PROJECT_ROOT, loaded: list[str] | None = None) -> dict:
    """
    Загруженный код вне коммита входов: неотслеживаемые .py - всегда; добавленные
    после since - кроме NOT_INPUT_CODE. Все неотслеживаемые файлы записываются,
    """
    loaded = loaded_code_files(repo) if loaded is None else sorted(loaded)
    untracked = sorted(line[3:] for line in _git_lines(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
                       if line.startswith("?? "))
    added = set(_git_lines(repo, "diff", "--name-only", "-z", "--diff-filter=A", since)) if since else set()
    lu = sorted(set(loaded) & set(untracked))
    la = sorted(set(loaded) & added)
    return {"since": since, "loaded": loaded, "untracked_all": untracked, "loaded_untracked": lu,
            "loaded_added_since_input": la, "flagged": sorted(set(lu) | (set(la) - NOT_INPUT_CODE))}


def assert_no_new_loaded_code(since: str | None, **kwargs) -> dict:
    """new_loaded_code; есть флаги - StaleArtifact. / Жаңа жүктелген код - қате."""
    r = new_loaded_code(since, **kwargs)
    if r["flagged"]:
        raise rv.StaleArtifact(f"во время прогона загружен код вне коммита входов: {r['flagged']}")
    return r


def check_inputs(idents: dict[str, dict | None], *, changed=changed_code, new_code=new_loaded_code) -> str:
    """
    Все входы - один прогон с чистым кодом, и код с тех пор не менялся (изменённые
    файлы - changed, загруженный новый код - new_code); иначе StaleArtifact.
    """
    commits = {name: (i or {}).get("git_commit") for name, i in idents.items()}
    if any(c is None for c in commits.values()) or len(set(commits.values())) != 1:
        raise rv.StaleArtifact(f"входы не из одного прогона: {commits}")
    dirty = [name for name, i in idents.items() if i.get("code_clean") is not True]
    if dirty:
        raise rv.StaleArtifact(f"входы записаны незакоммиченным кодом: {dirty}")
    commit = next(iter(commits.values()))
    moved = changed(commit)
    if moved:
        raise rv.StaleArtifact(f"код, который строил и читает входы, изменился с {commit[:7]}: {moved}")
    loaded = new_code(commit)
    if loaded["flagged"]:
        raise rv.StaleArtifact(f"во время прогона загружен код вне коммита входов {commit[:7]}: {loaded['flagged']}")
    return commit


def oof_name(base_label: str) -> str:
    """m3|e5-small|... -> oof_m3_e5-small; m1|... -> oof_m1. / OOF файлының аты."""
    parts = base_label.split("|")
    return f"oof_{parts[0]}" + (f"_{parts[1]}" if parts[0] == "m3" else "")


def run(out: Path, summary_dir: Path = rv.SUMMARY_DIR, *, B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    identity = rv.run_identity()
    sel = json.loads((summary_dir / "selection.json").read_text(encoding="utf-8"))
    base, _, variant = sel["selected"].rpartition("|par=")
    stem, _, _kw = base.rpartition("|kw=")
    alt = f"{stem}|kw=none"
    oof_path = summary_dir / f"{oof_name(base)}.json"
    cv_path = summary_dir / f"{oof_name(base).replace('oof_', 'cv_', 1)}.json"
    oof = rcv.read_oof(oof_path)
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    commit = check_inputs({"selection.json": sel.get("run_identity"), oof_path.name: oof.get("run_identity"),
                           cv_path.name: cv.get("run_identity")})
    units, frames = rcv.build_units()
    sample, info = rcv.build_sample(units)
    if oof["unit_ids"] != units["unit_id"].astype(str).tolist():
        raise ValueError(f"{oof_path.name}: другие единицы или порядок")
    if oof["sample_unit_ids"] != sample["unit_id"].astype(str).tolist():
        raise ValueError(f"{oof_path.name}: другая выборка v5")
    if alt not in oof["configs"]:
        raise ValueError(f"{oof_path.name}: нет конфигурации без ключевых признаков {alt}")
    res = oof["configs"][base]["result"]
    dp = rcv.doc_predictions(units, res, variant)
    dp_alt = rcv.doc_predictions(units, oof["configs"][alt]["result"], variant)
    if not dp.index.equals(dp_alt.index):
        raise ValueError("документы двух конфигураций не совпадают")
    groups = calibration_groups(dp, dp["score_cal"], dp_alt["score_cal"], frames, B=B, seed=seed)
    gate = v5_gate_table(sample, res, variant, info, B=B, seed=seed)
    ev = cv["configs"][base]["variants"][variant]
    whole = calibration(dp["on_topic"], dp["score_cal"])
    cv_cells = ev["v5_sample"]["share_by_cell"]
    summary = {
        "run_identity": identity, "input_commit": commit, "selected": sel["selected"],
        "no_keywords": f"{alt}|par={variant}", "B": B, "seed": seed,
        "rule": __doc__.split("\n\n")[1].strip() + "\n\n" + __doc__.split("\n\n")[2].strip(),
        "sanity": {"docs": int(len(dp)), "by_source": dp["label_source"].value_counts().to_dict(),
                   "by_layer": dp["actor_type"].value_counts().to_dict(),
                   "by_lang_v5": dp["lang_v5"].value_counts().to_dict(),
                   "null_scores": int(dp["score_cal"].isna().sum() + dp_alt["score_cal"].isna().sum()),
                   "frame_G_docs": int(dp.index.isin(frames["G"].index).sum()),
                   "frame_R_docs": int(dp.index.isin(frames["R"].index).sum()),
                   "sample_docs": int(sample["doc_id_v3"].nunique()), "sample_units": int(len(sample)),
                   "sample_docs_by_cell": sample.drop_duplicates("doc_id_v3")["cell"].value_counts().to_dict()},
        # Сверка с цифрами cv-сводки, посчитанными другим кодом (evaluate).
        "cross_checks": {"brier_platt": [rcv._r(whole["brier"]), ev["calibration"]["brier_platt"]],
                         "ece_platt": [rcv._r(whole["ece"]), ev["calibration"]["ece_platt"]],
                         "share_by_cell_max_abs_diff": rcv._r(max(abs(gate["cells"][c]["share_above"] - cv_cells[c])
                                                                  for c in cv_cells))},
        "calibration_groups": groups, "verdicts": verdicts(groups), "v5_gate": gate,
    }
    summary["loaded_code"] = assert_no_new_loaded_code(commit)  # и модули, загруженные по ходу прогона
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Диагностика перед скорингом v5 (из OOF, без обучения)")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    s = run(args.out)
    v = s["verdicts"]
    logger.info("Флаг ключевых признаков: {}; флаг слоя: {}; сводка {}", v["keyword_flag"], v["layer_flag"], args.out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
