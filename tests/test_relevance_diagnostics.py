# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import relevance_cv as rcv  # noqa: E402
import relevance_v0 as rv  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
B_TEST = 300


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def _rd():
    import relevance_diagnostics as rd
    return rd


# Gold: 100 документов на слой, on-topic 50 / 30 / 10; recall: 30 на слой, 5 / 10 / 5.
GOLD_ON = {"government": 50, "blogger": 30, "mass": 10}
RECALL_ON = {"government": 5, "blogger": 10, "mass": 5}
W_G = {"government": 1.0, "blogger": 2.0, "mass": 4.0}
W_R = {"government": 10.0, "blogger": 1.0, "mass": 5.0}


def synth_docs() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    rows = [{"doc_id_v3": f"{src[0]}_{lay}_{i}", "on_topic": i < k, "label_source": src, "actor_type": lay,
             "group": f"{src[0]}_{lay}_{i}"}
            for src, on, n in (("gold", GOLD_ON, 100), ("recall", RECALL_ON, 30))
            for lay, k in on.items() for i in range(n)]
    docs = pd.DataFrame(rows).set_index("doc_id_v3")
    frames = {"G": pd.Series({d: W_G[r.actor_type] for d, r in docs.iterrows() if r.label_source == "gold"}),
              "R": pd.Series({d: W_R[r.actor_type] for d, r in docs.iterrows() if r.label_source == "recall"})}
    return docs, frames


def p_cell_rate(docs: pd.DataFrame) -> np.ndarray:
    """p = доля on-topic своей ячейки (источник x слой): CITL = 0 в любой группе."""
    rate = {("gold", k): v / 100 for k, v in GOLD_ON.items()} | {("recall", k): v / 30 for k, v in RECALL_ON.items()}
    return np.array([rate[(s, a)] for s, a in zip(docs["label_source"], docs["actor_type"])])


def p_flat(docs: pd.DataFrame, gold: float, recall: float) -> np.ndarray:
    return np.where(docs["label_source"] == "gold", gold, recall)


def _group(groups: list[dict], name: str) -> dict:
    return next(g for g in groups if g["name"] == name)


def k1_calibration() -> None:
    print("\n[K1] calibration: средний p, доля, CITL, Brier, ECE")
    rd = _rd()
    c = rd.calibration([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5])
    check(abs(c["mean_p"] - 0.5) < 1e-12 and abs(c["observed"] - 0.25) < 1e-12 and abs(c["citl"] - 0.25) < 1e-12
          and abs(c["brier"] - 0.25) < 1e-12 and abs(c["ece"] - 0.25) < 1e-12, f"без весов: арифметика {c}")
    c = rd.calibration([1, 0], [0.8, 0.2], [3.0, 1.0])
    check(abs(c["mean_p"] - 0.65) < 1e-12 and abs(c["observed"] - 0.75) < 1e-12 and abs(c["citl"] + 0.1) < 1e-12
          and abs(c["brier"] - 0.04) < 1e-12 and abs(c["ece"] - 0.2) < 1e-12, f"с весами: арифметика {c}")
    rng = np.random.default_rng(7)
    y, p = rng.random(400) < 0.3, rng.random(400)
    c = rd.calibration(y, p)
    check(abs(c["brier"] - rcv.brier(y, p)) < 1e-12 and abs(c["ece"] - rcv.ece(y, p)) < 1e-12,
          "без весов Brier и ECE = relevance_cv.brier / ece")
    e, z = rd.calibration([], []), rd.calibration([1, 0], [0.5, 0.5], [0.0, 0.0])
    check(e["citl"] is None and e["n"] == 0 and z["citl"] is None and z["brier"] is None,
          "пусто и нулевые веса → None, не падение")


def k2_groups() -> None:
    print("\n[K2] Группы: веса дизайна, CI CITL")
    rd = _rd()
    docs, frames = synth_docs()
    good, bad = p_cell_rate(docs), p_flat(docs, 0.3, 0.5)
    groups = rd.calibration_groups(docs, bad, good, frames, B=B_TEST, seed=1)
    names = [g["name"] for g in groups]
    check(names[:4] == ["source gold", "source recall", "Frame G", "Frame R"] and len(names) == 10,
          f"группы: регионы, затем слои Frame G и Frame R ({len(names)})")
    fg = _group(groups, "Frame G")["selected"]
    check(abs(fg["citl"] - (0.3 - 150 / 700)) < 1e-4, f"CITL Frame G с весами = 0.3 − 150/700: {fg['citl']}")
    fr = _group(groups, "Frame R")["selected"]
    exp_r = 0.5 - (5 * 10 + 10 * 1 + 5 * 5) / (30 * 10 + 30 * 1 + 30 * 5)
    check(abs(fr["citl"] - exp_r) < 1e-4, f"CITL Frame R с весами = арифметика: {fr['citl']}")
    gold = _group(groups, "source gold")["selected"]
    check(abs(gold["citl"]) < 1e-12 and rd.material(_group(groups, "Frame G | government")["selected"]["citl_ci"]),
          "без весов gold откалиброван в целом, а слой government — нет")
    check(all(not rd.material(g["no_keywords"]["citl_ci"]) for g in groups if g["selected"]["n"]),
          "откалиброванная по ячейкам: CI CITL содержит 0 во всех группах")
    check(rd.material(_group(groups, "Frame R")["selected"]["citl_ci"]), "сдвинутая: CI CITL Frame R не содержит 0")


def k3_verdicts() -> None:
    print("\n[K3] Флаги: ключевые признаки и слой")
    rd = _rd()
    docs, frames = synth_docs()
    good = p_cell_rate(docs)
    off = np.clip(good + 0.25, 0, 1)
    v = rd.verdicts(rd.calibration_groups(docs, good, off, frames, B=B_TEST, seed=1))
    check(all(r["status"] == "better" for r in v["keyword_regions"]) and v["keyword_flag"] is False,
          "self+parent лучше во всех регионах → флага нет")
    v = rd.verdicts(rd.calibration_groups(docs, off, good, frames, B=B_TEST, seed=1))
    check(all(r["status"] == "worse" for r in v["keyword_regions"]) and v["keyword_flag"] is True,
          "отр. контроль: поменять местами → worse и флаг")
    v = rd.verdicts(rd.calibration_groups(docs, good, good, frames, B=B_TEST, seed=1))
    check(all(r["status"] == "not shown better" for r in v["keyword_regions"]) and v["keyword_flag"] is True,
          "одинаковые → not shown better и флаг")
    check(v["layer_flag"] is False, "отр. контроль: откалиброванная по слоям → флага слоя нет")
    v = rd.verdicts(rd.calibration_groups(docs, p_flat(docs, 0.3, 0.3), good, frames, B=B_TEST, seed=1))
    check(v["layer_flag"] is True and {"Frame G | government", "Frame G | mass"} <= set(v["layer_material"]),
          f"слои Frame G существенно ≠ 0 → флаг ({v['layer_material']})")
    p_r = np.where(docs["label_source"] == "gold", good, 0.9)
    v = rd.verdicts(rd.calibration_groups(docs, p_r, good, frames, B=B_TEST, seed=1))
    check(v["layer_flag"] is False and len(v["descriptive_material"]) == 3,
          "слои Frame R существенно ≠ 0, но флаг слоя не поднят (описательно)")


def synth_sample() -> tuple[pd.DataFrame, rcv.CVResult, dict]:
    units = ([("a%d" % i, "", "blogger|kw") for i in range(4)] + [("b%d" % i, "", "blogger|nokw") for i in range(4)]
             + [("c1", "kz", "government|kw"), ("c1", "ru", "government|kw"), ("c2", "", "government|kw")])
    sample = pd.DataFrame(units, columns=["doc_id_v3", "half", "cell"])
    sample["unit_id"] = sample["doc_id_v3"] + sample["half"]
    scores = {0: [0.9, 0.8, 0.2, 0.1, 0.6, 0.1, 0.1, 0.1, 0.9, 0.2, 0.7],
              1: [0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.6, 0.5, 0.8, 0.3]}
    thr = {v: 0.5 for v in ("mean", "ru", "unit")}
    res = rcv.CVResult(np.zeros(0), {0: dict(thr), 1: dict(thr)}, {f: {"mean": (1.0, 0.0), "ru": (1.0, 0.0)} for f in (0, 1)},
                       sample_scores={f: np.asarray(s) for f, s in scores.items()})
    info = {"v5_docs_by_cell": {"blogger|kw": 1000, "blogger|nokw": 3000, "government|kw": 200}}
    return sample, res, info


def k4_v5_gate() -> None:
    print("\n[K4] Выборка v5: доли по ячейкам, перевзвешивание к v5, фильтр")
    rd = _rd()
    sample, res, info = synth_sample()
    g = rd.v5_gate_table(sample, res, "ru", info)
    c = g["cells"]
    check(abs(c["blogger|kw"]["share_above"] - 0.75) < 1e-12 and abs(c["blogger|nokw"]["share_above"] - 0.25) < 1e-12
          and abs(c["government|kw"]["share_above"] - 0.5) < 1e-12, "доли выше порога по ячейкам (среднее фолдов)")
    check(c["blogger|kw"]["share_min"] == 0.5 and c["blogger|kw"]["share_max"] == 1.0, "размах по фолдам")
    blog = g["layers"]["blogger"]
    check(abs(blog["share_above"] - 1500 / 4000) < 1e-12 and abs(blog["gate_share"] - 0.25) < 1e-12
          and abs(blog["v5_docs_above"] - 1500) < 1e-9, "слой: (0.75·1000 + 0.25·3000)/4000, фильтр 1000/4000")
    t = g["total"]
    check(abs(t["share_above"] - 1600 / 4200) < 1e-12 and abs(t["gate_share"] - 1200 / 4200) < 1e-12, "итог по v5")
    m = rd.v5_gate_table(sample, res, "mean", info)["cells"]["government|kw"]["share_above"]
    check(abs(m - 0.75) < 1e-12, f"отр. контроль: вариант mean берёт среднее половин и даёт другое ({m})")
    check(all("mean_p" not in r and "v5_expected_on" not in r for r in [*c.values(), *g["layers"].values(), t]),
          "суммы и средние p_on_topic v0 не считаются (решение владельца)")
    inside = all(r["share_above_ci"][0] <= r["share_above"] <= r["share_above_ci"][1]
                 for r in [*c.values(), *g["layers"].values(), t])
    check(inside, "CI доли содержит точечную оценку в ячейках, слоях и итоге")
    res_all = rcv.CVResult(np.zeros(0), {f: {v: 0.0 for v in ("mean", "ru", "unit")} for f in (0, 1)}, res.platt,
                           sample_scores=res.sample_scores)
    g0 = rd.v5_gate_table(sample, res_all, "ru", info)
    check(all(r["share_above_ci"] == [1.0, 1.0] for r in g0["cells"].values()), "все выше порога → CI [1, 1]")
    split = {0: [0.1] * 4 + [0.1] * 4 + [0.1, 0.1, 0.1], 1: [0.9] * 4 + [0.1] * 4 + [0.1, 0.1, 0.1]}
    res_split = rcv.CVResult(np.zeros(0), res.thresholds, res.platt, sample_scores={f: np.asarray(s) for f, s in split.items()})
    ci_split = rd.v5_gate_table(sample, res_split, "ru", info)["cells"]["blogger|kw"]["share_above_ci"]
    per_doc = np.mean([np.asarray(s[:4]) >= 0.5 for s in split.values()], axis=0)
    check(ci_split == [0.0, 1.0] and set(per_doc) == {0.5},
          f"CI включает разброс моделей фолдов: [0, 1] ({ci_split}); бутстрэп только документов дал бы 0.5")


def ident(commit: str = "abc1234", clean: bool = True) -> dict:
    return {"git_commit": commit, "git_dirty": False, "code_clean": clean}


def k5_provenance() -> None:
    print("\n[K5] Происхождение входов")
    rd = _rd()
    ok = {"selection.json": ident(), "oof.json": ident(), "cv.json": ident()}
    check(rd.check_inputs(ok, changed=lambda c: [], new_code=no_new_code) == "abc1234",
          "входы одного чистого прогона → коммит")
    bad = [({**ok, "cv.json": ident("def5678")}, "разные коммиты"),
           ({**ok, "oof.json": ident(clean=False)}, "незакоммиченный код"),
           ({**ok, "oof.json": None}, "нет run_identity")]
    for idents, what in bad:
        err = raises(rd.check_inputs, idents, changed=lambda c: [], new_code=no_new_code)
        check(err is not None and "StaleArtifact" in err, f"отр. контроль: {what} → отказ")
    err = raises(rd.check_inputs, ok, changed=lambda c: ["scripts/relevance_cv.py"], new_code=no_new_code)
    check(err is not None and "relevance_cv.py" in err, "отр. контроль: код изменился с коммита прогона → отказ")
    err = raises(rd.check_inputs, ok, changed=lambda c: [], new_code=lambda c: {"flagged": ["scripts/new_mod.py"]})
    check(err is not None and "StaleArtifact" in err and "new_mod.py" in err,
          "отр. контроль: во время прогона загружен новый код → отказ")
    check(rd.changed_code("bc9b88a", "bc9b88a") == [], "коммит с самим собой → пусто")

    def raw(a, b):
        return subprocess.run(["git", "-C", str(PROJECT_ROOT), "diff", "--name-only", a, b, "--", "scripts/"],
                              capture_output=True, text=True, check=True).stdout.split()
    check("scripts/relevance_cv.py" in rd.changed_code("942a741", "bc9b88a"), "изменённый relevance_cv.py — в списке")
    check(rd.changed_code("1e8f5ee", "942a741") == [] and "scripts/relevance_cv.py" in raw("1e8f5ee", "942a741"),
          "добавленные файлы не считаются, хотя git их видит")
    check("scripts/relevance_report.py" not in rd.changed_code("bc9b88a", "869d25e")
          and "scripts/relevance_report.py" in raw("bc9b88a", "869d25e"),
          "генератор отчёта исключён, хотя git видит его изменение")
    # Просмотр 2026-10-22: blob версий 795e8ee - литералы; relevance_encoders позже закреплён заново (parquet_io).
    reviewed = {"scripts/relevance_encoders.py": "4b5d6a8cdb1f9f317a174c34ae192e3021cb50d7",
                "scripts/sentiment_finetune.py": "7ad36098c207fd91cd82e3f1c7de1ebc2ef94430"}
    with mock.patch.dict(rd.REVIEWED_CHANGES, reviewed):
        check(rd.changed_code("488a7ce", "795e8ee") == [] and set(reviewed) <= set(raw("488a7ce", "795e8ee")),
              "просмотренные изменения (blob = записанному в REVIEWED_CHANGES) не флагуются, хотя git их видит")
    check(all(rd.blob_of(p, "795e8ee") == sha for p, sha in reviewed.items())
          and all(rd.blob_of(p, None) == rd.REVIEWED_CHANGES[p] for p in sorted(reviewed)),
          "blob коммита = записанному при просмотре; blob рабочего дерева = закреплённому сейчас")
    saved = rd.REVIEWED_CHANGES
    try:
        rd.REVIEWED_CHANGES = dict.fromkeys(saved, "0" * 40)
        check(set(rd.changed_code("488a7ce", "795e8ee")) == set(reviewed), "отр. контроль: другой blob → снова изменение")
    finally:
        rd.REVIEWED_CHANGES = saved
    check(rd.oof_name("m3|e5-small|long=b|kw=self+parent") == "oof_m3_e5-small" and rd.oof_name("m1|kw=self") == "oof_m1",
          "имя OOF-файла по метке конфигурации")
    check(issubclass(rv.StaleArtifact, RuntimeError), "отказ — StaleArtifact")


def no_new_code(commit) -> dict:
    return {"flagged": []}


def k6_loaded_code() -> None:
    print("\n[K6] Загруженный код вне коммита входов")
    rd = _rd()
    repo = OUT_DIR / "k6_repo"
    if repo.exists():
        shutil.rmtree(repo)
    (repo / "scripts").mkdir(parents=True)

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                              capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q")
    (repo / "scripts" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "c1")
    c1 = git("rev-parse", "HEAD")
    for name in ("b.py", "relevance_score.py"):
        (repo / "scripts" / name).write_text("y = 2\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "c2")
    for name in ("c.py", "e.py"):
        (repo / "scripts" / name).write_text("z = 3\n", encoding="utf-8")
    loaded = ["scripts/a.py", "scripts/b.py", "scripts/c.py", "scripts/relevance_score.py"]
    r = rd.new_loaded_code(c1, repo=repo, loaded=loaded)
    check(r["flagged"] == ["scripts/b.py", "scripts/c.py"], f"загружены добавленный и неотслеживаемый → флаг {r['flagged']}")
    check({"scripts/c.py", "scripts/e.py"} <= set(r["untracked_all"]), "все неотслеживаемые записаны, загруженные или нет")
    check("scripts/relevance_score.py" in r["loaded_added_since_input"] and "scripts/relevance_score.py" not in r["flagged"],
          "потребитель из NOT_INPUT_CODE виден, но не флагуется")
    check(rd.new_loaded_code(c1, repo=repo, loaded=["scripts/a.py"])["flagged"] == [],
          "отр. контроль: ничего нового не загружено → пусто")
    check(rd.new_loaded_code(None, repo=repo, loaded=loaded)["flagged"] == ["scripts/c.py"],
          "без коммита входов — только загруженные неотслеживаемые")
    err = raises(rd.assert_no_new_loaded_code, c1, repo=repo, loaded=loaded)
    check(err is not None and "StaleArtifact" in err and "c.py" in err, "флаг → StaleArtifact с путями")
    fake = [types.SimpleNamespace(__file__=str(repo / "scripts" / "a.py")),
            types.SimpleNamespace(__file__=str(repo / "venv" / "lib" / "x.py")),
            types.SimpleNamespace(__file__=str(OUT_DIR / "elsewhere.py")),
            types.SimpleNamespace(__file__=str(repo / "scripts" / "data.json")), types.SimpleNamespace(),
            types.SimpleNamespace(__file__=str(repo / "_ghost.py"))]
    check(rd.loaded_code_files(repo, modules=fake) == ["scripts/a.py"],
          "модули: только существующие .py проекта вне venv (несуществующий _ghost.py — нет)")
    check("scripts/relevance_diagnostics.py" in rd.loaded_code_files(), "процесс: загруженный модуль найден по sys.modules")


THR3 = ("mean", "ru", "unit")


def synth_gap() -> tuple[pd.DataFrame, rcv.CVResult, dict, pd.Series, dict]:
    """Выборка K4; пороги фолдов 0.15 и 0.5, порог финальной модели 0.5 (в вызове)."""
    sample, res, info = synth_sample()
    res = rcv.CVResult(np.zeros(0), {0: {v: 0.15 for v in THR3}, 1: {v: 0.5 for v in THR3}}, res.platt,
                       sample_scores=res.sample_scores)
    final = pd.Series({"a0": True, "a1": True, "a2": False, "a3": False, "b0": False, "b1": False, "b2": False,
                       "b3": False, "c1": True, "c2": False})
    pop = {"blogger|kw": {"docs": 1000, "above": 600}, "blogger|nokw": {"docs": 3000, "above": 300},
           "government|kw": {"docs": 200, "above": 100}}
    return sample, res, info, final, pop


def _near(a, b) -> bool:
    return a is not None and abs(a - b) < 1e-12


def k7_scoring_gap() -> None:
    print("\n[K7] Разрыв после скоринга: порог, модель, выборка")
    rd = _rd()
    sample, res, info, final, pop = synth_gap()
    g = rd.scoring_gap(sample, res, "ru", info, final, pop, 0.5, B=B_TEST, seed=1)
    c = g["cells"]
    # ru-баллы документов: фолд 0 - a 0.9 0.8 0.2 0.1, b 0.6 0.1 0.1 0.1, c1 0.2, c2 0.7;
    # фолд 1 - a 0.9 x4, b 0.1 0.1 0.1 0.6, c1 0.8, c2 0.3.
    exp = {"blogger|kw": (0.875, 0.75, 0.5, 0.6), "blogger|nokw": (0.25, 0.25, 0.0, 0.1),
           "government|kw": (0.75, 0.5, 0.5, 0.5)}
    got = {k: (c[k]["own"], c[k]["common"], c[k]["final"], c[k]["v5"]) for k in exp}
    check(all(all(_near(x, y) for x, y in zip(got[k], exp[k])) for k in exp),
          f"(1) свои пороги, (2) порог финальной, (3) финальная на выборке, (4) v5 — арифметика {got}")
    steps = {k: (c[k]["step_threshold"], c[k]["step_model"], c[k]["step_sample"], c[k]["step_total"]) for k in exp}
    exp_steps = {"blogger|kw": (-0.125, -0.25, 0.1, -0.275), "blogger|nokw": (0.0, -0.25, 0.1, -0.15),
                 "government|kw": (-0.25, 0.0, 0.0, -0.25)}
    check(all(all(_near(x, y) for x, y in zip(steps[k], exp_steps[k])) for k in exp),
          f"шаги порог / модель / выборка / всего {steps}")
    check(c["blogger|kw"]["common_by_fold"] == {0: 0.5, 1: 1.0} and c["blogger|kw"]["own_by_fold"] == {0: 0.75, 1: 1.0},
          "доли по фолдам на своих порогах и на общем")
    ref = rd.v5_gate_table(sample, res, "ru", info, B=B_TEST, seed=1)["cells"]
    check(all(_near(c[k]["own"], ref[k]["share_above"]) for k in exp), "(1) — та же величина, что эталон v5_gate_table")
    check(g["fold_thresholds"] == {0: 0.15, 1: 0.5} and g["threshold_raw"] == 0.5, "пороги фолдов и финальной модели записаны")
    check([c[k]["final_in_fold_range"] for k in exp] == [True, False, True],
          "(3) в размахе фолдов на общем пороге: [0.5, 1] — да, [0.25, 0.25] при 0 — нет, [0.5, 0.5] при 0.5 — да")
    check(c["blogger|nokw"]["final_ci"] == [0.0, 0.0] and c["blogger|nokw"]["v5_in_final_ci"] is False,
          "все флаги выборки ложны → CI [0, 0], v5 0.1 вне CI")
    lay = g["layers"]["blogger"]
    check(_near(lay["own"], 1625 / 4000) and _near(lay["common"], 1500 / 4000) and _near(lay["final"], 500 / 4000)
          and _near(lay["v5"], 900 / 4000) and lay["v5_docs"] == 4000,
          "слой: ячейки с весами v5 1000 и 3000")
    t = g["total"]
    check(_near(t["own"], 1775 / 4200) and _near(t["common"], 1600 / 4200) and _near(t["final"], 600 / 4200)
          and _near(t["v5"], 1000 / 4200), "итог: веса v5 по трём ячейкам")
    check(all(_near(r["step_threshold"] + r["step_model"] + r["step_sample"], r["step_total"])
              and _near(r["step_total"], r["v5"] - r["own"]) for r in [*c.values(), *g["layers"].values(), t]),
          "шаги в сумме дают (4) − (1) в ячейках, слоях и итоге")
    check(all(r["final_ci"][0] <= r["final"] <= r["final_ci"][1] for r in [*c.values(), *g["layers"].values(), t]),
          "CI (3) содержит точечную оценку")
    same = {k: {"docs": v["docs"], "above": round(c[k]["final"] * v["docs"])} for k, v in pop.items()}
    g2 = rd.scoring_gap(sample, res, "ru", info, final, same, 0.5, B=B_TEST, seed=1)
    check(all(r["v5_in_final_ci"] for r in g2["cells"].values()), "отр. контроль: v5 = (3) → в CI во всех ячейках")
    bad = [(final.drop("c2"), pop, info, "документ выборки без балла финальной модели"),
           (final, {**pop, "blogger|kw": {"docs": 999, "above": 600}}, info, "другое число документов ячейки"),
           (final, {k: v for k, v in pop.items() if k != "government|kw"}, info, "нет ячейки в совокупности")]
    for f_, p_, i_, what in bad:
        err = raises(rd.scoring_gap, sample, res, "ru", i_, f_, p_, 0.5, B=B_TEST, seed=1)
        check(err is not None and "ValueError" in err, f"отр. контроль: {what} → отказ ({err})")

    ids = ["a0", "a1", "x1", "x2", "x3", "b0"]
    layer = ["blogger", "blogger", "blogger", "mass", "mass", "blogger"]
    kw = [True, True, False, True, False, False]
    in_tr = [False, False, True, False, False, False]
    above = [True, False, True, True, False, True]
    popu, fin = rd.scored_cells(ids, layer, kw, in_tr, above, ["a0", "a1", "b0"])
    check(popu == {"blogger|kw": {"docs": 2, "above": 1}, "blogger|nokw": {"docs": 1, "above": 1},
                   "mass|kw": {"docs": 1, "above": 1}, "mass|nokw": {"docs": 1, "above": 0}},
          f"совокупность по ячейкам вне обучения (x1 в обучении не считается) {popu}")
    check(fin.to_dict() == {"a0": True, "a1": False, "b0": True}, "флаги финальной модели на документах выборки")
    for docs_, ids_, what in ((["a0", "x1"], ids, "документ выборки в обучении"),
                              (["a0", "zz"], ids, "документа выборки нет в файле"),
                              (["a0"], ids[:-1] + ["a0"], "дубль doc_id в файле")):
        err = raises(rd.scored_cells, ids_, layer, kw, in_tr, above, docs_)
        check(err is not None and "ValueError" in err, f"отр. контроль: {what} → отказ ({err})")


def k8_scored_provenance() -> None:
    print("\n[K8] Происхождение скорингового файла")
    rd = _rd()
    import relevance_score as rsc
    sel = "m3|e5-small|long=b|kw=self+parent|par=ru"
    md = {"commit": "c" * 40, "code_clean": True, "model_sha256": "ab" * 32, "selected": sel,
          "calibration": rsc.CALIBRATION_FLAG, "parallel_variant": "ru", "v5_sha256": "f0" * 32}
    ver = {"all_ok": True, "run_identity": ident("d" * 40), "scored_metadata": {"commit": "c" * 40, "model_sha256": "ab" * 32}}
    kw = {"selected": sel, "variant": "ru", "v5_sha": "f0" * 32}
    check(raises(rd.check_scored, md, ver, **kw) is None, "согласованные метаданные и verify → проходит")
    bad = [(md, {**ver, "all_ok": False}, kw, "verify не пройден"),
           (md, {**ver, "run_identity": ident("d" * 40, clean=False)}, kw, "verify незакоммиченным кодом"),
           ({**md, "model_sha256": "cd" * 32}, ver, kw, "другой хэш модели"),
           ({**md, "commit": "e" * 40}, ver, kw, "другой коммит файла"),
           ({**md, "code_clean": False}, ver, kw, "файл записан незакоммиченным кодом"),
           ({**md, "selected": sel.replace("e5-small", "labse")}, ver, kw, "другая конфигурация"),
           ({**md, "calibration": "per_region"}, ver, kw, "другой флаг калибровки"),
           (md, ver, {**kw, "variant": "mean"}, "другой вариант parallel"),
           (md, ver, {**kw, "v5_sha": "0f" * 32}, "другой v5")]
    for m_, v_, k_, what in bad:
        err = raises(rd.check_scored, m_, v_, **k_)
        check(err is not None and "StaleArtifact" in err, f"отр. контроль: {what} → отказ ({err})")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    rd = _rd()
    sample, res, info, final, pop = synth_gap()
    err = raises(rd.scoring_gap, sample.iloc[:0], rcv.CVResult(np.zeros(0), res.thresholds, res.platt,
                                                               sample_scores={0: np.zeros(0), 1: np.zeros(0)}),
                 "ru", info, final.iloc[:0], {}, 0.5, B=B_TEST, seed=1)
    check(err is not None and "ValueError" in err, f"разрыв: пустая выборка → отказ ({err})")
    one = sample[sample["doc_id_v3"] == "c2"].reset_index(drop=True)
    res1 = rcv.CVResult(np.zeros(0), res.thresholds, res.platt, sample_scores={0: np.asarray([0.7]), 1: np.asarray([0.3])})
    g1 = rd.scoring_gap(one, res1, "ru", {"v5_docs_by_cell": {"government|kw": 200}}, pd.Series({"c2": True}),
                        {"government|kw": {"docs": 200, "above": 100}}, 0.5, B=B_TEST, seed=1)
    r1 = g1["cells"]["government|kw"]
    check(r1["final_ci"] == [1.0, 1.0] and r1["v5_in_final_ci"] is False and _near(r1["own"], 0.5),
          f"разрыв: ячейка из одного документа — CI [1, 1], не падение ({r1['final_ci']})")
    docs, frames = synth_docs()
    gold_only = docs[docs["label_source"] == "gold"]
    p = p_cell_rate(gold_only)
    err = raises(rd.calibration_groups, gold_only, p, p, {"G": frames["G"], "R": frames["R"].iloc[:0]}, B=50, seed=1)
    check(err is None, f"нет recall → не падение ({err})")
    groups = rd.calibration_groups(gold_only, p, p, {"G": frames["G"], "R": frames["R"].iloc[:0]}, B=50, seed=1)
    fr = _group(groups, "Frame R")
    check(fr["selected"]["citl"] is None and fr["selected"]["citl_ci"] == [None, None]
          and not rd.material(fr["selected"]["citl_ci"]), "пустая группа: None, CI [None, None], не существенна")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="relevance_diag_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Диагностика перед скорингом v5: калибровка, флаги, выборка v5, происхождение")
        print("=" * 78)
        try:
            _rd()
        except ImportError as exc:
            check(False, f"relevance_diagnostics импортируется ({exc})")
        else:
            k1_calibration()
            k2_groups()
            k3_verdicts()
            k4_v5_gate()
            k5_provenance()
            k6_loaded_code()
            k7_scoring_gap()
            k8_scored_provenance()
            d1_degenerate()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_relevance_diagnostics(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
