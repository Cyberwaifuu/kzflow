# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_TESTS = str(PROJECT_ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
from loguru import logger  # noqa: E402

import _pinned_labels as PL  # noqa: E402
import _untracked_data as ud  # noqa: E402
import relevance_v0 as rv  # noqa: E402
import parquet_io as pio  # noqa: E402

RECALL_CHECK = PROJECT_ROOT / "docs" / "RECALL_CHECK_2026-09-29.md"

# Таблица страт золотого набора, свой
# литерал теста (правило 1): stratum -> (N_h, n_h, дней, π min, π max).
GOLD_STRATA: dict[str, tuple[int, int, int | None, float, float]] = {
    "mass_mixed": (36, 36, 23, 1.0, 1.0),
    "mass_kz": (179, 69, 39, 0.083, 1.0),
    "mass_ru": (3322, 170, 97, 0.006, 1.0),
    "blogger_mixed": (6, 6, 6, 1.0, 1.0),
    "blogger_kz": (184, 38, 33, 0.091, 1.0),
    "blogger_ru": (1190, 106, 94, 0.020, 1.0),
    "government_mixed": (4, 4, 4, 1.0, 1.0),
    "government_kz": (284, 19, 48, 0.0, 1.0),
    "government_ru": (108, 52, 22, 0.176, 1.0),
    "mass_other": (7, 0, None, 0.0, 0.0),
}
GOV_KZ_ZEROS = 261
GOV_KZ_ZERO_DAYS = ("2026-04-22", "2026-05-25")
ELIGIBLE_V1 = 5320
NEAR_DUP_DOCS = (
    ("tgpost_@aqorda_resmi:32621", "tgpost_@tv24kz_rus:25635"),
    ("tgcomment_@manualanomics:1717", "tgcomment_@manualanomics:1862",
     "tgcomment_@manualanomics:1972"),
)

OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    """Текст исключения или None. / Ерекшелік мәтіні немесе None."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def recall_check_pool() -> dict[tuple[str, str], int]:
    """N 10-280 слов по (слой, язык) из таблицы RECALL_CHECK §B1. / Кестеден оқу."""
    pool: dict[tuple[str, str], int] = {}
    text = RECALL_CHECK.read_text(encoding="utf-8")
    section = text.split("### B1. Pool sizes", 1)[1].split("\n#", 1)[0]
    for line in section.splitlines():
        m = re.match(r"\| (government|blogger|mass) \|", line)
        if not m:
            continue
        cells = [c.strip().strip("*").replace(",", "") for c in line.strip("|").split("|")]
        if len(cells) != 11:
            continue
        for lang, value in zip(("ru", "kz", "mixed", "other"), cells[6:10]):
            pool[(m.group(1), lang)] = int(value)
    return pool


def labels_for_checks(**kwargs) -> pd.DataFrame:
    """Метки для проверок 620 / 233 - закреплённые версии из git (tests/_pinned_labels.py), не рабочие файлы:"""
    return PL.load_labels(**kwargs)


def r1_loader() -> pd.DataFrame:
    print("\n[R1] Загрузчик: приведение к LABEL_ARROW_TYPES до склейки, 620 / 233")
    with PL.tampered_live_gold() as fake, mock.patch.dict(rv.LABEL_FILES, {"gold": fake}):
        err = raises(labels_for_checks)
    check(err is None, "метки проверок не зависят от рабочих файлов: при изменённом рабочем золоте "
                       f"(1 on-topic → off_topic) по-прежнему 620 / 233 ({err})")
    labels = labels_for_checks()
    check(len(labels) == 620, f"строк {len(labels)} = 620")
    check(int(labels["on_topic"].sum()) == 233, f"on-topic {int(labels['on_topic'].sum())} = 233")
    by_src = labels.groupby("label_source")["on_topic"].agg(["size", "sum"]).to_dict("index")
    check(by_src == {"gold": {"size": 500, "sum": 214}, "recall": {"size": 120, "sum": 19}},
          f"по источнику: {by_src}")

    d = case_dir("r1")
    with PL.pinned_label_files() as files:
        gold = pio.read_table(files["gold"])
    # string вместо large_string - приводится без потерь.
    small = gold.set_column(gold.schema.get_field_index("label_topic"), "label_topic",
                            gold.column("label_topic").cast(pa.string()))
    pio.write_table(small, d / "string_topic.parquet")
    got = rv.read_labelled(d / "string_topic.parquet")
    check(got.schema.field("label_topic").type == pa.large_string(),
          "label_topic: string → large_string")
    # Неприводимый тип и отсутствующая колонка - ошибка.
    bad = gold.set_column(gold.schema.get_field_index("label_sentiment"), "label_sentiment",
                          pa.array(["x"] * len(gold), pa.string()))
    pio.write_table(bad, d / "bad_sentiment.parquet")
    check(raises(rv.read_labelled, d / "bad_sentiment.parquet") is not None,
          "label_sentiment = 'x' → ошибка")
    pio.write_table(gold.drop_columns(["label_confidence"]), d / "no_conf.parquet")
    check(raises(rv.read_labelled, d / "no_conf.parquet") is not None,
          "нет label_confidence → ошибка")
    check(raises(labels_for_checks, expected_rows=621) is not None,
          "отрицательный контроль: ожидали 621 строку → ошибка")
    check(raises(rv.load_labels, expected_on=232) is not None,
          "отрицательный контроль: ожидали 232 on-topic → ошибка")
    return labels


def r2_label() -> None:
    print("\n[R2] on_topic = 'off_topic' нет в label_topic")
    cases = {'["off_topic"]': False, '["prices", "off_topic"]': False,
             '["prices"]': True, '["tariffs", "other"]': True}
    for raw, expected in cases.items():
        check(rv.parse_on_topic(raw) is expected, f"{raw} → {expected}")
    for raw in ("[]", None, "", "off_topic", '{"a": 1}', "[1]"):
        check(raises(rv.parse_on_topic, raw) is not None, f"{raw!r} → ошибка")


def r3_join(labels: pd.DataFrame) -> pd.DataFrame:
    print("\n[R3] Join с v5 по doc_id_v3")
    joined = rv.join_v5(labels)
    check(len(joined) == 620 and joined["doc_id_v3"].is_unique, f"620/620: {len(joined)}")
    check((joined["text"] == joined["text_v5"]).all(), "тексты = v5")
    check(set(joined["lang_v5"]) <= {"ru", "kz", "parallel", "mixed", "other"}
          and int((joined["lang_v5"] == "parallel").sum()) == 25,
          f"язык v5 есть у всех, parallel 25: {joined['lang_v5'].value_counts().to_dict()}")
    err = raises(rv.join_v5, labels, key="doc_id")
    check(err is not None, f"отрицательный контроль: ключ doc_id (uuid) → ошибка ({err})")
    return joined


def r4_pi(labels: pd.DataFrame) -> pd.DataFrame:
    print("\n[R4] π золотого набора = m_d/c_d воспроизводит pre-check §2")
    incl = rv.frame_g_inclusion()
    check(len(incl) == ELIGIBLE_V1, f"годных v1: {len(incl)} = {ELIGIBLE_V1}")
    for stratum, (n_pop, n_s, days, lo, hi) in GOLD_STRATA.items():
        s = incl[incl["stratum_id"] == stratum]
        got = (len(s), round(float(s["pi"].sum())), s["day"].nunique() if n_s else None,
               round(float(s["pi"].min()), 3), round(float(s["pi"].max()), 3))
        check(got == (n_pop, n_s, days, lo, hi),
              f"{stratum}: N, Σπ, дни, π min, π max = {got}, ожидали {(n_pop, n_s, days, lo, hi)}")
    check(set(incl["stratum_id"]) == set(GOLD_STRATA), f"страт {incl['stratum_id'].nunique()}")
    zk = incl[(incl["stratum_id"] == "government_kz") & (incl["pi"] == 0)]
    check(len(zk) == GOV_KZ_ZEROS and (zk["day"].min(), zk["day"].max()) == GOV_KZ_ZERO_DAYS,
          f"government_kz: π = 0 у {len(zk)}, дни {zk['day'].min()}…{zk['day'].max()}")
    # Независимо: сколько золотой файл реально взял из каждого дня страты.
    gold = labels[labels["label_source"] == "gold"]
    taken = gold.assign(day=gold["date"].str[:10]).groupby(["stratum_id", "day"]).size()
    m_d = incl.groupby(["stratum_id", "day"])["m_d"].first()
    m_d = m_d[m_d > 0]
    check({k: int(v) for k, v in taken.items()} == {k: int(v) for k, v in m_d.items()},
          f"отобрано по дням в золотом файле = m_d ({len(taken)} пар страта×день)")
    return incl


def r5_frame_g(labels: pd.DataFrame, incl: pd.DataFrame) -> None:
    print("\n[R5] Frame G: π = 0 вне совокупности оценок")

    def population_ok(pop: pd.DataFrame) -> bool:
        return len(pop) == ELIGIBLE_V1 - GOV_KZ_ZEROS - 7 and bool((pop["pi"] > 0).all())

    pop = rv.frame_g_population(incl)
    check(population_ok(pop), f"совокупность Frame G: {len(pop)} = {ELIGIBLE_V1} − {GOV_KZ_ZEROS} − 7")
    gap = rv.frame_g_gap(incl)
    check(gap.to_dict() == {"government_kz": GOV_KZ_ZEROS, "mass_other": 7},
          f"пробел покрытия по стратам: {gap.to_dict()}")
    w = rv.frame_g_weights(labels, incl)
    gold = labels["label_source"] == "gold"
    check(w.index.equals(labels.index[gold]) and bool(np.isfinite(w).all()) and bool((w >= 1).all()),
          f"веса 500 золотых: конечны, ≥ 1 (max {w.max():.1f})")
    # Σ_{i∈s} 1/π_i = Σ_d m_d * c_d/m_d = Σ c_d по дням с m_d > 0 - ровно совокупность.
    check(abs(float(w.sum()) - len(pop)) < 1e-6, f"Σ весов {w.sum():.3f} = совокупность {len(pop)}")
    check(not population_ok(incl), "отрицательный контроль: без исключения π = 0 сверка не проходит")


def r6_frame_r(labels: pd.DataFrame) -> None:
    print("\n[R6] Frame R: N_h/n_h по слою × старому языку")
    doc_pool = recall_check_pool()
    rec = labels[labels["label_source"] == "recall"]

    def frame_r_mismatches() -> list[str]:
        out = [] if rv.RECALL_POOL_10_280 == doc_pool else ["N_h в коде ≠ таблица RECALL_CHECK"]
        w = rv.frame_r_weights(labels)
        for layer in ("government", "blogger", "mass"):
            sampled = sum(v for (lay, lang), v in doc_pool.items() if lay == layer and lang != "other")
            s = float(w[rec["actor_type"] == layer].sum())
            if abs(s - sampled) > 1e-6:
                out.append(f"{layer}: Σ весов {s:.0f} ≠ N без other {sampled}")
        return out

    check(len(doc_pool) == 12 and not frame_r_mismatches(),
          f"N_h в коде = таблица RECALL_CHECK ({len(doc_pool)} ячеек); Σ весов слоя = N слоя без other")
    w = rv.frame_r_weights(labels)
    check(w.index.equals(rec.index), "веса у всех 120 recall-документов")
    gap = rv.frame_r_gap(labels)
    check(gap == {k: v for k, v in doc_pool.items() if k[1] == "other"},
          f"пробел покрытия Frame R (other, n = 0): {sum(gap.values())}")
    # Константа меняется на месте и возвращается: атрибут модуля не перепривязан.
    cell = ("mass", "ru")
    rv.RECALL_POOL_10_280[cell] += 1
    try:
        caught = frame_r_mismatches()
    finally:
        rv.RECALL_POOL_10_280[cell] -= 1
    check(len(caught) == 2, f"отрицательный контроль: N_h mass|ru + 1 ловится обеими сверками {caught}")


def r7_folds(labels: pd.DataFrame, joined: pd.DataFrame) -> None:
    print("\n[R7] Фолды: StratifiedGroupKFold(5, seed 42), группы целы")
    folds = rv.make_folds(labels)
    again = rv.make_folds(labels)
    check(folds.equals(again), "детерминированы")
    check(sorted(folds.unique().tolist()) == [0, 1, 2, 3, 4] and len(folds) == 620, "5 фолдов, 620 документов")
    key, merges = rv.fold_strata(labels)
    sizes = key.value_counts()
    check(int(sizes.min()) >= 5, f"после слияния ячейки ≥ 5: min {int(sizes.min())}; слияния {merges}")
    check(all(a.split("|")[2] == b.split("|")[2] for a, b in merges.items()),
          "слияния только внутри слоя")
    by_id = dict(zip(labels["doc_id_v3"], folds))
    for group in NEAR_DUP_DOCS:
        check(len({by_id[d] for d in group}) == 1, f"near-dup {group[0]}…: один фолд")
    units = rv.expand_parallel(joined.assign(fold=folds.values, group=rv.group_ids(labels).values))
    check(int((units["half"] != "").sum()) == 50 and len(units) == 645,
          f"строки обучения: {len(units)} (25 parallel → 50 половин)")
    check(not rv.group_violations(units), "половины parallel и группы — в одном фолде")
    broken = units.copy()
    first = broken.index[broken["half"] == "kz"][0]
    broken.loc[first, "fold"] = (broken.loc[first, "fold"] + 1) % 5
    check(bool(rv.group_violations(broken)), "отрицательный контроль: разорванная группа ловится")


def r8_features(joined: pd.DataFrame) -> None:
    print("\n[R8] Признаки: только text и ключевые слова v5")
    allowed = list(rv.ALLOWED_FEATURE_INPUTS)
    check(set(allowed) == {"text", "n_keywords_self", "parent_keyword_pass"}, f"входы признаков: {allowed}")

    def violations(builder, df: pd.DataFrame, with_parent: bool) -> list[str]:
        out: list[str] = []
        base = builder(df, with_parent=with_parent)
        try:
            restricted = builder(df[allowed].copy(), with_parent=with_parent)
        except KeyError as exc:
            return [f"читает колонку вне разрешённых: {exc}"]
        if not base.equals(restricted):
            out.append("зависит от колонок вне разрешённых")
        rng = np.random.default_rng(0)
        altered = df.copy()
        for col in ("channel_or_portal", "layer", "actor_type", "label_source", "date", "doc_type",
                    "stratum_id"):
            altered[col] = rng.permutation(altered[col].to_numpy())
        if not builder(altered, with_parent=with_parent).equals(base):
            out.append("меняется при перестановке запрещённых колонок")
        names = rv.make_transformer(with_parent).fit(base).get_feature_names_out()
        bad = [n for n in names if re.search(r"channel|layer|actor|label_source|date|doc_type|stratum", n)
               and not n.startswith(("word__", "char__"))]
        if bad:
            out.append(f"имена признаков: {bad[:3]}")
        return out

    for with_parent in (True, False):
        v = violations(rv.feature_frame, joined, with_parent)
        check(not v, f"with_parent={with_parent}: нарушений нет {v}")
    ff = rv.feature_frame(joined, with_parent=True)
    check(list(ff.columns) == allowed and ff["parent_keyword_pass"].isin([0, 1]).all()
          and int(ff.loc[joined["doc_type"] == "telegram_post", "parent_keyword_pass"].sum()) == 0,
          "parent_keyword_pass: null у постов → 0, значения 0/1")
    check("parent_keyword_pass" not in rv.feature_frame(joined, with_parent=False).columns,
          "with_parent=False: колонки нет")
    matrix = rv.make_transformer(True).fit_transform(ff)
    check(matrix.shape[0] == 620 and matrix.shape[1] > 1000, f"матрица {matrix.shape}")

    def leaky(df, with_parent):
        return rv.feature_frame(df, with_parent=with_parent).assign(
            gov=(df["layer"] == "government").astype(int))

    check(bool(violations(leaky, joined, True)), "отрицательный контроль: утечка слоя ловится")

    # Абляция ключевых слов (ревью checkpoint 2, п. 7): набор "none" - только текст.
    check(set(rv.KEYWORD_SETS) == {"self+parent", "self", "none"}, f"наборы ключевых признаков: {sorted(rv.KEYWORD_SETS)}")
    none = rv.feature_frame(joined, **rv.KEYWORD_SETS["none"])
    names = rv.make_transformer(**rv.KEYWORD_SETS["none"]).fit(none).get_feature_names_out()
    check(list(none.columns) == ["text"] and all(n.startswith(("word__", "char__")) for n in names),
          f"none: только текст, признаки только word/char ({len(names)})")
    rng = np.random.default_rng(1)

    def kw_dependent(kw: str) -> bool:
        altered = joined.assign(n_keywords_self=rng.permutation(joined["n_keywords_self"].to_numpy()),
                                parent_keyword_pass=rng.permutation(joined["parent_keyword_pass"].to_numpy()))
        return not rv.feature_frame(altered, **rv.KEYWORD_SETS[kw]).equals(
            rv.feature_frame(joined, **rv.KEYWORD_SETS[kw]))

    check(not kw_dependent("none"), "none: не меняется при перестановке ключевых колонок")
    check(kw_dependent("self") and kw_dependent("self+parent"),
          "отрицательный контроль: self и self+parent от них зависят — проверка не слепа")


def r9_identity() -> None:
    print("\n[R9] run_identity: коммит и состояние дерева в каждой сводке")
    d = case_dir("r9")

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(d), *args], check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    (d / "scripts").mkdir()
    (d / "docs").mkdir()
    (d / "scripts" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (d / "docs" / "r.md").write_text("r\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    head = git("log", "-1", "--format=%H").strip()
    got = rv.run_identity(d)
    check(got == {"git_commit": head, "git_dirty": False, "dirty_paths": [], "untracked_paths": [],
                  "code_clean": True}, f"чистое дерево: коммит = git log, не грязное ({got['git_commit'][:8]})")
    (d / "docs" / "new.md").write_text("n\n", encoding="utf-8")
    got = rv.run_identity(d)
    check(not got["git_dirty"] and got["untracked_paths"] == ["docs/new.md"] and got["code_clean"],
          "неотслеживаемый документ: дерево не грязное, код чист, путь в untracked_paths")
    (d / "scripts" / "a.py").write_text("x = 2\n", encoding="utf-8")
    got = rv.run_identity(d)
    check(got["git_dirty"] and got["dirty_paths"] == ["scripts/a.py"] and not got["code_clean"],
          "изменённый скрипт: грязное, код не чист")
    git("checkout", "--", "scripts/a.py")
    (d / "scripts" / "b.py").write_text("y = 1\n", encoding="utf-8")
    got = rv.run_identity(d)
    check(not got["git_dirty"] and not got["code_clean"], "неотслеживаемый скрипт: код не чист")
    out = d / "out" / "s.json"
    rv.write_summary({"a": 1}, out)
    written = json.loads(out.read_text(encoding="utf-8"))
    check(re.fullmatch(r"[0-9a-f]{40}", written["run_identity"]["git_commit"] or "") is not None
          and written["a"] == 1, "write_summary добавляет run_identity проекта")
    rv.write_summary({"run_identity": {"git_commit": "x"}, "a": 2}, out)
    check(json.loads(out.read_text(encoding="utf-8"))["run_identity"] == {"git_commit": "x"},
          "run_identity, снятый в начале прогона, не перезаписывается")

    # Переиспользовать можно только артефакт текущего HEAD, записанный и читаемый чистым кодом.
    head = {"git_commit": "a" * 40, "code_clean": True}
    cases = {
        "тот же коммит, код чист при записи и сейчас": (head, head, True),
        "другой коммит": ({**head, "git_commit": "b" * 40}, head, False),
        "записан грязным кодом": ({**head, "code_clean": False}, head, False),
        "сейчас код грязный": (head, {**head, "code_clean": False}, False),
        "без run_identity (старый артефакт)": (None, head, False),
        "run_identity без полей": ({}, head, False),
    }
    for name, (recorded, current, expected) in cases.items():
        check(rv.artifact_is_current(recorded, current) is expected, f"artifact_is_current: {name} → {expected}")
    err = raises(rv.require_current, {**head, "git_commit": "b" * 40}, "x.json", "make x", current=head)
    check(err is not None and "StaleArtifact" in err and "make x" in err and "bbbbbbb" in err,
          f"require_current: устаревший → StaleArtifact с командой пересчёта ({err})")
    check(raises(rv.require_current, head, "x.json", "make x", current=head) is None, "require_current: текущий → тихо")


def d1_degenerate(has_v5: bool) -> None:
    print("\n[D1] Вырожденный ввод")
    check(rv.roundrobin_counts({}, 5) == {}, "round-robin: пустой пул → {}")
    check(rv.roundrobin_counts({"d1": 3}, 0) == {"d1": 0}, "k = 0 → нули")
    check(rv.roundrobin_counts({"d1": 2, "d2": 1}, 10) == {"d1": 2, "d2": 1}, "k > пула → весь пул")
    check(rv.roundrobin_counts({"d2": 5, "d1": 5, "d3": 5}, 4) == {"d1": 2, "d2": 1, "d3": 1},
          "порядок дней — сортировка, второй проход с первого дня")
    check(rv.roundrobin_counts({"d1": 1, "d2": 3}, 3) == {"d1": 1, "d2": 2}, "исчерпанный день пропускается")
    check(rv.kish_neff(pd.Series([], dtype=float)) == 0.0, "kish_neff: пусто → 0")
    check(rv.kish_neff(pd.Series([7.0])) == 1.0, "kish_neff: один вес → 1")
    check(abs(rv.kish_neff(pd.Series([1.0, 1.0, 1.0, 1.0])) - 4.0) < 1e-12, "kish_neff: равные → n")
    df = pd.DataFrame({"doc_id_v3": ["a"], "text": ["Курс тенге"], "lang_v5": ["ru"],
                       "fold": [0], "group": ["a"]})
    units = rv.expand_parallel(df)
    check(len(units) == 1 and units["half"].tolist() == [""], "expand_parallel без parallel → те же строки")
    check(rv.expand_parallel(df.iloc[0:0]).empty, "expand_parallel на пустом кадре → пусто")
    check(raises(rv.read_labelled, OUT_DIR / "missing.parquet") is not None,
          "read_labelled: файла нет → ошибка")
    labels = labels_for_checks()
    if has_v5:
        empty = rv.join_v5(labels.iloc[0:0])
        check(empty.empty and "lang_v5" in empty.columns, "join_v5 на пустой разметке → пустой кадр с колонками v5")
    check(rv.frame_r_weights(labels[labels["label_source"] == "gold"]).empty,
          "frame_r_weights без recall → пусто")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir, sink = OUT_DIR, None
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="relevance_v0_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        sink = logger.add(lambda m: None, level="DEBUG")
        print("=" * 78)
        print("Классификатор релевантности v0: данные, веса, фолды, признаки")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        labels = r1_loader()
        r2_label()
        print("\n[v5] данные не из git")
        has_v5 = ud.requires("v5", "tests/test_relevance_v0.py", "R3 R7 R8 D1(join_v5)", check)
        if has_v5:
            joined = r3_join(labels)
        incl = r4_pi(labels)
        r5_frame_g(labels, incl)
        r6_frame_r(labels)
        if has_v5:
            r7_folds(labels, joined)
            r8_features(joined)
        r9_identity()
        d1_degenerate(has_v5)
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        if sink is not None:
            logger.remove(sink)
        OUT_DIR = prev_out_dir


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_relevance_v0(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Режим скрипта: консоль в UTF-8, loguru тихий. / Скрипт режимі: UTF-8.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
