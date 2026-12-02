# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import contextlib
import hashlib
import inspect
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

import build_annotation_sample as bas  # noqa: E402
import filter_and_annotate as fa  # noqa: E402
import parquet_io as pio  # noqa: E402

# Каталог артефактов текущего прогона: его задаёт только main() и возвращает
# прежнее значение в finally. None вне прогона.
OUT_DIR: Path | None = None

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []

# --input и --output обязательны (D4, D5); там, где проверяется другой флаг,
# оба задаются явно.
REQ_INPUT = ["--input", "corpus.parquet"]
REQ_ARGS = [*REQ_INPUT, "--output", "out.parquet"]

POST_COLS = ["id", "channel", "date", "text", "actor_type", "views", "forwards", "replies_count"]
COMMENT_COLS = ["id", "parent_post_id", "channel", "date", "text", "actor_type", "user_hash"]


def _capture(message) -> None:
    CAPTURED.append((message.record["level"].name, message.record["message"]))


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def mark() -> int:
    return len(CAPTURED)


def since(m: int) -> list[tuple[str, str]]:
    return CAPTURED[m:]


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


# D1. Детерминированный doc_id
def build_corpus_input(d: Path) -> Path:
    src = d / "raw"
    src.mkdir(parents=True, exist_ok=True)
    posts = [
        {"id": 100, "channel": "@alpha", "date": f"2026-03-{k:02d}T09:00:00+00:00",
         "text": f"Инфляция и тарифы: обзор номер {k} по экономике региона",
         "actor_type": "government", "views": 1, "forwards": 0, "replies_count": 1}
        for k in range(1, 10)
    ]
    # Пост и комментарий с одинаковым числовым id в одном канале: без префикса,
    # кодирующего source, их doc_id совпали бы.
    posts.append({"id": 777, "channel": "@alpha", "date": "2026-03-11T09:00:00+00:00",
                  "text": "Курс тенге и цены на бензин обсудили сегодня подробно",
                  "actor_type": "government", "views": 1, "forwards": 0, "replies_count": 1})
    pio.to_parquet(pd.DataFrame(posts, columns=POST_COLS), src / "alpha_posts.parquet", index=False)
    pio.to_parquet(pd.DataFrame(
        [{"id": 777, "parent_post_id": 100, "channel": "@alpha",
          "date": "2026-03-12T09:00:00+00:00",
          "text": "Согласен, налоги и тарифы растут быстрее зарплаты",
          "actor_type": "mass", "user_hash": "h1"}],
        columns=COMMENT_COLS,
    ), src / "alpha_comments.parquet", index=False)
    return src


def d1_deterministic_doc_id() -> None:
    print("\nD1. doc_id детерминирован и не сталкивается (находка 2)")
    check(fa.make_doc_id("telegram_post", "@a:1") == fa.make_doc_id("telegram_post", "@a:1"),
          "одна и та же пара (source, source_id) даёт один и тот же id")
    check(fa.make_doc_id("telegram_post", "@a:100") != fa.make_doc_id("telegram_comment", "@a:100"),
          "пост и комментарий с одинаковым числовым id не сталкиваются")
    check(fa.make_doc_id("telegram_post", "@zakonkz:15836") == "tgpost_@zakonkz:15836",
          "формат читаем и повторяет nbweb_<id>: tgpost_@zakonkz:15836")
    check(fa.make_doc_id("telegram_comment", "@q:9") == "tgcomment_@q:9",
          "и для комментариев: tgcomment_@q:9")

    d = case_dir("d1")
    src = build_corpus_input(d)
    first = fa.run(input_dir=src, output=d / "run1" / "c.parquet", argv=["t"])
    second = fa.run(input_dir=src, output=d / "run2" / "c.parquet", argv=["t"])
    a = pio.read_parquet(d / "run1" / "c.parquet")
    b = pio.read_parquet(d / "run2" / "c.parquet")

    check(len(a) > 0 and len(a) == len(b), f"оба прогона дали по {len(a)} документов")
    check(list(a["doc_id"]) == list(b["doc_id"]),
          "ПОВТОРНЫЙ ПРОГОН ДАЛ ТЕ ЖЕ doc_id (раньше uuid4 менял их полностью)")
    check(first["run_identity"]["run_id"] != second["run_identity"]["run_id"],
          "при этом run_id у прогонов разный — меняется прогон, а не ключ соединения")
    check(a["doc_id"].is_unique, "doc_id уникальны")
    check(not a["doc_id"].astype(str).str.match(r"^[0-9a-f-]{36}$").any(),
          "ни один id больше не выглядит как uuid4")

    ids = set(a["doc_id"])
    check("tgpost_@alpha:777" in ids and "tgcomment_@alpha:777" in ids,
          "пост 777 и комментарий 777 сосуществуют как разные документы")
    # id обратим: из него читается источник и платформенный id.
    row = a[a["doc_id"] == "tgpost_@alpha:777"].iloc[0]
    check(row["source"] == "telegram_post" and row["source_id"] == "@alpha:777",
          "id обратим в (source, source_id)")


# D2. Сэмплер не затирает готовую разметку
def labeled_frame(n_labeled: int, n_total: int = 5) -> pd.DataFrame:
    rows = []
    for i in range(n_total):
        rows.append({
            "doc_id": f"tgpost_@a:{i}",
            "text": "текст",
            "label_sentiment": (1 if i < n_labeled else None),
            "labeled_by": ("sabina" if i < n_labeled else None),
        })
    return pd.DataFrame(rows)


def d2_sampler_refuses_to_clobber_labels() -> None:
    print("\nD2. Сэмплер не пишет поверх готовой разметки (находка 3)")
    d = case_dir("d2")

    fresh = d / "not_there_yet.parquet"
    ok = True
    try:
        bas.check_output_safe(fresh, force=False)
    except bas.AnnotationOverwriteError:
        ok = False
    check(ok, "несуществующий путь — записывать можно")

    labeled = d / "labeled.parquet"
    pio.to_parquet(labeled_frame(5, 5), labeled, index=False)
    before = labeled.read_bytes()
    raised = None
    try:
        bas.check_output_safe(labeled, force=False)
    except bas.AnnotationOverwriteError as exc:
        raised = str(exc)
    check(raised is not None, "файл с разметкой → AnnotationOverwriteError")
    check(raised is not None and "5 из 5" in raised, "сообщение называет, сколько меток потеряется")
    check(raised is not None and "--force" in raised and "--output" in raised,
          "сообщение показывает оба выхода: другой путь или --force")
    check(labeled.read_bytes() == before, "файл не тронут")

    # Частичная разметка тоже защищена.
    partial = d / "partial.parquet"
    pio.to_parquet(labeled_frame(1, 5), partial, index=False)
    raised2 = None
    try:
        bas.check_output_safe(partial, force=False)
    except bas.AnnotationOverwriteError as exc:
        raised2 = str(exc)
    check(raised2 is not None and "1 из 5" in raised2, "одна-единственная метка тоже защищает файл")

    # Пустой (неразмеченный) файл перезаписывается, но громко.
    empty = d / "empty_labels.parquet"
    pio.to_parquet(labeled_frame(0, 5), empty, index=False)
    m = mark()
    ok2 = True
    try:
        bas.check_output_safe(empty, force=False)
    except bas.AnnotationOverwriteError:
        ok2 = False
    check(ok2, "файл без единой метки перезаписывается")
    check(any(lvl == "WARNING" for lvl, _ in since(m)), "но об этом говорится вслух")

    # Чужой формат - отказ, а не молчаливая перезапись.
    alien = d / "alien.parquet"
    pio.to_parquet(pd.DataFrame([{"a": 1}]), alien, index=False)
    raised3 = None
    try:
        bas.check_output_safe(alien, force=False)
    except bas.AnnotationOverwriteError as exc:
        raised3 = str(exc)
    check(raised3 is not None and "label_sentiment" in raised3,
          "файл без колонки label_sentiment — отказ")

    # Нечитаемый файл - отказ (нельзя доказать, что разметки нет).
    broken = d / "broken.parquet"
    broken.write_bytes(b"not a parquet")
    raised4 = None
    try:
        bas.check_output_safe(broken, force=False)
    except bas.AnnotationOverwriteError as exc:
        raised4 = str(exc)
    check(raised4 is not None, "нечитаемый файл — отказ, а не перезапись вслепую")

    # --force разрешает, но громко.
    m = mark()
    ok3 = True
    try:
        bas.check_output_safe(labeled, force=True)
    except bas.AnnotationOverwriteError:
        ok3 = False
    check(ok3, "--force снимает запрет")
    check(any(lvl == "WARNING" and "--force" in t for lvl, t in since(m)),
          "и это отмечено WARNING")

    check(bas.parse_args(REQ_ARGS).force is False, "--force по умолчанию выключен")
    check(bas.parse_args([*REQ_ARGS, "--force"]).force is True, "--force парсится")

    # Живой файл разметки проекта защищён (только чтение, ничего не пишем).
    live = bas.DEFAULT_OUT_PARQUET
    if live.exists():
        raised5 = None
        try:
            bas.check_output_safe(live, force=False)
        except bas.AnnotationOverwriteError as exc:
            raised5 = str(exc)
        check(raised5 is not None and "500" in raised5,
              "реальный sample_for_labeling.parquet (500 меток) защищён")
    else:
        check(True, "реального файла разметки нет — проверять нечего")


def d2b_backup_before_write() -> None:
    print("\nD2b. Перед перезаписью делается резервная копия (находка 3)")
    d = case_dir("d2b")
    calls: list[Path] = []

    def stub_backup(timestamp: str, src: Path = None):
        # Заглушка вместо настоящей: считает вызовы и кладёт копию прямо в каталог
        # случая, где её ищет проверка ниже (настоящая положила бы в d/backups/).
        calls.append(None if src is None else Path(src))
        if src is None or not Path(src).exists():
            return None
        dst = d / f"backup_{timestamp}_{Path(src).name}"
        shutil.copy2(src, dst)
        return dst

    target = d / "labeled.parquet"
    pio.to_parquet(labeled_frame(3, 5), target, index=False)
    original = target.read_bytes()

    # Подмены живут ровно на время run() и снимаются на любом пути.
    # Алмастырулар тек run() кезінде ғана тұрады.
    with mock.patch.multiple(
        bas,
        make_session_backup=stub_backup,
        load_eligible=lambda p, **k: (pd.DataFrame({"x": [1]}), {"stub": True}),
        build_sample=lambda e, t, s: (
            pd.DataFrame([{"doc_id": "tgpost_@a:1", "label_sentiment": None}]), {"strata": []},
        ),
        build_report=lambda *a, **k: {"stub": True},
    ):
        bas.run(target_size=1, seed=1, output=target, input_path=d / "in.parquet", force=True)

    check(len(calls) == 1 and calls[0] == target,
          "make_session_backup вызван ровно один раз и именно для целевого файла")
    saved = list(d.glob("backup_*"))
    check(len(saved) == 1, "резервная копия создана")
    check(bool(saved) and saved[0].read_bytes() == original,
          "в копии — ПРЕЖНЕЕ содержимое файла (снята ДО записи)")
    check(target.read_bytes() != original, "а сам файл после этого перезаписан")


# D3. --input и отсутствие мутации глобалов
def d3_input_and_no_globals() -> None:
    print("\nD3. Сэмплер умеет --input и не мутирует глобалы (находка 32)")
    # Значения по умолчанию у --input больше нет - это проверяет D4.
    custom = bas.FILTERED_DIR / "all_documents_v3.parquet"
    check(bas.parse_args(["--input", str(custom), "--output", "out.parquet"]).input_path == custom,
          "--input принимает актуальный корпус (v3)")
    check(bas.parse_args([*REQ_INPUT, "--output", "x.parquet"]).output == Path("x.parquet"),
          "--output по-прежнему работает")

    src = (PROJECT_ROOT / "scripts" / "build_annotation_sample.py").read_text(encoding="utf-8")
    # Смотрим только на код: в комментариях старое поведение упоминается нарочно.
    code = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    check(not any("global OUT_PARQUET" in ln for ln in code),
          "в run() больше нет мутации global OUT_PARQUET")
    check(not any("load_eligible(IN_PARQUET)" in ln for ln in code),
          "вход больше не зашит в run() как модульная константа")
    check("load_eligible(input_path, day_basis=day_basis)" in src, "run() читает корпус по переданному пути")

    check(bas.derive_report_path(bas.DEFAULT_OUT_PARQUET) == bas.DEFAULT_OUT_REPORT,
          "для пути по умолчанию имя отчёта историческое (sampling_report.json)")
    other = bas.ANNOTATION_DIR / "sample_v3.parquet"
    check(bas.derive_report_path(other).name == "sample_v3_sampling_report.json",
          "для своего --output отчёт кладётся рядом и не затирает чужой")

    before = (bas.IN_PARQUET, bas.OUT_PARQUET, bas.OUT_REPORT)
    d = case_dir("d3")
    with mock.patch.multiple(
        bas,
        load_eligible=lambda p, **k: (pd.DataFrame({"x": [1]}), {}),
        build_sample=lambda e, t, s: (pd.DataFrame([{"doc_id": "d", "label_sentiment": None}]), {}),
        build_report=lambda *a, **k: {},
        make_session_backup=lambda ts, src=None: None,
    ):
        bas.run(target_size=1, seed=1, output=d / "out.parquet", input_path=d / "in.parquet")
    check((bas.IN_PARQUET, bas.OUT_PARQUET, bas.OUT_REPORT) == before,
          "после прогона модульные константы не изменились")


# D4. --input обязателен (2026-09-30): без него CLI молча рисовал из v1
def _parse_failure(argv: list[str]) -> tuple[object, str]:
    """(код SystemExit, stderr) разбора; (None, stderr) - если разбор прошёл."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            bas.parse_args(argv)
    except SystemExit as exc:
        return exc.code, err.getvalue()
    return None, err.getvalue()


def _error_text(err: str) -> str:
    """Только текст ошибки argparse: строка usage перечисляет все флаги,
    и проверка «сообщение называет --input» проходила бы по ней."""
    return err.split("error:", 1)[1] if "error:" in err else ""


def d4_input_required() -> None:
    print("\nD4. --input обязателен: без него сэмплер молча рисовал из замороженного v1")
    # --output задан везде, где возможно: отказ должен идти именно от --input.
    for label, argv in (("без аргументов", []),
                        ("только --output", ["--output", "x.parquet"]),
                        ("пустой --input", ["--input", "", "--output", "x.parquet"])):
        code, err = _parse_failure(argv)
        check(code == 2, f"{label}: отказ с кодом 2 (получено {code})")
        msg = _error_text(err)
        check("--input" in msg and "обязател" in msg,
              f"{label}: сообщение называет --input и говорит, что он обязателен")
        check("Traceback" not in err, f"{label}: сообщение, а не трассировка")

    _, err = _parse_failure([])
    # Литералы - свои, не из модуля (правило 1): так воспроизводится набор 2026.
    check("data/filtered/all_documents.parquet" in err and "--day-basis utc" in err
          and "--seed 42" in err,
          "сообщение подсказывает, как воспроизвести золотой набор 2026")
    try:
        err.encode("cp1251")
        cp1251_ok = True
    except UnicodeEncodeError:
        cp1251_ok = False
    check(bool(err) and cp1251_ok, "сообщение печатается в консоли cp1251 (находка 34 не повторяется)")

    # main(): отказ до любой работы - run() не вызван, каталог логов не создан.
    # logger подменён: main() снимает все обработчики loguru, в том числе захват теста.
    d = case_dir("d4")
    calls: list[dict] = []

    def rec_run(**kw):
        calls.append(kw)
        return {}

    logs = d / "logs"
    with mock.patch.multiple(bas, run=rec_run, LOGS_DIR=logs, logger=mock.MagicMock()):
        code = None
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                bas.main([])
        except SystemExit as exc:
            code = exc.code
        check(code == 2, f"main() без --input: выход с кодом 2 (получено {code})")
        check(not calls, "run() не вызван — корпус не читался")
        check(not logs.exists(), "каталог логов не создан: отказ до любой работы")

        corpus = d / "corpus_v4.parquet"
        rc = bas.main(["--input", str(corpus), "--output", str(d / "out.parquet")])
        check(rc == 0 and len(calls) == 1 and calls[0].get("input_path") == corpus,
              "с --input run() получает ровно этот путь")


# D5. --output обязателен; у run() нет входа по умолчанию (2026-09-30)
def d5_output_required_and_run_input_keyword() -> None:
    print("\nD5. --output обязателен (живой файл разметки — не значение по умолчанию); "
          "run() без input_path не работает")
    for label, argv in (("только --input", REQ_INPUT),
                        ("пустой --output", [*REQ_INPUT, "--output", ""])):
        code, err = _parse_failure(argv)
        check(code == 2, f"{label}: отказ с кодом 2 (получено {code})")
        msg = _error_text(err)
        check("--output" in msg and "обязател" in msg and "--input обязател" not in msg,
              f"{label}: сообщение называет --output и говорит, что он обязателен")
        check("Traceback" not in err, f"{label}: сообщение, а не трассировка")

    _, err = _parse_failure(REQ_INPUT)
    # Литерал свой (правило 1): имя живого файла разметки проекта.
    check("sample_for_labeling.parquet" in err,
          "сообщение предупреждает, что живой файл разметки больше не цель по умолчанию")
    try:
        err.encode("cp1251")
        cp1251_ok = True
    except UnicodeEncodeError:
        cp1251_ok = False
    check(bool(err) and cp1251_ok, "сообщение печатается в консоли cp1251")

    # main(): отказ до любой работы (logger подменён - см. D4).
    d = case_dir("d5")
    calls: list[dict] = []

    def rec_run(**kw):
        calls.append(kw)
        return {}

    logs = d / "logs"
    with mock.patch.multiple(bas, run=rec_run, LOGS_DIR=logs, logger=mock.MagicMock()):
        code = None
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                bas.main(["--input", str(d / "corpus.parquet")])
        except SystemExit as exc:
            code = exc.code
    check(code == 2, f"main() без --output: выход с кодом 2 (получено {code})")
    check(not calls, "run() не вызван — ни чтения, ни записи")
    check(not logs.exists(), "каталог логов не создан: отказ до любой работы")

    # run(): input_path - обязательный keyword-only, без значения по умолчанию.
    param = inspect.signature(bas.run).parameters["input_path"]
    check(param.kind is inspect.Parameter.KEYWORD_ONLY, f"input_path — keyword-only ({param.kind.name})")
    check(param.default is inspect.Parameter.empty,
          f"у input_path нет значения по умолчанию (сейчас: {param.default!r})")

    reads: list[Path] = []
    out = d / "run_out.parquet"

    def rec_load(p, **k):
        reads.append(Path(p))
        return pd.DataFrame({"x": [1]}), {}

    with mock.patch.multiple(
        bas,
        load_eligible=rec_load,
        build_sample=lambda e, t, s: (pd.DataFrame([{"doc_id": "d", "label_sentiment": None}]), {}),
        build_report=lambda *a, **k: {},
        make_session_backup=lambda ts, src=None: None,
    ):
        raised = None
        try:
            bas.run(target_size=1, seed=1, output=out)
        except TypeError as exc:
            raised = exc
    check(raised is not None and "input_path" in str(raised),
          f"run() без input_path — TypeError с именем аргумента ({raised})")
    check(not reads, f"корпус не читался (прочитано: {[p.name for p in reads]})")
    check(not out.exists(), "выборка не записана")


# Доля mixed, output_file отчёта, окно по местному дню
MIXED_CAP_SPEC = 0.20   # спецификация автора: mixed - не больше 20 % квоты актёра


def synthetic_corpus(path: Path, per_cell: int = 60) -> Path:
    """Корпус, где mixed в изобилии у каждого актёра (как в v4). / mixed көп корпус."""
    rows, n = [], 0
    for actor in ("mass", "blogger", "government"):
        for lang in ("ru", "kz", "mixed"):
            for i in range(per_cell):
                n += 1
                rows.append({
                    "doc_id": f"doc_{n}", "date": f"2026-03-{1 + i % 28:02d}T10:00:00+00:00",
                    "text": " ".join(["инфляция"] * 12), "word_count": 12, "char_length": 107,
                    "actor_type": actor, "language": lang, "is_codeswitched": lang == "mixed",
                    "channel_or_portal": f"@{actor}_{i % 10}",
                })
    pio.to_parquet(pd.DataFrame(rows), path, index=False)
    return path


def s1_mixed_is_capped() -> None:
    print()
    print("S1. mixed ограничен долей квоты, а не берётся целиком (строка 5)")
    cap = int(MIXED_CAP_SPEC * 275)
    take = bas.allocate_language_targets(275, {"mixed": 396, "kz": 3037, "ru": 31505})
    check(take["mixed"] <= cap, f"квота mass 275, mixed в наличии 396: взято {take['mixed']} (≤ {cap})")
    check(sum(take.values()) == 275, f"квота заполнена целиком: {sum(take.values())}")
    scarce = bas.allocate_language_targets(275, {"mixed": 10, "kz": 3037, "ru": 31505})
    check(scarce["mixed"] == 10, f"редкий mixed (10) по-прежнему берётся весь: {scarce['mixed']}")
    check(sum(bas.allocate_language_targets(0, {}).values()) == 0, "квота 0 — пустой набор")

    d = case_dir("s1")
    elig, _ = bas.load_eligible(synthetic_corpus(d / "corpus.parquet"))
    sample, meta = bas.build_sample(elig, 100, 42)
    for actor, quota in meta["actor_quotas"].items():
        got = int(((sample["actor_type"] == actor) & (sample["language"] == "mixed")).sum())
        limit = int(MIXED_CAP_SPEC * quota)
        check(got <= limit, f"выборка 100: {actor} — mixed {got} из квоты {quota} (≤ {limit})")
    check(len(sample) == 100, f"размер выборки сохранён: {len(sample)}")


def s2_report_names_real_output() -> None:
    print()
    print("S2. Отчёт называет настоящий --output, а не золотой набор (строка 6)")
    d = case_dir("s2")
    corpus = synthetic_corpus(d / "corpus.parquet")
    out = d / "wave2.parquet"
    gold_sha = hashlib.sha256(bas.DEFAULT_OUT_PARQUET.read_bytes()).hexdigest()
    bas.run(target_size=100, seed=42, output=out, input_path=corpus)
    report_path = bas.derive_report_path(out)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    check(report["output_file"] == str(out), f"output_file = {report['output_file']}")
    check(report["output_file"] != str(bas.DEFAULT_OUT_PARQUET), "в отчёте не путь золотого набора")
    check(hashlib.sha256(bas.DEFAULT_OUT_PARQUET.read_bytes()).hexdigest() == gold_sha,
          "золотой набор не тронут")
    check(report.get("mixed_max_share") == MIXED_CAP_SPEC and report.get("seed") == 42,
          f"рядом с seed записан mixed_max_share: {report.get('mixed_max_share')}")
    check(report.get("day_basis") == "local", f"записан day_basis: {report.get('day_basis')}")


def s3_window_by_local_day() -> None:
    print()
    print("S3. Окно сэмплера — по календарному дню Астаны, как в сборке корпуса (строка 33)")
    d = case_dir("s3")
    dates = {
        "in_start": "2025-11-30T19:30:00+00:00",   # 01.12 00:30 Астаны - В окне
        "out_start": "2025-11-30T18:30:00+00:00",  # 30.11 23:30 Астаны - вне
        "in_end": "2026-08-31T18:00:00+00:00",     # 31.08 23:00 Астаны - в окне
        "out_end": "2026-08-31T20:00:00+00:00",    # 01.09 01:00 Астаны - вне
        "bad_date": "не дата",
    }
    rows = [{"doc_id": k, "date": v, "text": " ".join(["тенге"] * 12), "word_count": 12,
             "char_length": 71, "actor_type": "mass", "language": "ru", "is_codeswitched": False,
             "channel_or_portal": "@x"} for k, v in dates.items()]
    src = d / "edges.parquet"
    pio.to_parquet(pd.DataFrame(rows), src, index=False)
    elig, diag = bas.load_eligible(src)
    got = set(elig["doc_id"])
    check(got == {"in_start", "in_end"}, f"в окне ровно два края по местному дню: {sorted(got)}")
    check(diag["dropped_out_of_window"] == 2, f"вне окна ровно два края: {diag['dropped_out_of_window']}")
    check(diag.get("dropped_unparseable_date") == 1,
          f"непарсимая дата посчитана отдельно: {diag.get('dropped_unparseable_date')}")


def s4_day_basis() -> None:
    print()
    print("S4. --day-basis: local по умолчанию; utc воспроизводит золотой набор 2026 года")
    check(bas.parse_args(REQ_ARGS).day_basis == "local", "по умолчанию --day-basis local")
    check(bas.parse_args([*REQ_ARGS, "--day-basis", "utc"]).day_basis == "utc",
          "--day-basis utc принимается")
    v1 = bas.FILTERED_DIR / "all_documents.parquet"
    gold = set(pio.read_parquet(bas.DEFAULT_OUT_PARQUET, columns=["doc_id"])["doc_id"])
    overlap = {}
    for basis in ("utc", "local"):
        elig, _ = bas.load_eligible(v1, day_basis=basis)
        sample, _ = bas.build_sample(elig, 500, 42)
        overlap[basis] = len(set(sample["doc_id"]) & gold)
    check(overlap["utc"] == 500, f"v1 + seed 42 + utc = золотой набор: {overlap['utc']}/500")
    # Отрицательный контроль: основание дня действительно меняет выборку, иначе
    # проверка выше не отличала бы utc от local.
    check(overlap["local"] < 500, f"с local выборка другая: {overlap['local']}/500")


def main(out_dir: Path | None = None) -> None:
    """Все случаи в out_dir (None - новый временный каталог). Состояние процесса"""
    global OUT_DIR
    prev_out = OUT_DIR
    CAPTURED.clear()
    FAILURES.clear()
    sink = logger.add(_capture, level="DEBUG")
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="docid_sampler_fixes_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Регрессия находок 2, 3, 32 (аудит 2026-09-04)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)

        d1_deterministic_doc_id()
        d2_sampler_refuses_to_clobber_labels()
        d2b_backup_before_write()
        d3_input_and_no_globals()
        d4_input_required()
        d5_output_required_and_run_input_keyword()
        s1_mixed_is_capped()
        s2_report_names_real_output()
        s3_window_by_local_day()
        s4_day_basis()

        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        logger.remove(sink)
        OUT_DIR = prev_out


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_docid_and_sampler_fixes(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты в tmp_path. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Скрипт владеет процессом: консоль в utf-8 (PYTHONIOENCODING не нужен) и без
    # стандартного sink'а loguru - записи лога в консоль не идут, как и прежде.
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
