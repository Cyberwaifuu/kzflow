# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import contextlib
import hashlib
import inspect
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
from loguru import logger  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402
from _live_labelling import is_live_labelling  # noqa: E402 - тот же список, что у стража pytest
import parquet_io as pio  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
GOLD = H.SAMPLE_PARQUET
RECALL = H.ANNOTATION_DIR / "filter_rejected_sample_2026-09-10.parquet"
TS = "20260924_120000"
# Метка всех файлов теста: утечка в живые каталоги узнаётся по имени.
MARKER = "under_test"
FIXTURE_NAME = f"recall_copy_{MARKER}.parquet"
# Файлы живой сессии разметки (отдельный процесс streamlit) меняются во время
# теста законно и в сквозные сравнения не входят: шаблоны - tests/_live_labelling.py.

OUT_DIR: Path | None = None
CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schema_of(path: Path) -> list[tuple[str, str]]:
    s = pio.read_schema(path)
    return [(n, str(s.field(n).type)) for n in s.names]


def tree_state(root: Path) -> dict[str, tuple[int, int]]:
    """Файл -> (размер, mtime_ns) для всего под root, кроме файлов живой сессии разметки."""
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if not is_live_labelling(p.relative_to(PROJECT_ROOT).as_posix()) and p.is_file()
    }


def make_recall_fixture(dst_dir: Path) -> Path:
    """Recall-выборка для случаев I4/I5: одно чтение живого файла, метки сброшены."""
    table = pio.read_table(RECALL)
    df = table.to_pandas()
    for col in H.LABEL_COLS:
        df[col] = None
    out = dst_dir / FIXTURE_NAME
    pio.write_table(pa.Table.from_pandas(df, schema=table.schema, preserve_index=False), out)
    return out


@contextmanager
def script_argv(*args: str):
    """sys.argv таким, каким его делает `streamlit run annotation_ui.py -- <args>`."""
    saved = sys.argv
    sys.argv = [str(UI_SCRIPT), *args]
    try:
        yield
    finally:
        sys.argv = saved


@contextmanager
def isolated_ui(log_dir: Path):
    """Всё, что интерфейс под AppTest меняет в процессе, - на время прогона и назад."""
    saved_main, saved_path = sys.modules.get("__main__"), list(sys.path)
    try:
        with mock.patch.object(H, "_LOG_CONFIGURED", True), mock.patch.object(H, "LOGS_DIR", log_dir):
            yield
    finally:
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        sys.path[:] = saved_path


def open_ui() -> AppTest:
    """Новая сессия интерфейса (первый прогон скрипта)."""
    at = AppTest.from_file(str(UI_SCRIPT), default_timeout=60)
    at.run()
    return at


def state(at: AppTest, key: str):
    """Значение из session_state или None - чтобы сломанный интерфейс давал FAIL, а не KeyError."""
    return at.session_state[key] if key in at.session_state else None


def banner_of(at: AppTest) -> str:
    """HTML баннера файла ('' если его нет)."""
    for md in at.markdown:
        if "ЗОЛОТОЙ НАБОР" in md.value:
            return md.value
    return ""


def label_like_ui(df: pd.DataFrame, pos: int, sentiment: int, topics: list[str],
                  confidence: int) -> None:
    """Те же записи в кадр, что делает save_and_next интерфейса."""
    row = df.iloc[pos]
    df.at[pos, "label_sentiment"] = int(sentiment)
    df.at[pos, "label_topic"] = H.dump_topics(topics)
    df.at[pos, "label_confidence"] = int(confidence)
    df.at[pos, "label_actor_confirmed"] = H.normalize_assigned_actor(row["actor_type"])
    df.at[pos, "labeled_by"] = "test"
    df.at[pos, "labeled_at"] = "2026-09-24T12:00:00"
    df.at[pos, "notes"] = ""


def label_in_ui(at: AppTest, sentiment: int, topics: list[str], confidence: int) -> None:
    """Разметить текущий документ кнопками интерфейса и нажать «Сохранить и далее»."""
    at.button(key=f"btn_w_sentiment_{sentiment}").click().run()
    at.multiselect(key="w_topics").set_value(topics).run()
    at.button(key=f"btn_w_confidence_{confidence}").click().run()
    at.button(key="btn_w_actor_ok_Да").click().run()
    at.button(key="nav_save").click().run()


def i2_no_hardcoded_gold() -> None:
    print("\nI2. Путь к файлу нигде не подставляется молча")
    for fn, param in ((H.load_dataframe, "path"), (H.merge_labels_from_disk, "path"),
                      (H.atomic_save, "path"), (H.make_session_backup, "src")):
        p = inspect.signature(fn).parameters[param]
        check(p.default is inspect.Parameter.empty,
              f"{fn.__name__}({param}) — обязательный аргумент, без значения по умолчанию")

    src = UI_SCRIPT.read_text(encoding="utf-8")
    gold_refs = [ln.strip() for ln in src.splitlines() if "SAMPLE_PARQUET" in ln]
    check(len(gold_refs) == 1 and "default=H.SAMPLE_PARQUET" in gold_refs[0],
          f"в annotation_ui.py SAMPLE_PARQUET — только default для --input ({gold_refs})")
    calls = re.findall(r"H\.(load_dataframe|atomic_save|make_session_backup)\(([^)]*)\)", src)
    check(len(calls) == 3 and all("input_path" in args for _, args in calls),
          f"загрузка, запись и резерв получают путь сессии ({[c for c, _ in calls]})")


def i3_backup_path() -> None:
    print("\nI3. Куда ложится резервная копия")
    gold_dst = H.session_backup_path(GOLD, TS)
    check(gold_dst == H.BACKUPS_DIR / f"sample_before_session_{TS}.parquet",
          f"золотой набор — прежнее место и имя ({gold_dst.name})")
    # Относительный путь - от корня проекта, а не от случайного cwd (на Windows
    # os.path.relpath между дисками падает); каталог возвращается сам.
    with contextlib.chdir(PROJECT_ROOT):
        check(H.is_gold_sample(Path("data/annotation/sample_for_labeling.parquet")),
              "золотой набор узнаётся и по относительному пути")

    recall_dst = H.session_backup_path(RECALL, TS)
    check(recall_dst == H.BACKUPS_DIR / f"{RECALL.stem}_before_session_{TS}.parquet",
          f"recall-выборка — своё имя ({recall_dst.name})")
    check(not recall_dst.name.startswith("sample_before_session_"),
          "копию recall-выборки нельзя спутать с копией золотого набора")

    d = case_dir("i3")
    copy = d / GOLD.name
    shutil.copy2(GOLD, copy)
    check(not H.is_gold_sample(copy), "копия золотого набора под тем же именем — НЕ золотой набор")
    check(H.session_backup_path(copy, TS) == d / "backups" / f"{GOLD.stem}_before_session_{TS}.parquet",
          "копия файла вне data/annotation — backups/ рядом с копией")


def i4_helpers_round_trip(fixture: Path) -> None:
    print("\nI4. Helpers на временной копии recall-выборки: две метки, запись, чтение")
    d = case_dir("i4")
    work = d / fixture.name
    shutil.copy2(fixture, work)
    original = work.read_bytes()
    schema0 = schema_of(work)
    before_df = pio.read_parquet(work)

    df = H.load_dataframe(work)
    check(len(df) == 120 and H.count_labeled(df) == 0, "прочитано 120 строк, размечено 0")
    check(H.first_unlabeled_pos(df) == 0, "возобновление — с первого документа")

    backup = H.make_session_backup(TS, work)
    label_like_ui(df, 0, 0, ["off_topic"], 3)
    label_like_ui(df, 1, -1, ["inflation", "tariffs"], 2)
    df = H.atomic_save(df, work)

    check(backup == d / "backups" / f"{work.stem}_before_session_{TS}.parquet",
          f"резерв — в backups/ рядом с файлом: {backup.relative_to(d) if backup else None}")
    check(backup is not None and backup.read_bytes() == original,
          "в резерве — файл ДО записи")

    back = pio.read_parquet(work)
    check(H.count_labeled(back) == 2, "на диске размечено ровно 2")
    r0, r1 = back.iloc[0], back.iloc[1]
    check((int(r0["label_sentiment"]), r0["label_topic"], int(r0["label_confidence"]))
          == (0, '["off_topic"]', 3), "метка 1-го документа сохранилась")
    check((int(r1["label_sentiment"]), H.parse_topics(r1["label_topic"]), int(r1["label_confidence"]))
          == (-1, ["inflation", "tariffs"], 2), "метка 2-го документа сохранилась")
    check(r0["label_actor_confirmed"] == H.normalize_assigned_actor(r0["actor_type"]),
          "label_actor_confirmed записан")
    check(H.first_unlabeled_pos(H.load_dataframe(work)) == 2,
          "после перечитывания возобновление — с третьего документа")
    check(schema_of(work) == schema0, "схема Arrow (имена И типы) не изменилась")
    untouched = [c for c in before_df.columns if c not in H.LABEL_COLS]
    check(all(before_df[c].equals(back[c]) for c in untouched),
          f"колонки вне разметки идентичны ({len(untouched)} шт., вкл. sampled_reason)")


def i5_ui_on_recall_copy(fixture: Path) -> None:
    print("\nI5. Настоящий интерфейс с --input на копии recall-выборки")
    d = case_dir("i5")
    work = d / fixture.name
    shutil.copy2(fixture, work)
    original = work.read_bytes()
    schema0 = schema_of(work)
    exceptions: list[str] = []

    with script_argv("--input", str(work)):
        at = open_ui()
        exceptions += [e.value for e in at.exception]
        check(state(at, "input_path") == work.resolve(), "сессия открыла именно копию")
        banner = banner_of(at)
        check("НЕ ЗОЛОТОЙ НАБОР" in banner and work.name in banner and "#c2410c" in banner,
              "сверху оранжевый баннер «НЕ ЗОЛОТОЙ НАБОР» с именем файла")
        check("filter_recall_check" in banner, "баннер показывает sampled_reason")
        check(any(work.name in w.value for w in at.sidebar.warning),
              "в сайдбаре — предупреждение с именем файла")
        check(any("НЕ золотой набор" in msg and work.name in msg for _, msg in CAPTURED),
              "лог сессии называет файл и что это НЕ золотой набор")
        check(state(at, "ptr") == 0, "старт с первого документа (размечено 0)")
        first_ids = [str(x) for x in pio.read_parquet(work)["doc_id"].head(3)]

        label_in_ui(at, 0, ["off_topic"], 3)
        exceptions += [e.value for e in at.exception]
        check(any("Сохранено" in s.value for s in at.success), "первое сохранение подтверждено")
        label_in_ui(at, 1, ["currency", "inflation"], 2)
        exceptions += [e.value for e in at.exception]

    check(not exceptions, f"без исключений в интерфейсе ({exceptions[:1]})")
    back = pio.read_parquet(work)
    check(H.count_labeled(back) == 2, "в копии размечено ровно 2 документа")
    r0, r1 = back.iloc[0], back.iloc[1]
    check((int(r0["label_sentiment"]), r0["label_topic"], int(r0["label_confidence"]), r0["labeled_by"])
          == (0, '["off_topic"]', 3, H.DEFAULT_ANNOTATOR), "метка 1-го документа — на диске")
    check((int(r1["label_sentiment"]), H.parse_topics(r1["label_topic"]), int(r1["label_confidence"]))
          == (1, ["currency", "inflation"], 2), "метка 2-го документа — на диске")
    check(schema_of(work) == schema0, "схема Arrow копии не изменилась")

    backups = sorted((d / "backups").glob("*.parquet")) if (d / "backups").exists() else []
    check(len(backups) == 1 and backups[0].name.startswith(f"{work.stem}_before_session_"),
          f"одна копия, рядом с файлом и под его именем ({[b.name for b in backups]})")
    check(bool(backups) and backups[0].read_bytes() == original, "в копии — файл до сессии")

    with script_argv("--input", str(work)):
        at2 = open_ui()
    check(not at2.exception and state(at2, "ptr") == 2,
          "новая сессия возобновляется с третьего документа")
    check(any(f"`{first_ids[2]}`" in md.value for md in at2.markdown),
          f"и показывает именно его ({first_ids[2]})")
    check(len(list((d / "backups").glob("*.parquet"))) == 1,
          "открытие без записи новой копии не делает")


def i6_default_is_gold() -> None:
    print("\nI6. Без --input — золотой набор, синий баннер, без записи")
    d = case_dir("i6")
    fake_gold = d / GOLD.name
    shutil.copy2(GOLD, fake_gold)
    before = sha256(fake_gold)
    # Значение --input по умолчанию и is_gold_sample смотрят на подменённый путь.
    with mock.patch.object(H, "SAMPLE_PARQUET", fake_gold), script_argv():
        at = open_ui()
    check(not at.exception, "без исключений")
    check(state(at, "input_path") == fake_gold.resolve(), "по умолчанию открыт золотой набор")
    banner = banner_of(at)
    check("ЗОЛОТОЙ НАБОР" in banner and "НЕ ЗОЛОТОЙ" not in banner and "#1d4ed8" in banner,
          "баннер синий, «ЗОЛОТОЙ НАБОР», без «НЕ»")
    check(not at.sidebar.warning, "в сайдбаре нет предупреждения «НЕ золотой набор»")
    check(len(state(at, "df") if state(at, "df") is not None else []) == 500,
          "в сессии 500 документов")
    check(sha256(fake_gold) == before and not (d / "backups").exists(),
          "простое открытие ничего не записало и не скопировало")


def i7_bad_args_and_missing_file(fixture: Path) -> None:
    print("\nI7. Опечатка в аргументах и несуществующий файл")
    d = case_dir("i7")
    with script_argv("--inpt", str(fixture)):
        at = open_ui()
    check(any("Неверные аргументы" in e.value for e in at.error),
          "опечатка --inpt — сообщение об ошибке")
    check("df" not in at.session_state, "и никакой файл (в т.ч. золотой набор) не открыт")

    missing = d / "нет_такого.parquet"
    with script_argv("--input", str(missing)):
        at = open_ui()
    check(any("не найден" in e.value for e in at.error), "несуществующий файл — сообщение")
    check(not missing.exists() and not any(d.iterdir()), "ничего не создано")


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev_out = OUT_DIR
    CAPTURED.clear()
    FAILURES.clear()
    sink = logger.add(
        lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
        level="DEBUG",
    )
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="annotation_ui_input_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Интерфейс разметки: --input (recall-выборка, золотой набор не трогается)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        gold_sha = sha256(GOLD)
        annotation_before, logs_before = tree_state(H.ANNOTATION_DIR), tree_state(H.LOGS_DIR)
        fixture = make_recall_fixture(OUT_DIR)
        ui_logs = OUT_DIR / "ui_logs"

        # Упавший случай - это FAIL, а не конец прогона: сквозные проверки живых
        # файлов ниже должны выполниться всегда, особенно если что-то сломалось.
        with isolated_ui(ui_logs):
            for case, args in ((i2_no_hardcoded_gold, ()), (i3_backup_path, ()),
                               (i4_helpers_round_trip, (fixture,)), (i5_ui_on_recall_copy, (fixture,)),
                               (i6_default_is_gold, ()), (i7_bad_args_and_missing_file, (fixture,))):
                try:
                    case(*args)
                except Exception as exc:  # noqa: BLE001
                    check(False, f"{case.__name__} упал: {type(exc).__name__}: {exc}")

        print("\nСквозное: живые файлы")
        check(sha256(GOLD) == gold_sha, f"sha256 золотого набора не изменился ({gold_sha[:12]}…)")
        leaked = [p for root in (H.ANNOTATION_DIR, H.LOGS_DIR) for p in root.rglob(f"*{MARKER}*")]
        check(not leaked, f"в data/annotation/ и logs/ нет ни одного файла теста ({leaked[:3]})")
        check(tree_state(H.ANNOTATION_DIR) == annotation_before,
              "в data/annotation/ (вкл. backups/) ни один файл не появился и не изменился"
              " (кроме файлов живой сессии разметки)")
        session_logs = [p for p in H.LOGS_DIR.glob("annotation_session_*.log")
                        if MARKER in p.read_text(encoding="utf-8", errors="replace")]
        check(tree_state(H.LOGS_DIR) == logs_before and not session_logs and not ui_logs.exists(),
              "в logs/ ни один файл не появился и не изменился (журнал живой сессии — без строк теста)")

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
def test_annotation_ui_input(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()  # скрипт владеет процессом: консоль без служебных строк loguru
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
