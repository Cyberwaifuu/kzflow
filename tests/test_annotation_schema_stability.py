# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
from loguru import logger  # noqa: E402

import annotation_helpers as ah  # noqa: E402
import parquet_io as pio  # noqa: E402

# Каталог артефактов текущего прогона. Задаётся только внутри main(), там же
OUT_DIR: Path | None = None

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


def _setup() -> int:
    """Чистый прогон: каталог артефактов, пустые списки, перехват loguru в память."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURED.clear()
    FAILURES.clear()
    return logger.add(
        lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
        level="DEBUG",
    )


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    """Пустой каталог случая: остатки прежнего прогона в том же out_dir удаляются."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def schema_of(path: Path) -> list[tuple[str, str]]:
    s = pio.read_schema(path)
    return [(n, str(s.field(n).type)) for n in s.names]


def make_file(path: Path, *, labeled: bool) -> None:
    """Файл в том же виде, в каком его создаёт сэмплер и ведёт интерфейс:"""
    rows = []
    for i in range(6):
        rows.append({
            "doc_id": f"tgpost_@a:{i}",
            "actor_type": "mass",
            "language": "ru",
            "date": "2026-03-01T10:00:00+00:00",
            "text": f"текст документа номер {i}",
            "char_length": 20,
            "word_count": 4,
            "label_sentiment": (0 if labeled else None),
            "label_topic": ('["inflation"]' if labeled else None),
            "label_actor_confirmed": ("mass" if labeled else None),
            "labeled_by": ("sabina" if labeled else None),
            "labeled_at": ("2026-06-07T01:56:44" if labeled else None),
            "label_confidence": (3 if labeled else None),
            "notes": ("—" if labeled else None),
        })
    df = pd.DataFrame(rows)
    if labeled:
        for col in ("label_sentiment", "label_confidence"):
            df[col] = df[col].astype("int64")
    pio.to_parquet(df, path, index=False)


def labeling_session(path: Path, row: int, sentiment: int) -> None:
    """Штатный путь интерфейса: прочитать, проставить метку, сохранить."""
    df = ah.load_dataframe(path)
    df.loc[row, "label_sentiment"] = sentiment
    df.loc[row, "labeled_by"] = "sabina"
    df.loc[row, "labeled_at"] = "2026-09-04T12:00:00"
    ah.atomic_save(df, path)


def e1_e2_session_keeps_schema() -> None:
    print("\nE1/E2. Сессия разметки не меняет схему Arrow (находка 36)")
    path = case_dir("e1") / "labeled.parquet"
    make_file(path, labeled=True)
    before = schema_of(path)
    before_df = pio.read_parquet(path)
    str_cols = [n for n, t in before if t == "large_string"]
    check(len(str_cols) >= 7, f"в исходном файле {len(str_cols)} колонок large_string")

    labeling_session(path, row=2, sentiment=-1)
    after = schema_of(path)
    after_df = pio.read_parquet(path)

    check(before == after, "схема ПОБАЙТОВО та же до и после сессии разметки")
    if before != after:
        for (n1, t1), (n2, t2) in zip(before, after):
            if t1 != t2:
                print(f"       дрейф: {n1}: {t1} -> {t2}")
    check(len(after_df) == len(before_df), "число строк не изменилось")
    check(int(after_df.loc[2, "label_sentiment"]) == -1, "новая метка записана")
    check(after_df.loc[2, "labeled_at"] == "2026-09-04T12:00:00", "labeled_at обновлён")
    numeric_labels = ("label_sentiment", "label_confidence")
    changed = ("label_sentiment", "labeled_by", "labeled_at")
    untouched = [c for c in before_df.columns if c not in changed]
    check(all(before_df[c].equals(after_df[c])
              for c in untouched if c not in numeric_labels),
          "все не затронутые разметкой колонки идентичны")
    check(all(before_df[c].tolist() == after_df[c].tolist()
              for c in numeric_labels if c not in changed),
          "числовые метки идентичны по значениям")
    before_types = dict(before)
    after_types = dict(after)
    check(before_types["label_confidence"] == after_types["label_confidence"] == "int64",
          "и их тип Arrow остался int64 (меняются только pandas-метаданные)")
    check(before_df.loc[0, "labeled_at"] == after_df.loc[0, "labeled_at"],
          "чужие метки не тронуты")


def e3_repeated_sessions() -> None:
    print("\nE3. Десять сессий подряд — медленного дрейфа нет")
    path = case_dir("e3") / "repeat.parquet"
    make_file(path, labeled=True)
    schema0 = schema_of(path)
    drift_at = None
    for k in range(10):
        labeling_session(path, row=k % 6, sentiment=(k % 3) - 1)
        if schema_of(path) != schema0 and drift_at is None:
            drift_at = k + 1
    check(drift_at is None,
          "схема не изменилась ни на одной из 10 сессий"
          + ("" if drift_at is None else f" — дрейф на сессии {drift_at}"))
    check(len(pio.read_parquet(path)) == 6, "строки на месте после 10 сессий")


def e4_new_column() -> None:
    print("\nE4. Добавление колонки не двигает типы прежних")
    path = case_dir("e4") / "newcol.parquet"
    make_file(path, labeled=True)
    before = dict(schema_of(path))

    df = pio.read_parquet(path)
    df.insert(1, "doc_id_v3", df["doc_id"].astype(df["doc_id"].dtype))
    ah.atomic_save(df, path)

    after = dict(schema_of(path))
    check("doc_id_v3" in after, "новая колонка появилась")
    check(after.get("doc_id_v3") == after.get("doc_id"),
          f"её тип выведен так же, как у doc_id ({after.get('doc_id_v3')})")
    check(all(after[c] == t for c, t in before.items()),
          "типы всех прежних колонок не изменились")


def e5_null_typed_prior() -> None:
    print("\nE5. Прежний файл с пустыми метками (тип null) не блокирует запись")
    path = case_dir("e5") / "unlabeled.parquet"
    make_file(path, labeled=False)
    before = dict(schema_of(path))
    check(before["label_sentiment"] == "null",
          f"в неразмеченном файле label_sentiment имеет тип {before['label_sentiment']}")

    labeling_session(path, row=0, sentiment=1)
    after = dict(schema_of(path))
    back = pio.read_parquet(path)
    check(after["label_sentiment"] != "null",
          f"после первой метки тип стал {after['label_sentiment']}, а не остался null")
    check(int(back.loc[0, "label_sentiment"]) == 1, "первая метка записана")
    check(after["doc_id"] == before["doc_id"], "строковые колонки при этом не дрейфнули")


def e6_no_prior_file() -> None:
    print("\nE6. Файла ещё нет — запись проходит")
    path = case_dir("e6") / "brand_new.parquet"
    df = pd.DataFrame([{"doc_id": "tgpost_@a:1", "label_sentiment": None, "notes": None}])
    ah.atomic_save(df, path)
    check(path.exists() and len(pio.read_parquet(path)) == 1, "файл создан")


def e7_incompatible_prior_falls_back() -> None:
    print("\nE7. Несовместимая прежняя схема — откат на вывод типов, но вслух")
    path = case_dir("e7") / "incompatible.parquet"
    pio.to_parquet(pd.DataFrame([{"doc_id": "a", "value": 1}]), path, index=False)
    mark = len(CAPTURED)
    # Та же колонка стала текстовой - прежний int64 не подойдёт.
    ah.atomic_save(pd.DataFrame([{"doc_id": "a", "value": "теперь строка"}]), path)
    back = pio.read_parquet(path)
    check(str(back.loc[0, "value"]) == "теперь строка", "запись всё равно выполнена")
    check(any(lvl == "WARNING" and "не подошла" in t for lvl, t in CAPTURED[mark:]),
          "о невозможности сохранить прежнюю схему сказано WARNING")


# Схема колонок разметки золотого набора,
GOLD_LABEL_TYPES = {
    "label_sentiment": "int64", "label_topic": "large_string",
    "label_actor_confirmed": "large_string", "labeled_by": "large_string",
    "labeled_at": "large_string", "label_confidence": "int64", "notes": "large_string",
}


def e8_new_file_gets_gold_label_schema() -> None:
    print()
    print("E8. Новый файл разметки (метки типа null) после первой метки = схема золотого набора")
    path = case_dir("e8") / "wave2.parquet"
    make_file(path, labeled=False)
    before = dict(schema_of(path))
    labeling_session(path, row=0, sentiment=1)
    after = dict(schema_of(path))
    got = {c: after[c] for c in GOLD_LABEL_TYPES}
    check(got == GOLD_LABEL_TYPES, f"типы колонок разметки = золотой набор: {got}")
    others = {c: t for c, t in after.items() if c not in GOLD_LABEL_TYPES}
    check(others == {c: t for c, t in before.items() if c not in GOLD_LABEL_TYPES},
          "остальные колонки — побайтно прежние типы")
    check(int(pio.read_parquet(path).loc[0, "label_sentiment"]) == 1, "метка записана")

    fresh = case_dir("e8b") / "brand_new.parquet"
    ah.atomic_save(pd.DataFrame([{"doc_id": "a", **{c: None for c in GOLD_LABEL_TYPES}}]), fresh)
    got_new = {c: dict(schema_of(fresh))[c] for c in GOLD_LABEL_TYPES}
    check(got_new == GOLD_LABEL_TYPES, f"файла не было — всё равно схема золотого набора: {got_new}")


def e9_existing_nonnull_types_untouched() -> None:
    print()
    print("E9. Контроль: уже записанный тип (напр. string у recall-выборки) не переписывается")
    path = case_dir("e9") / "recall_like.parquet"
    make_file(path, labeled=True)
    table = pio.read_table(path)
    text_labels = [c for c, t in GOLD_LABEL_TYPES.items() if t == "large_string"]
    schema = pa.schema([pa.field(f.name, pa.string()) if f.name in text_labels else f
                        for f in table.schema])
    pio.write_table(table.cast(schema), path)
    before = schema_of(path)
    labeling_session(path, row=1, sentiment=-1)
    check(schema_of(path) == before, "схема файла со string-метками не изменилась")


def e10_canonical_types_match_gold_file() -> None:
    print()
    print("E10. LABEL_ARROW_TYPES совпадает со схемой золотого набора на диске")
    gold = pio.read_schema(PROJECT_ROOT / "data" / "annotation" / "sample_for_labeling.parquet")
    on_disk = {c: str(gold.field(c).type) for c in gold.names if c in ah.LABEL_COLS}
    in_code = {c: str(t) for c, t in ah.LABEL_ARROW_TYPES.items()}
    check(set(in_code) == set(ah.LABEL_COLS), f"типы заданы ровно для LABEL_COLS: {sorted(in_code)}")
    check(in_code == on_disk, f"код и файл совпадают: код {in_code} / файл {on_disk}")


def main(out_dir: Path | None = None) -> None:
    """Все случаи - в out_dir (None - новый каталог mkdtemp). Провал - AssertionError."""
    global OUT_DIR
    prev_out_dir, sink = OUT_DIR, None
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="annotation_schema_")))
        sink = _setup()
        print("=" * 78)
        print("Регрессия находки 36 (дрейф схемы Arrow при сохранении разметки)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)

        e1_e2_session_keeps_schema()
        e3_repeated_sessions()
        e4_new_column()
        e5_null_typed_prior()
        e6_no_prior_file()
        e7_incompatible_prior_falls_back()
        e8_new_file_gets_gold_label_schema()
        e9_existing_nonnull_types_untouched()
        e10_canonical_types_match_gold_file()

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


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_annotation_schema_stability(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Режим скрипта: процесс принадлежит тесту. Консоль - в UTF-8: в cp1251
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
