# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import csv
import hashlib
import json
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
from loguru import logger  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402
import parquet_io as pio  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
RECALL = H.ANNOTATION_DIR / "filter_rejected_sample_2026-09-10.parquet"
RECHECK_LIST = PROJECT_ROOT / "docs" / "RECHECK_LIST_v1.1_2026-09-29.md"
ORDER_DIR = H.ANNOTATION_DIR / "recheck"
ORDER_FILES = {"gold": ORDER_DIR / "recheck_v1.1_gold.csv", "recall": ORDER_DIR / "recheck_v1.1_recall.csv"}
# Позиции (0-based) копии recall-выборки, образующие тестовый список, в его порядке.
LIST_POS: tuple[int, ...] = (4, 1, 7)
LIST_META = {4: ("A", "R1"), 1: ("B", "R3 fuel"), 7: ("A", "R1, R5 parallel")}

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
    """Как в test_annotation_ui_input: логи и __main__/sys.path - на время прогона."""
    saved_main, saved_path = sys.modules.get("__main__"), list(sys.path)
    try:
        with mock.patch.object(H, "_LOG_CONFIGURED", True), mock.patch.object(H, "LOGS_DIR", log_dir):
            yield
    finally:
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        sys.path[:] = saved_path


def open_ui() -> AppTest:
    at = AppTest.from_file(str(UI_SCRIPT), default_timeout=60)
    at.run()
    return at


def state(at: AppTest, key: str):
    return at.session_state[key] if key in at.session_state else None


def page_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def has_button(at: AppTest, key: str) -> bool:
    return any(b.key == key for b in at.button)


def make_fixture(d: Path) -> tuple[Path, Path]:
    """Копия recall-выборки С метками (перепроверка идёт по размеченному) и список."""
    data = d / "recall_copy.parquet"
    shutil.copyfile(RECALL, data)
    df = pio.read_parquet(data)
    order = d / "order.csv"
    with order.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "priority", "rules"])
        for pos in LIST_POS:
            w.writerow([df.loc[pos, "doc_id"], *LIST_META[pos]])
    return data, order


def progress_of(order: Path) -> dict:
    p = order.with_suffix(".progress.json")
    return json.loads(p.read_text(encoding="utf-8"))["reviewed"] if p.exists() else {}


def u1_to_u5_list_mode() -> None:
    d = case_dir("u1")
    data, order = make_fixture(d)
    df0 = pio.read_parquet(data)
    ids = [df0.loc[p, "doc_id"] for p in LIST_POS]
    schema0 = pio.read_schema(data)
    with script_argv("--input", str(data), "--order-file", str(order)), isolated_ui(d / "logs"):
        print("\nU1. --order-file: обход списка, приоритет, правила, счётчик")
        at = open_ui()
        check(not at.exception, f"интерфейс открылся без исключения: {[e.value for e in at.exception]}")
        check(state(at, "order") == list(LIST_POS), f"порядок обхода = список: {state(at, 'order')}")
        check(state(at, "ptr") == 0, f"старт с первого документа списка: ptr={state(at, 'ptr')}")
        text = page_text(at)
        check("Приоритет A" in text and "R1" in text, "видны приоритет и правила текущего документа")
        check("Перепроверено 0 из 3" in text, "счётчик «Перепроверено 0 из 3»")
        check(has_button(at, "nav_unchanged") and not has_button(at, "nav_skip"),
              "есть «Без изменений → дальше», нет «Пропустить»")
        if not has_button(at, "nav_unchanged"):
            check(False, "U2–U5 не выполнены: режима списка нет")
            return

        print("\nU2. «Без изменений → дальше»: parquet не тронут, прогресс записан")
        before = sha256(data)
        at.button(key="nav_unchanged").click().run()
        check(sha256(data) == before, "parquet не изменился (sha256)")
        prog = progress_of(order)
        check(prog.get(ids[0], {}).get("action") == "unchanged", f"в прогрессе {ids[0]}: unchanged")
        check(state(at, "ptr") == 1, f"переход к следующему документу списка: ptr={state(at, 'ptr')}")
        check("Перепроверено 1 из 3" in page_text(at), "счётчик «Перепроверено 1 из 3»")

        print("\nU3. «Сохранить и далее» в режиме списка")
        old_sent = H.to_int_or_none(df0.loc[LIST_POS[1], "label_sentiment"])
        new_sent = -1 if old_sent != -1 else 1
        at.button(key=f"btn_w_sentiment_{new_sent}").click().run()
        if state(at, "w_topics") and "off_topic" in state(at, "w_topics"):
            at.multiselect(key="w_topics").set_value(["other"]).run()
        at.button(key="nav_save").click().run()
        df1 = pio.read_parquet(data)
        check(H.to_int_or_none(df1.loc[LIST_POS[1], "label_sentiment"]) == new_sent,
              f"строка {LIST_POS[1]}: тональность {old_sent} → {new_sent}")
        others = [i for i in range(len(df0)) if i != LIST_POS[1]]
        check(df1.loc[others].equals(df0.loc[others]), "остальные строки не изменились")
        check(pio.read_schema(data).equals(schema0, check_metadata=False), "схема Arrow не изменилась")
        check(progress_of(order).get(ids[1], {}).get("action") == "saved", f"в прогрессе {ids[1]}: saved")
        check("Перепроверено 2 из 3" in page_text(at), "счётчик «Перепроверено 2 из 3»")

        print("\nU4. «Без изменений» при изменённой форме отклоняется")
        before = sha256(data)
        cur = state(at, "w_confidence")
        at.button(key=f"btn_w_confidence_{1 if cur != 1 else 3}").click().run()
        at.button(key="nav_unchanged").click().run()
        check(state(at, "ptr") == 2, f"остались на документе: ptr={state(at, 'ptr')}")
        check(ids[2] not in progress_of(order), "в прогресс ничего не записано")
        check(sha256(data) == before, "parquet не изменился")
        check(any("Форма изменена" in e.value for e in at.error), "показана причина отказа")

        print("\nU5. Новая сессия продолжает с первого непроверенного документа")
        at2 = open_ui()
        check(state(at2, "ptr") == 2, f"новая сессия: ptr={state(at2, 'ptr')} (ожидается 2)")
        check("Перепроверено 2 из 3" in page_text(at2), "счётчик новой сессии «Перепроверено 2 из 3»")


def u6_bad_order_files() -> None:
    print("\nU6. Плохой файл списка: сообщение, ничего не записано")
    d = case_dir("u6")
    data, order = make_fixture(d)
    ids = list(pio.read_parquet(data)["doc_id"])
    # Каждый случай - со своей причиной в сообщении: одинаковое «что-то упало»
    # не доказывает, что сработала именно проверка этого случая.
    cases = {
        "чужой doc_id": ("doc_id,priority,rules\nnot_a_doc,A,R1\n", "нет в файле разметки"),
        "повтор doc_id": (f"doc_id,priority,rules\n{ids[0]},A,R1\n{ids[0]},B,R3\n", "повторяется"),
        "пустой список": ("doc_id,priority,rules\n", "пуст"),
        "нет колонки rules": (f"doc_id,priority\n{ids[0]},A\n", "нет колонок"),
    }
    for i, (name, (content, reason)) in enumerate(cases.items()):
        bad = d / f"bad_{i}.csv"
        bad.write_text(content, encoding="utf-8")
        before = sha256(data)
        with script_argv("--input", str(data), "--order-file", str(bad)), isolated_ui(d / "logs"):
            at = open_ui()
        errors = " ".join(e.value for e in at.error)
        check(reason in errors and not at.exception, f"{name}: сообщение с причиной «{reason}»")
        check(sha256(data) == before and not bad.with_suffix(".progress.json").exists(),
              f"{name}: parquet не тронут, прогресс не создан")
    with script_argv("--input", str(data), "--order-file", str(d / "missing.csv")), isolated_ui(d / "logs"):
        at = open_ui()
    errors = " ".join(e.value for e in at.error)
    check("не найден" in errors and not at.exception, "нет файла списка: сообщение с причиной «не найден»")


def u7_normal_mode_unchanged() -> None:
    print("\nU7. Отрицательный контроль: без --order-file всё как раньше")
    d = case_dir("u7")
    data, order = make_fixture(d)
    n = len(pio.read_parquet(data))
    with script_argv("--input", str(data)), isolated_ui(d / "logs"):
        at = open_ui()
    check(state(at, "order") == list(range(n)), "обход всего файла")
    check(has_button(at, "nav_skip") and not has_button(at, "nav_unchanged"),
          "«Пропустить» на месте, «Без изменений» нет")
    check(not order.with_suffix(".progress.json").exists(), "файл прогресса не создан")


def u8_order_files_match_recheck_list() -> None:
    print("\nU8. Файлы порядка = строки «in scope» списка перепроверки")
    text = RECHECK_LIST.read_text(encoding="utf-8")
    sections = {"gold": r"## Gold set: in scope \((\d+)\)(.*?)\n## ", "recall": r"## Recall sample: in scope \((\d+)\)(.*?)\n## "}
    for name, pattern in sections.items():
        m = re.search(pattern, text, re.S)
        want = [row.split("|")[5 if name == "gold" else 4].strip() for row in m.group(2).splitlines()
                if re.match(r"\| [AB] \|", row)] if m else []
        check(bool(m) and len(want) == int(m.group(1)), f"{name}: в списке {len(want)} строк in scope")
        path = ORDER_FILES[name]
        if not path.exists():
            check(False, f"{name}: файл порядка {path.name} существует")
            continue
        order = pd.read_csv(path, dtype=str)
        check(list(order["document"]) == want, f"{name}: документы и порядок совпадают со списком ({len(order)})")
        check(set(order["priority"]) <= {"A", "B"}, f"{name}: только приоритеты A и B")
        live = RECALL if name == "recall" else H.SAMPLE_PARQUET
        live_ids = set(pio.read_parquet(live, columns=["doc_id"])["doc_id"])
        check(set(order["doc_id"]) <= live_ids, f"{name}: все doc_id есть в {live.name}")


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev_out_dir, sink = OUT_DIR, None
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="ui_list_mode_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        CAPTURED.clear()
        sink = logger.add(lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
                          level="DEBUG")
        print("=" * 78)
        print("Интерфейс разметки: режим списка (--order-file)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        u1_to_u5_list_mode()
        u6_bad_order_files()
        u7_normal_mode_unchanged()
        u8_order_files_match_recheck_list()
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
def test_annotation_ui_list_mode(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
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
