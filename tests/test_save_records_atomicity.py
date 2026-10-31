# -*- coding: utf-8 -*-
from __future__ import annotations

import os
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

import utils as u  # noqa: E402
import parquet_io as pio  # noqa: E402

# Каталог артефактов текущего прогона. Задаётся только внутри main(), там же
OUT_DIR: Path | None = None

COLS = ["id", "text", "date"]

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


# Инфраструктура теста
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


def mark() -> int:
    return len(CAPTURED)


def since(m: int) -> list[tuple[str, str]]:
    return CAPTURED[m:]


def recs(*ids: int, tag: str = "v1") -> list[dict]:
    return [{"id": i, "text": f"{tag}-текст-{i}", "date": "2026-03-01"} for i in ids]


def case_dir(name: str) -> Path:
    """Пустой каталог случая. Остатки прежнего прогона в том же out_dir (карантины,"""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def strays(d: Path) -> list[Path]:
    """Осиротевшие temp-файлы в каталоге. / Каталогтағы қалдық temp файлдар."""
    return [p for p in d.iterdir() if p.name.endswith(".tmp")]


def sidecars(d: Path, kind: str) -> list[Path]:
    return sorted(p for p in d.iterdir() if f".{kind}_" in p.name)


# A1: обычная дозапись
def a1_append_preserves_history() -> None:
    print("\nA1  обычная дозапись сохраняет старые строки")
    d = case_dir("a1")
    path = d / "chan_posts.parquet"

    u.save_records(recs(1, 2, 3), path, COLS)
    df = u.save_records(recs(3, 4, tag="v2"), path, COLS)

    on_disk = pio.read_parquet(path)
    check(sorted(on_disk["id"].tolist()) == [1, 2, 3, 4], "на диске 4 строки (1,2,3,4)")
    check(len(df) == 4, "возвращённый DataFrame — 4 строки")
    row3 = on_disk.loc[on_disk["id"] == 3, "text"].iloc[0]
    check(row3 == "v2-текст-3", 'keep="last": id=3 перезаписан свежей версией')
    check(not strays(d), "temp-файлов не осталось")
    check(not sidecars(d, "corrupt"), "карантина не создано")

    # Пустой список по-прежнему создаёт/сохраняет файл (канал без комментариев).
    empty_path = d / "chan_comments.parquet"
    u.save_records([], empty_path, COLS)
    check(empty_path.exists() and len(pio.read_parquet(empty_path)) == 0,
          "пустой список создаёт файл с 0 строк")


# A2: битый существующий файл уходит в карантин
def a2_corrupt_is_quarantined_not_lost() -> None:
    print("\nA2  битый существующий файл откладывается, а не затирается")
    d = case_dir("a2")
    path = d / "chan_posts.parquet"

    u.save_records(recs(1, 2, 3), path, COLS)
    good = path.read_bytes()
    # Обрываем файл посередине - ровно то, что оставлял старый неатомарный write.
    broken = good[: int(len(good) * 0.6)]
    path.write_bytes(broken)

    m = mark()
    df = u.save_records(recs(10, 11, tag="v2"), path, COLS)

    q = sidecars(d, "corrupt")
    check(len(q) == 1, "создан ровно один файл карантина")
    if q:
        check(q[0].read_bytes() == broken, "БАЙТЫ старого файла целы в карантине")
        check(q[0].name.startswith("chan_posts.parquet.corrupt_"),
              "имя карантина — <name>.corrupt_<timestamp>")
    errs = [msg for lvl, msg in since(m) if lvl == "ERROR"]
    check(bool(errs), "сбой чтения залогирован на уровне ERROR")
    check(any(str(path) in e and (q and q[0].name in e) for e in errs),
          "в ERROR названы ОБА пути (исходный и карантин)")
    check(not any(lvl == "WARNING" for lvl, _ in since(m)),
          "это больше не WARNING")

    on_disk = pio.read_parquet(path)
    check(sorted(on_disk["id"].tolist()) == [10, 11], "новые записи записаны на место")
    check(len(df) == 2, "в непрочитанный файл слияния НЕ было")
    check(not strays(d), "temp-файлов не осталось")


# A3: прерывание посреди записи
def a3_interrupt_keeps_original() -> None:
    print("\nA3  прерывание посреди записи не портит исходный файл")
    d = case_dir("a3")
    path = d / "chan_posts.parquet"
    u.save_records(recs(1, 2, 3), path, COLS)
    before = path.read_bytes()

    def killed_mid_write(self, where, *args, **kwargs):
        """Пишем огрызок и «получаем kill» - как обрыв процесса на середине."""
        Path(where).write_bytes(b"PAR1\x00\x00oborvannaya-zapis")
        raise KeyboardInterrupt("процесс убит посреди записи")

    # patch.object возвращает настоящий DataFrame.to_parquet при выходе из with -
    # и на KeyboardInterrupt тоже, до того как его поймает except ниже.
    try:
        with mock.patch.object(pd.DataFrame, "to_parquet", killed_mid_write):
            u.save_records(recs(4, 5), path, COLS)
    except KeyboardInterrupt:
        interrupted = True
    else:
        interrupted = False

    check(interrupted, "KeyboardInterrupt пробрасывается наружу")
    check(path.read_bytes() == before, "целевой файл побайтово НЕ изменился")
    check(sorted(pio.read_parquet(path)["id"].tolist()) == [1, 2, 3],
          "история канала (1,2,3) на месте")
    check(not strays(d), "оборванный temp удалён (BaseException-очистка)")

    # Тот же сценарий, но убийство ровно на os.replace.
    # u.os - это модуль os: подмена действует на весь процесс, пока открыт with.
    def killed_at_swap(src, dst, *args, **kwargs):
        raise KeyboardInterrupt("процесс убит на подмене")

    try:
        with mock.patch.object(u.os, "replace", killed_at_swap):
            u.save_records(recs(6, 7), path, COLS)
    except KeyboardInterrupt:
        interrupted_swap = True
    else:
        interrupted_swap = False

    check(interrupted_swap, "прерывание на os.replace пробрасывается")
    check(path.read_bytes() == before, "после обрыва на подмене цель не изменилась")
    check(not strays(d), "temp после обрыва на подмене удалён")


# A4: сверка числа строк
def a4_rowcount_verification() -> None:
    print("\nA4  сверка числа строк ловит расхождение")
    d = case_dir("a4")
    path = d / "chan_posts.parquet"
    u.save_records(recs(1, 2, 3), path, COLS)
    before = path.read_bytes()

    real_rowcount = u._rowcount_on_disk

    # (1) Расхождение до подмены: цель обязана остаться нетронутой, temp - сохранён.
    m = mark()
    try:
        with mock.patch.object(u, "_rowcount_on_disk",
                               lambda p, c: real_rowcount(p, c) - 1):
            u.save_records(recs(4, 5), path, COLS)
    except RuntimeError:
        raised_pre = True
    else:
        raised_pre = False

    check(raised_pre, "расхождение до подмены → RuntimeError")
    check(any(lvl == "ERROR" and "ПРОВЕРКА ЗАПИСИ НЕ ПРОШЛА" in msg
              for lvl, msg in since(m)), "залогировано ERROR о непройденной проверке")
    check(path.read_bytes() == before, "целевой файл НЕ тронут")
    kept = strays(d)
    check(len(kept) == 1, "temp-файл СОХРАНЁН как улика")
    check(any(kept and kept[0].name in msg for lvl, msg in since(m) if lvl == "ERROR"),
          "путь сохранённого temp назван в ERROR")
    for p in kept:  # прибираем, чтобы не мешал следующему подсчёту
        p.unlink()

    # (2) Расхождение после os.replace: врём только на проверке цели.
    state = {"calls": 0}

    def lying_after_swap(p, c):
        state["calls"] += 1
        n = real_rowcount(p, c)
        return n if state["calls"] == 1 else n + 7   # 1-й вызов - temp, 2-й - цель

    m = mark()
    try:
        with mock.patch.object(u, "_rowcount_on_disk", lying_after_swap):
            u.save_records(recs(4, 5), path, COLS)
    except RuntimeError:
        raised_post = True
    else:
        raised_post = False

    check(raised_post, "расхождение после os.replace → RuntimeError")
    check(any(lvl == "ERROR" and "ПРОВЕРКА ПОСЛЕ ЗАПИСИ НЕ ПРОШЛА" in msg
              for lvl, msg in since(m)), "залогировано ERROR о проверке после записи")
    unver = sidecars(d, "unverified")
    check(len(unver) == 1, "записанные байты сохранены рядом (.unverified_)")
    check(not strays(d), "temp после подмены не остался (он и есть цель)")


# A5: load_existing_ids на битом файле
def a5_load_existing_ids_is_loud() -> None:
    print("\nA5  load_existing_ids: сбой чтения — ERROR, не WARNING")
    d = case_dir("a5")
    path = d / "chan_posts.parquet"
    u.save_records(recs(1, 2, 3), path, COLS)
    good = path.read_bytes()

    check(u.load_existing_ids(path) == {1, 2, 3}, "исправный файл читается")
    check(u.load_existing_ids(d / "нет-такого.parquet") == set(),
          "отсутствующий файл — пустое множество без шума")

    path.write_bytes(good[: int(len(good) * 0.5)])
    m = mark()
    ids = u.load_existing_ids(path)

    check(ids == set(), "битый файл → пустое множество (сбор не падает)")
    errs = [msg for lvl, msg in since(m) if lvl == "ERROR"]
    check(bool(errs), "уровень ERROR (раньше был WARNING)")
    check(any("ИДЕМПОТЕНТНОСТЬ" in e.upper() for e in errs),
          "в сообщении сказано, что идемпотентность нарушена")
    check(any(str(path) in e for e in errs), "назван полный путь файла")
    check(path.read_bytes() == good[: int(len(good) * 0.5)],
          "load_existing_ids сам файл не трогает")


# A6: карантин не удался -> не писать ничего
def a6_failed_quarantine_writes_nothing() -> None:
    print("\nA6  не удалось отложить битый файл → не пишем вообще")
    d = case_dir("a6")
    path = d / "chan_posts.parquet"
    u.save_records(recs(1, 2, 3), path, COLS)
    broken = path.read_bytes()[:80]
    path.write_bytes(broken)

    real_replace = os.replace

    def replace_refusing_quarantine(src, dst, *args, **kwargs):
        if ".corrupt_" in str(dst):          # файл занят другим процессом и т.п.
            raise OSError(13, "Permission denied")
        return real_replace(src, dst, *args, **kwargs)

    m = mark()
    try:
        with mock.patch.object(u.os, "replace", replace_refusing_quarantine):
            u.save_records(recs(9,), path, COLS)
    except RuntimeError:
        raised = True
    else:
        raised = False

    check(raised, "невозможность карантина → RuntimeError, а не тихая запись")
    check(path.read_bytes() == broken, "старые байты остались на исходном месте")
    check(any(lvl == "ERROR" and "НИЧЕГО НЕ ЗАПИСАНО" in msg for lvl, msg in since(m)),
          "ERROR прямо говорит, что запись не выполнялась")
    check(not strays(d), "temp-файлов не осталось")


def main(out_dir: Path | None = None) -> None:
    """Все случаи - в out_dir (None - новый каталог mkdtemp). Провал - AssertionError."""
    global OUT_DIR
    prev_out_dir, sink = OUT_DIR, None
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="save_records_regr_")))
        sink = _setup()
        print("=" * 78)
        print("Регрессия находки 4 (utils.save_records / load_existing_ids)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)

        a1_append_preserves_history()
        a2_corrupt_is_quarantined_not_lost()
        a3_interrupt_keeps_original()
        a4_rowcount_verification()
        a5_load_existing_ids_is_loud()
        a6_failed_quarantine_writes_nothing()

        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  ✗ {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        if sink is not None:
            logger.remove(sink)
        OUT_DIR = prev_out_dir


def test_save_records_atomicity(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Режим скрипта: процесс принадлежит тесту.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()  # ни файла, ни консоли - только перехват main() в память
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
