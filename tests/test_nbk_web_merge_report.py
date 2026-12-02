# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

import config as cfg  # noqa: E402
import parse_nationalbank_web as nbw  # noqa: E402

# Каталог артефактов текущего прогона. Задаётся только внутри main(), там же
OUT_DIR: Path | None = None

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []
REAL_V1 = PROJECT_ROOT / "data" / "filtered" / "all_documents.parquet"


def _setup() -> int:
    """Чистый прогон: каталог артефактов, пустые списки, перехват loguru в память."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURED.clear()
    FAILURES.clear()
    return logger.add(
        lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
        level="DEBUG",
    )


def check(cond: bool, label: str) -> None:
    if not cond:
        FAILURES.append(label)
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def case_dir(name: str) -> Path:
    """Пустой каталог случая: остатки прежнего прогона в том же out_dir удаляются."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def make_rows(n: int = 3) -> list[dict]:
    """Синтетические government-релизы внутри текущего аналитического окна."""
    rows = []
    for i in range(n):
        day = f"2025-12-{10 + i:02d}"
        text = (
            "Национальный Банк сообщает: инфляция и базовая ставка "
            f"рассмотрены на заседании {day}. Курс тенге и бюджет обсуждались."
        )
        rows.append({
            "doc_id": f"govweb_test_{i}",
            "source": "gov_web_release",
            "source_id": f"nbk_web_test:{i}",
            "channel_or_portal": "nationalbank.kz",
            "actor_type": nbw.ACTOR,
            "date": f"{day}T09:00:00+00:00",
            "text": text,
            "language": "ru",
            "is_codeswitched": False,
            "matched_keywords_ru": ["инфляция", "тенге", "бюджет"],
            "matched_keywords_kz": [],
            "char_length": len(text),
            "word_count": len(text.split()),
            "raw_metadata": json.dumps({"section": "press-relizy"}, ensure_ascii=False),
            "passes_minlen": True,
            "passes_keyword": True,
            "_hash": nbw.text_hash(text),
        })
    return rows


def diags() -> tuple[dict, dict]:
    collect = {
        "pages_fetched": 3, "items_found": 3, "items_in_window": 3,
        "pages_failed": {}, "listing_empty_stops": {}, "sections_skipped": [],
        "rubric_years_missing": [], "rubric_years_empty": [],
        "pagination_markup_missing": [], "max_pages_truncated": [],
    }
    build = {
        "fetched": 3, "fetch_failed": 0, "failed_articles": [], "no_body": 0,
        "no_date": 0, "no_timestamp_fallback": 0, "out_of_window_utc": 0, "in_window": 3,
    }
    return collect, build


def make_temp_project(tmp: Path) -> Path:
    """
    Собрать во временном каталоге мини-проект: копия замороженного v1 на своём
    месте относительно корня. Отчёт печатает пути как относительные к
    """
    dst = tmp / "data" / "filtered" / "all_documents.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.write_bytes(REAL_V1.read_bytes())
    return dst


def v2_path(tmp: Path) -> Path:
    """Куда merge_and_report пишет v2 во временном проекте - единственное место этого пути."""
    return tmp / "data" / "filtered" / "all_documents_v2.parquet"


def run_merge(tmp: Path, *, do_merge: bool, rows=None) -> dict:
    """Вызвать merge_and_report в изолированном временном проекте."""
    v1_copy = make_temp_project(tmp)
    with mock.patch.multiple(
        nbw,
        OUT_V2=v2_path(tmp),
        PROJECT_ROOT=tmp,
        V1_FROZEN=v1_copy,
        OUT_RAW=tmp / "data" / "raw" / "news" / "nationalbank_web.parquet",
        OUT_REPORT=tmp / "data" / "filtered" / "gov_web_report_v2.json",
    ):
        collect, build = diags()
        return nbw.merge_and_report(
            rows if rows is not None else make_rows(),
            collect, build,
            date(2025, 12, 1), date(2026, 8, 31),
            ["press-relizy"], do_merge,
            raw_stats={}, cache_stats={},
        )


# N1. Все четыре плотности присутствуют (регрессия на NameError)
def n1_all_four_densities() -> None:
    print("\nN1. Отчёт содержит ВСЕ четыре плотности (before/after × окно)")
    tmp = case_dir("n1")
    v1_copy = make_temp_project(tmp); v1_before = sha(v1_copy)
    rep = run_merge(tmp, do_merge=True)

    d = rep["s_gov_density"]
    for win in ("analysis_window", "extended_window"):
        for side in ("before", "after"):
            ok = isinstance(d.get(win, {}).get(side), dict)
            check(ok, f"s_gov_density.{win}.{side} присутствует и заполнена")
    for win in ("analysis_window", "extended_window"):
        for side in ("before", "after"):
            blk = d[win][side]
            check(all(k in blk for k in ("total_days", "days_zero", "days_covered")),
                  f"{win}.{side} содержит total_days/days_zero/days_covered")
    check("s_gov_density_delta" in rep, "дельта плотности посчитана")
    check(sha(v1_copy) == v1_before, "замороженный v1 не изменился")


# N2. Baseline v1 считается на замороженном окне статьи
def n2_baseline_on_frozen_window() -> None:
    print("\nN2. Baseline целостности v1 — на cfg.V1_PAPER_WINDOW, не на текущем окне")
    tmp = case_dir("n2")
    rep = run_merge(tmp, do_merge=True)

    pw = rep["v1_paper_window"]
    p_start, p_end = cfg.V1_PAPER_WINDOW_DAYS
    exp_cov, exp_empty = cfg.V1_PAPER_GOV_BASELINE
    check((pw["start"], pw["end"]) == (p_start, p_end),
          f"окно контроля = окно статьи {p_start}…{p_end}")
    check(pw["total_days"] == 114, f"в окне статьи 114 дней (получено {pw['total_days']})")
    check(pw["baseline_expected"] == {"days_covered": exp_cov, "days_zero": exp_empty},
          f"эталон записан: {pw['baseline_expected']}")
    check(pw["baseline_actual"] == {"days_covered": exp_cov, "days_zero": exp_empty},
          f"эталон ВОСПРОИЗВЕДЁН на живом v1: {pw['baseline_actual']}")
    # Окно контроля не совпадает с текущим аналитическим - иначе тест бессмыслен.
    check((pw["start"], pw["end"]) != (rep["analysis_window"]["start"], rep["analysis_window"]["end"]),
          "окно контроля отличается от текущего аналитического окна")
    logs = " ".join(t for _, t in CAPTURED)
    check("Baseline v1 воспроизведён на окне статьи" in logs,
          "в логе сказано, на каком окне считался контроль")


# N3. Подделка эталона роняет прогон
def n3_baseline_actually_guards() -> None:
    print("\nN3. Контроль действительно сторожит: неверный эталон → RuntimeError")
    tmp = case_dir("n3")
    raised = None
    try:
        with mock.patch.object(cfg, "V1_PAPER_GOV_BASELINE", (999, 999)):
            run_merge(tmp, do_merge=True)
    except RuntimeError as exc:
        raised = str(exc)
    check(raised is not None, "несовпадение эталона → RuntimeError, а не тихий проход")
    check("999" in (raised or "") and "окне статьи" in (raised or ""),
          f"сообщение называет ожидание и окно: {(raised or '')[:90]}")
    check(not v2_path(tmp).exists(), "при провале контроля v2 НЕ записан")


# N4. Плотность S_gov - на текущем аналитическом окне
def n4_density_on_current_window() -> None:
    print("\nN4. Плотность S_gov считается на ТЕКУЩЕМ аналитическом окне")
    tmp = case_dir("n4")
    rep = run_merge(tmp, do_merge=True)
    aw = rep["analysis_window"]
    check((aw["start"], aw["end"]) == cfg.analysis_local_day_bounds(),
          f"окно плотности = живое аналитическое окно {aw['start']}…{aw['end']}")
    check(aw["total_days"] == cfg.analysis_window_days(),
          f"дней в окне плотности: {aw['total_days']} = {cfg.analysis_window_days()}")
    d = rep["s_gov_density"]["analysis_window"]
    check(d["before"]["total_days"] == cfg.analysis_window_days()
          and d["after"]["total_days"] == cfg.analysis_window_days(),
          "обе плотности посчитаны на том же числе дней")
    # Синтетические строки лежат в декабре - вне окна статьи, внутри текущего.
    check(d["after"]["days_covered"] >= d["before"]["days_covered"],
          "добор не уменьшил покрытие")


# N5. Без --merge v2 не пишется, проекция всё равно считается
def n5_no_merge_writes_nothing() -> None:
    print("\nN5. Без --merge файл v2 не пишется, а отчёт всё равно полон")
    tmp = case_dir("n5")
    v1_copy = make_temp_project(tmp); v1_before = sha(v1_copy)
    rep = run_merge(tmp, do_merge=False)
    check(not v2_path(tmp).exists(), "v2 НЕ создан без --merge")
    check(rep["run"]["merged"] is False, "в отчёте зафиксировано merged=False")
    d = rep["s_gov_density"]
    check(isinstance(d["analysis_window"]["after"], dict),
          "проекция «после» посчитана и без записи")
    check(sha(v1_copy) == v1_before, "v1 не тронут")


# N6. v1 не меняется ни при каком исходе
def n6_v1_never_changes() -> None:
    print("\nN6. Замороженный v1 не изменяется ни при каком исходе")
    tmp = case_dir("n6")
    v1_copy = make_temp_project(tmp)
    before = sha(v1_copy)
    real_before = sha(REAL_V1)
    run_merge(tmp, do_merge=True)
    run_merge(tmp, do_merge=False)
    try:
        run_merge(tmp, do_merge=True, rows=[])   # пустой добор
    except Exception:
        pass
    check(sha(v1_copy) == before, f"sha256 v1 неизменен ({before[:16]}…)")
    check(sha(REAL_V1) == real_before, "настоящий data/filtered/all_documents.parquet не открывался и не менялся")
    check(rep_guard_logged(), "в логе есть подтверждение неизменности v1")


def rep_guard_logged() -> bool:
    return any("v1 неизменен" in t for _, t in CAPTURED)


def main(out_dir: Path | None = None) -> None:
    """Все случаи - в out_dir (None - новый каталог mkdtemp). Провал - AssertionError,"""
    global OUT_DIR
    prev_out_dir, sink = OUT_DIR, None
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="nbk_web_merge_")))
        sink = _setup()
        print("=" * 78)
        print("NBK WEB merge_and_report — регрессия (находка 35: модуль был без тестов)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        if not REAL_V1.exists():
            # Раньше здесь был тихий return: 0 проверок из 30 - и зелёный итог.
            # Бұрын үнсіз return болатын: 0 тексеру - бірақ жасыл нәтиже.
            raise AssertionError(
                f"не найден замороженный v1 {REAL_V1} — проверки N1–N6 не выполнены")
        n1_all_four_densities()
        n2_baseline_on_frozen_window()
        n3_baseline_actually_guards()
        n4_density_on_current_window()
        n5_no_merge_writes_nothing()
        n6_v1_never_changes()

        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  ✗ {f}")
            print("=" * 78)
            raise AssertionError(f"ПРОВАЛЕНО ПРОВЕРОК: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        if sink is not None:
            logger.remove(sink)
        OUT_DIR = prev_out_dir


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_nbk_web_merge_report(tmp_path: Path) -> None:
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
