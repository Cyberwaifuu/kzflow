# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from loguru import logger  # noqa: E402

import config as cfg  # noqa: E402
import parse_telegram as pt  # noqa: E402

WINDOW_START = datetime(2025, 12, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)

OUT_DIR = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else Path(tempfile.mkdtemp(prefix="allclear_regr_"))
)

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


def _setup() -> None:
    """Перенастроить глобальное состояние под этот тест (см. соседние тест-модули)."""
    cfg.COLLECTION_START = WINDOW_START
    cfg.COLLECTION_END = WINDOW_END
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURED.clear()
    FAILURES.clear()
    logger.remove()
    logger.add(
        lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
        level="DEBUG",
    )


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def show(mark: int) -> None:
    for level, message in CAPTURED[mark:]:
        if level in ("SUCCESS", "WARNING"):
            print(f"    [{level:<7}] {message}")


def mk(handle: str, reason: str, oldest=None, gap=None, posts: int = 10) -> dict:
    """Карточка обхода с заданным исходом. / Берілген нәтижесі бар аралау картасы."""
    report = pt.new_walk_report(handle, "mass", post_limit=20000, comment_limit=200)
    report["stop_reason"] = reason
    report["posts_collected"] = posts
    report["oldest_date_reached"] = oldest
    report["days_not_covered"] = gap
    return report


def main() -> None:
    _setup()
    print("=" * 78)
    print("РЕГРЕССИЯ: ложный «all-clear» в сводке прогона")
    print("=" * 78)

    # R1
    print("\nR1. reached_start + channel_exhausted (73 дн. не покрыто)")
    mark = len(CAPTURED)
    pt.summarize_truncation(
        [
            mk("@full", "reached_start", datetime(2025, 11, 30, tzinfo=timezone.utc), 0, 200),
            mk("@young", "channel_exhausted", datetime(2026, 2, 12, tzinfo=timezone.utc), 73, 40),
        ],
        out_path=OUT_DIR / "r1.json",
    )
    show(mark)
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ ложного «УСЕЧЕНИЯ НЕТ»",
    )
    check(
        any(lvl == "WARNING" and "ПОЛНОТА НЕ ПОДТВЕРЖДЕНА" in m for lvl, m in CAPTURED[mark:]),
        "есть WARNING «ПОЛНОТА НЕ ПОДТВЕРЖДЕНА»",
    )
    payload = json.loads((OUT_DIR / "r1.json").read_text(encoding="utf-8"))
    check(payload["all_channels_reached_window_start"] is False,
          "JSON: all_channels_reached_window_start=False")
    check(payload["channels_not_reaching_window_start"] == 1,
          "JSON: не дошли до начала окна — 1")
    check(payload["any_truncation"] is False,
          "JSON: any_truncation=False (лимит и правда ни при чём)")

    # R2
    print("\nR2. Карточка осталась в not_started (обход прерван извне)")
    mark = len(CAPTURED)
    pt.summarize_truncation(
        [mk("@full", "reached_start", None, 0), mk("@killed", "not_started")],
        out_path=OUT_DIR / "r2.json",
    )
    show(mark)
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ ложного all-clear",
    )
    check(any("ОБХОД НЕ ЗАВЕРШЁН" in m for _, m in CAPTURED[mark:]),
          "названо «ОБХОД НЕ ЗАВЕРШЁН»")

    # R3
    print("\nR3. Все каналы дошли до начала окна — all-clear должен остаться")
    mark = len(CAPTURED)
    pt.summarize_truncation(
        [mk("@a", "reached_start"), mk("@b", "reached_start")],
        out_path=OUT_DIR / "r3.json",
    )
    show(mark)
    check(
        any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "«УСЕЧЕНИЯ НЕТ» на месте",
    )
    check(
        json.loads((OUT_DIR / "r3.json").read_text(encoding="utf-8"))["all_channels_reached_window_start"] is True,
        "JSON: all_channels_reached_window_start=True",
    )

    # R4
    print("\nR4. Все дошли до начала окна, но ветка комментариев упёрлась в лимит")
    capped = mk("@chatty", "reached_start")
    capped["comments_truncated"] = True
    capped["posts_with_comment_cap_hit"] = 7
    mark = len(CAPTURED)
    pt.summarize_truncation([capped], out_path=OUT_DIR / "r4.json")
    show(mark)
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ all-clear при обрезанных ветках",
    )
    check(
        json.loads((OUT_DIR / "r4.json").read_text(encoding="utf-8"))["any_truncation"] is True,
        "JSON: any_truncation=True",
    )

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  ✗ {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("РЕГРЕССИЯ ЗАКРЫТА — ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_summary_all_clear() -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main()


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
