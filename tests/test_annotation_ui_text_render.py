from __future__ import annotations

import html
import re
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
# Две суммы в долларах в одной строке - формула в st.markdown; плюс разметка
# Markdown и HTML, которые тоже должны остаться текстом.
TEXT = (
    "Экспорт составил $521 млн. Примерно столько же — $500 млн.\n"
    "Вторая строка: *не курсив* и _не курсив_\n"
    "***\n"
    "<b>не тег</b> & a<b\n"
    "# не заголовок"
)
PROBE = "$521"

OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def make_fixture(dst: Path) -> Path:
    """Выборка из одного документа с «опасным» текстом. / Бір құжаттан тұратын таңдама."""
    row = {
        "doc_id": "render_test_1", "actor_type": "mass", "language": "ru",
        "date": "2026-03-01T10:00:00+00:00", "channel_or_portal": "@test",
        "text": TEXT, "char_length": len(TEXT), "word_count": len(TEXT.split()),
        "stratum_id": "mass_ru",
    }
    row.update({col: None for col in H.LABEL_COLS})
    path = dst / "render_fixture.parquet"
    pio.to_parquet(pd.DataFrame([row]), path, index=False)
    return path


@contextmanager
def isolated_ui(input_path: Path, log_dir: Path):
    """argv как у `streamlit run ... -- --input`, лог - во временный каталог; всё возвращается."""
    saved_argv, saved_main, saved_path = sys.argv, sys.modules.get("__main__"), list(sys.path)
    sys.argv = [str(UI_SCRIPT), "--input", str(input_path)]
    try:
        with mock.patch.object(H, "_LOG_CONFIGURED", True), mock.patch.object(H, "LOGS_DIR", log_dir):
            yield
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        sys.path[:] = saved_path


def run_cases(fixture: Path) -> None:
    with isolated_ui(fixture, OUT_DIR / "ui_logs"):
        at = AppTest.from_file(str(UI_SCRIPT), default_timeout=60)
        at.run()

    print("\nR1. Интерфейс открылся на выборке")
    check(not at.exception and not at.error,
          f"без исключений и ошибок ({[e.value for e in at.error][:1]})")

    print("\nR2. Текст документа не идёт через Markdown")
    in_markdown = [m.value for m in at.markdown if PROBE in m.value]
    check(not in_markdown, f"ни один st.markdown не содержит текст документа ({len(in_markdown)} найдено)")

    print("\nR3. Текст — ровно один HTML-элемент, дословно")
    blocks = [e.proto.body for e in at.get("html") if PROBE in e.proto.body]
    check(len(blocks) == 1, f"ровно один HTML-элемент с текстом (найдено {len(blocks)})")
    body = blocks[0] if blocks else ""
    inner = re.fullmatch(r"<div[^>]*>(.*)</div>", body, flags=re.DOTALL)
    shown = html.unescape(inner.group(1)) if inner else None
    check(shown == TEXT, "после снятия экранирования текст совпадает с исходным побайтно")

    print("\nR4. Переводы строк сохраняются")
    check("white-space:pre-wrap" in body.replace(" ", ""), "стиль white-space: pre-wrap")
    check(shown is not None and shown.count("\n") == TEXT.count("\n") == 4, "все 4 перевода строки на месте")

    print("\nR5. HTML внутри текста экранирован")
    check("<b>не тег</b>" not in body and "&lt;b&gt;не тег&lt;/b&gt;" in body,
          "«<b>» показан как текст, а не как тег")


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev_out = OUT_DIR
    FAILURES.clear()
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="ui_text_render_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Интерфейс разметки: текст документа показывается дословно")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            run_cases(make_fixture(OUT_DIR))
        except Exception as exc:  # noqa: BLE001
            check(False, f"прогон упал: {type(exc).__name__}: {exc}")
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out


def test_annotation_ui_text_render(tmp_path: Path) -> None:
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
