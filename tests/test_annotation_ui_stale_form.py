# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import csv
import hashlib
import json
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
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402
import parquet_io as pio  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
RECALL = H.ANNOTATION_DIR / "filter_rejected_sample_2026-09-10.parquet"
FORM_KEYS = ("w_sentiment", "w_confidence", "w_actor_ok", "w_actor_fix")
MUTANTS = [  # (имя, якорь, замена, случай, который должен поймать)
    ("снята сверка w_form_doc", "    if form_doc != on_screen:", "    if False:", "S1"),
    ("снята проверка отрисовки", '    if st.session_state.get("form_ready_doc") != on_screen:', "    if False:", "S2"),
]
OUT_DIR: Path | None = None
FAILURES: list[str] = []
QUIET = False          # прогон мутанта: проверки не печатаются (режим скрипта считает строки [FAIL])


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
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
def ui_env(data: Path, order: Path, log_dir: Path):
    saved_argv, saved_main, saved_path = sys.argv, sys.modules.get("__main__"), list(sys.path)
    sys.argv = [str(UI_SCRIPT), "--input", str(data), "--order-file", str(order)]
    try:
        with mock.patch.object(H, "_LOG_CONFIGURED", True), mock.patch.object(H, "LOGS_DIR", log_dir):
            yield
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        sys.path[:] = saved_path


def open_ui(script: Path) -> AppTest:
    at = AppTest.from_file(str(script), default_timeout=60)
    at.run()
    return at


def state(at: AppTest, key: str):
    return at.session_state[key] if key in at.session_state else None


def labels(df: pd.DataFrame, pos: int) -> tuple:
    return (H.to_int_or_none(df.loc[pos, "label_sentiment"]), tuple(sorted(H.parse_topics(df.loc[pos, "label_topic"]))),
            H.to_int_or_none(df.loc[pos, "label_confidence"]))


def make_fixture(d: Path) -> tuple[Path, Path, int, int]:
    """Копия выборки отказов и список из двух документов A, B с разными метками (первая такая пара)."""
    data = d / "recall_copy.parquet"
    shutil.copyfile(RECALL, data)
    df = pio.read_parquet(data)
    a = 0
    b = next(i for i in range(1, len(df)) if labels(df, i) != labels(df, a))
    order = d / "order.csv"
    with order.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "priority", "rules"])
        w.writerow([df.loc[a, "doc_id"], "x", "A"])
        w.writerow([df.loc[b, "doc_id"], "x", "B"])
    return data, order, a, b


def progress_of(order: Path) -> dict:
    p = order.with_suffix(".progress.json")
    return json.loads(p.read_text(encoding="utf-8"))["reviewed"] if p.exists() else {}


def stale_form_of(at: AppTest, model: dict, doc_id: str) -> None:
    """Браузер присылает форму, отрисованную для документа doc_id (значения model)."""
    for k in FORM_KEYS:
        at.session_state[k] = model[k]
    at.multiselect(key="w_topics").set_value(list(model["w_topics"] or []))
    try:
        at.text_input(key="w_form_doc").set_value(doc_id)
    except (KeyError, IndexError):
        pass                                   # форма не несёт doc_id (код до 2026-10-20)


def s1_stale_save(script: Path, d: Path) -> bool:
    data, order, a, b = make_fixture(d)
    df0 = pio.read_parquet(data)
    a_id, b_id = str(df0.loc[a, "doc_id"]), str(df0.loc[b, "doc_id"])
    ok = True
    with ui_env(data, order, d / "logs"):
        at = open_ui(script)
        a_model = {k: state(at, k) for k in (*FORM_KEYS, "w_topics")}
        at.button(key="nav_save").click().run()
        ok &= state(at, "ptr") == 1
        stale_form_of(at, a_model, a_id)
        at.button(key="nav_save").click().run()
        df1 = pio.read_parquet(data)
        kept = labels(df1, b) == labels(df0, b)
        ok &= kept
        check(kept, f"S1 форма A при B на экране: метки B на диске не изменились ({labels(df0, b)} → {labels(df1, b)})")
        refused = b_id not in progress_of(order) and any("НЕ СОХРАНЕНО" in e.value for e in at.error)
        ok &= refused
        check(refused, "S1 сохранение отклонено: B не отмечен в прогрессе, показана причина")
        refilled = state(at, "w_form_doc") == b_id and tuple(sorted(state(at, "w_topics") or [])) == labels(df0, b)[1]
        ok &= refilled
        check(refilled, "S1 после отказа форма заново заполнена значениями B (w_form_doc = B)")
        at.button(key="nav_save").click().run()
        df2 = pio.read_parquet(data)
        saved = progress_of(order).get(b_id, {}).get("action") == "saved" and labels(df2, b) == labels(df0, b)
        ok &= saved
        check(saved, "S1 следующий обычный щелчок сохраняет B с его метками")
    return ok


def s2_not_rendered(script: Path, d: Path) -> bool:
    data, order, a, _b = make_fixture(d)
    a_id = str(pio.read_parquet(data).loc[a, "doc_id"])
    ok = True
    with ui_env(data, order, d / "logs"):
        at = open_ui(script)
        before = sha256(data)
        at.session_state["form_ready_doc"] = "документ, чья форма ещё на экране"
        at.button(key="nav_save").click().run()
        refused = sha256(data) == before and a_id not in progress_of(order) and state(at, "ptr") == 0
        ok &= refused
        check(refused, "S2 форма нового документа не отрисована: сохранение отклонено, файл не тронут")
        at.button(key="nav_save").click().run()
        later = progress_of(order).get(a_id, {}).get("action") == "saved"
        ok &= later
        check(later, "S2 после отрисовки формы сохранение проходит")
    return ok


def s3_unchanged(script: Path, d: Path) -> bool:
    data, order, a, _b = make_fixture(d)
    a_id = str(pio.read_parquet(data).loc[a, "doc_id"])
    with ui_env(data, order, d / "logs"):
        at = open_ui(script)
        try:
            at.text_input(key="w_form_doc").set_value("другой документ")
        except (KeyError, IndexError):
            at.session_state["form_ready_doc"] = "другой документ"
        at.button(key="nav_unchanged").click().run()
        refused = a_id not in progress_of(order) and state(at, "ptr") == 0
        check(refused, "S3 «Без изменений» с формой другого документа: отклонено, прогресс не записан")
    return refused


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR, FAILURES, QUIET
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="ui_stale_form_"))
    FAILURES.clear()
    print("=" * 78)
    print("annotation_ui: сохранение только для формы документа на экране")
    print("=" * 78)
    print("\n[S] настоящий интерфейс")
    s1_stale_save(UI_SCRIPT, case_dir("s1"))
    s2_not_rendered(UI_SCRIPT, case_dir("s2"))
    s3_unchanged(UI_SCRIPT, case_dir("s3"))
    print("\n[N] мутанты интерфейса")
    src = UI_SCRIPT.read_text(encoding="utf-8")
    for name, anchor, repl, case in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        d = case_dir(f"mut_{case}")
        mut = d / "annotation_ui_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        saved_failures, FAILURES, QUIET = FAILURES, [], True
        run_dir = d / "run"
        run_dir.mkdir()
        try:
            caught = not (s1_stale_save if case == "S1" else s2_not_rendered)(mut, run_dir)
        finally:
            FAILURES, QUIET = saved_failures, False
        check(caught, f"мутант «{name}» пойман случаем {case}")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_annotation_ui_stale_form(tmp_path: Path) -> None:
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
