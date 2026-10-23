# -*- coding: utf-8 -*-
from __future__ import annotations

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
import pyarrow.parquet as pq  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
# Клавиши сокращённой формы, переписанные вручную (без Enter: его держит save_hotkey_js).
REDUCED_KEYS_LITERAL = {"1": "btn_w_sentiment_1", "2": "btn_w_sentiment_0", "3": "btn_w_sentiment_-1",
                        "e": "btn_w_relevance_economic", "o": "btn_w_relevance_off_topic",
                        "0": "btn_w_relevance_off_topic"}
ABSENT_PREFIXES = ("btn_w_confidence_", "btn_preset_", "btn_w_cs_")
MUTANTS = (
    ("relevance_check", 'problems.append("выберите РЕЛЕВАНТНОСТЬ (экономика / off_topic)")', "pass"),
    ("off_topic_zero", "        st.session_state.w_sentiment = 0\n", "        pass\n"),
)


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


@contextmanager
def ui(path: Path, log_dir: Path, script: Path = UI_SCRIPT):
    """sys.argv как у `streamlit run annotation_ui.py -- --input <path>`; логи - во временный каталог."""
    saved_argv, saved_main, saved_path = sys.argv, sys.modules.get("__main__"), list(sys.path)
    sys.argv = [str(script), "--input", str(path)]
    try:
        with mock.patch.object(H, "_LOG_CONFIGURED", True), mock.patch.object(H, "LOGS_DIR", log_dir):
            at = AppTest.from_file(str(script), default_timeout=60)
            at.run()
            yield at
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        sys.path[:] = saved_path


def keys(at: AppTest) -> set[str]:
    return {b.key for b in at.button if b.key}


def press(at: AppTest, key: str) -> bool:
    if key not in keys(at):
        return False
    at.button(key=key).click().run()
    return True


def go(at: AppTest, pos: int) -> None:
    at.session_state["ptr"] = pos
    at.run()


def page_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def injected_map(at: AppTest) -> dict[str, str]:
    for el in at.get("iframe"):
        m = re.search(r"const map = (\{.*?\});", str(getattr(el.proto, "srcdoc", "")))
        if m:
            return json.loads(m.group(1))
    return {}


def make_reduced(d: Path) -> Path:
    """Файл сокращённой формы: 4 позиции (посты и комментарии) с настоящей схемой agreement_v13."""
    import agreement_v13 as ag
    key = pd.DataFrame({"item_id": [f"AG-{i:03d}" for i in range(1, 5)],
                        "doc_id": ["tgpost_@a:1", "tgcomment_@a:2", "tgpost_@a:3", "tgcomment_@a:4"],
                        "order": range(4)})
    rows = pd.DataFrame({"doc_id": key["doc_id"], "text": [f"Цены и тенге, текст {i}" for i in range(4)],
                         "date": "2026-03-14T20:30:00+00:00", "word_count": 5,
                         "source": ["telegram_post", "telegram_comment"] * 2})
    path = d / "agreement_v13_for_labeling.parquet"
    ag.write_labelling(ag.build_labelling(key, rows), path)
    return path


def disk_row(path: Path, pos: int) -> dict:
    r = pd.read_parquet(path).loc[pos]
    return {c: (None if H.is_missing(r[c]) else r[c]) for c in
            ("label_relevance", "label_sentiment", "label_topic", "label_confidence", "label_codeswitching",
             "labeled_at")}


def scenario(d: Path, script: Path = UI_SCRIPT) -> dict[str, bool]:
    """R2-R4 на одном файле; тот же сценарий - на мутантах N1."""
    r: dict[str, bool] = {}
    path = make_reduced(d)
    with ui(path, d / "logs", script) as at:
        # R4: без релевантности - отказ.
        before = path.read_bytes()
        press(at, "btn_w_sentiment_0")
        press(at, "nav_save")
        r["no_relevance_refused"] = path.read_bytes() == before and "РЕЛЕВАНТНОСТЬ" in page_text(at)
        # R2: off_topic -> тональность 0, сохранение.
        go(at, 0)
        press(at, "btn_w_sentiment_1")
        press(at, "btn_w_relevance_off_topic")
        r["off_topic_sets_zero"] = at.session_state["w_sentiment"] == 0
        press(at, "nav_save")
        row = disk_row(path, 0)
        r["off_topic_saved"] = (row["label_relevance"] == "off_topic" and row["label_sentiment"] == 0
                                and row["label_topic"] is None and row["label_confidence"] is None
                                and row["label_codeswitching"] is None and row["labeled_at"] is not None)
        # R4: off_topic с +1 - отказ.
        go(at, 1)
        press(at, "btn_w_relevance_off_topic")
        press(at, "btn_w_sentiment_1")
        before = path.read_bytes()
        press(at, "nav_save")
        r["off_topic_plus_refused"] = path.read_bytes() == before
        # R3: economic, -1.
        go(at, 2)
        press(at, "btn_w_relevance_economic")
        press(at, "btn_w_sentiment_-1")
        press(at, "nav_save")
        row = disk_row(path, 2)
        r["economic_saved"] = row["label_relevance"] == "economic" and row["label_sentiment"] == -1
    return r


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = out_dir or Path(tempfile.mkdtemp(prefix="test_ui_reduced_"))
    print(f"Каталог / Каталог: {OUT_DIR}")

    print("\n[R1] экран сокращённой формы")
    d1 = case_dir("r1")
    path = make_reduced(d1)
    with ui(path, d1 / "logs") as at:
        k0 = keys(at)
        go(at, 1)
        k1 = keys(at)
        text = page_text(at)
        widgets = {w.key for w in at.multiselect}
    need = {"btn_w_relevance_economic", "btn_w_relevance_off_topic", "btn_w_sentiment_1", "btn_w_sentiment_0",
            "btn_w_sentiment_-1", "nav_save"}
    check(need <= k0 and need <= k1, "кнопки релевантности, тональности и сохранения есть у поста и комментария")
    check(not any(k.startswith(ABSENT_PREFIXES) for k in k0 | k1),
          "кнопок уверенности, пресетов и code-switching нет")
    check("w_topics" not in widgets, "выбора тем нет")
    check("AG-002" in text and "tgcomment_" not in text, "на экране нейтральный id, корпусного doc_id нет")

    print("\n[R2–R4] сохранение и отказы")
    r = scenario(case_dir("r2"))
    check(r["no_relevance_refused"], "без релевантности — не сохраняется, причина названа")
    check(r["off_topic_sets_zero"], "off_topic ставит тональность 0")
    check(r["off_topic_saved"], "off_topic: в файле релевантность и 0, тем, уверенности и code-switching нет")
    check(r["off_topic_plus_refused"], "off_topic с +1 — не сохраняется")
    check(r["economic_saved"], "economic, −1 — сохранено как есть")

    print("\n[R5] горячие клавиши")
    d5 = case_dir("r5")
    with ui(make_reduced(d5), d5 / "logs") as at:
        jmap = injected_map(at)
        k5 = keys(at)
    check(jmap == REDUCED_KEYS_LITERAL, f"внедрённая карта = литералу теста ({jmap})")
    check(H.REDUCED_UI_HOTKEYS == REDUCED_KEYS_LITERAL and H.REDUCED_HOTKEYS.get("enter") == "nav_save",
          "REDUCED_UI_HOTKEYS = литералу, Enter — только в REDUCED_HOTKEYS")
    check(set(jmap.values()) <= k5, "каждая клавиша ведёт на существующую кнопку")

    print("\n[R6–R7] схема и журнал")
    d6 = OUT_DIR / "r2"                       # файл сценария R2-R4, не пересоздаётся
    path6 = d6 / "agreement_v13_for_labeling.parquet"
    import agreement_v13 as ag
    schema = pq.read_schema(path6)
    check(schema.field("label_relevance").type == ag.LABELLING_SCHEMA.field("label_relevance").type
          and str(schema.field("label_relevance").type) == "large_string",
          "label_relevance — large_string после сохранений")
    check(schema.remove_metadata().equals(ag.LABELLING_SCHEMA), "схема файла = LABELLING_SCHEMA")
    events = [json.loads(x) for x in (d6 / "agreement_v13_for_labeling.events.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    check(any(e.get("event") == "set" and e.get("field") == "w_relevance" and e.get("item") == "AG-001"
              for e in events) and any(e.get("event") == "save" and e.get("item") == "AG-001" for e in events),
          "журнал: выбор релевантности и сохранение AG-001")

    print("\n[R8] слияние с диска")
    d8 = case_dir("r8")
    p8 = make_reduced(d8)
    ours = H.load_dataframe(p8)
    disk = H.load_dataframe(p8)
    disk.loc[0, "label_relevance"] = "economic"
    disk.loc[0, "label_sentiment"] = 1
    disk.loc[0, "labeled_at"] = "2026-10-23T10:00:00"
    H.atomic_save(disk, p8)
    merged, stats = H.merge_labels_from_disk(ours, p8)
    check(stats["rescued"] == 1 and merged.loc[0, "label_relevance"] == "economic", "label_relevance перенесён с диска")

    print("\n[R9] новая сессия")
    with ui(path6, d6 / "logs") as at:
        go(at, 2)
        reopened = (at.session_state["w_relevance"], at.session_state["w_sentiment"])
    check(reopened == ("economic", -1), f"форма показывает сохранённое ({reopened})")

    print("\n[R10] обычный слепой файл")
    import wave2_labelling as wl
    d10 = case_dir("r10")
    key = pd.DataFrame({"doc_id": ["tgpost_@a:1", "tgcomment_@a:2"], "order": [0, 1]})
    rows = pd.DataFrame({"doc_id": key["doc_id"], "text": ["Цены", "Тенге"], "date": "2026-03-14T20:30:00+00:00",
                         "word_count": 1, "source": ["telegram_post", "telegram_comment"]})
    gold = pd.DataFrame(columns=["doc_id", "doc_id_v3", "text", "date", "word_count"])
    lab10, _ = wl.build_items(key, rows, gold, [], "full", seed=1)
    p10 = d10 / "wave2_for_labeling.parquet"
    wl.write_labelling(lab10, p10)
    with ui(p10, d10 / "logs") as at:
        k10 = keys(at)
        w10 = {w.key for w in at.multiselect}
    check("w_topics" in w10 and "btn_w_confidence_3" in k10 and "btn_w_relevance_economic" not in k10,
          "волна 2: темы и уверенность есть, кнопок релевантности нет")

    print("\n[N1] мутанты интерфейса")
    src = UI_SCRIPT.read_text(encoding="utf-8")
    expect = {"relevance_check": "no_relevance_refused", "off_topic_zero": "off_topic_sets_zero"}
    for name, anchor, repl in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант {name}: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_{name}")
        mut = dm / "annotation_ui_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        mr = scenario(dm, mut)
        check(not mr[expect[name]], f"мутант «{name}» пойман проверкой {expect[name]}")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_annotation_ui_reduced(tmp_path: Path) -> None:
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
