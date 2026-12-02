# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402
import wave2_labelling as wl  # noqa: E402
import parquet_io as pio  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
RECALL = H.ANNOTATION_DIR / "filter_rejected_sample_2026-09-10.parquet"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
# Значения поля, переписанные вручную (не из интерфейса): ключ кнопки -> значение в файле.
OFFICIAL_LITERAL = {"btn_w_official_-1": "-1", "btn_w_official_0": "0", "btn_w_official_+1": "+1",
                    "btn_w_official_none": "none"}
HIDDEN = ("Источник / канал", "Actor-type", "Язык (авто)", "Стратум", "doc_id:", "tgpost_", "tgcomment_", "@a:",
          "u010", "ACTOR-TYPE")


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
def ui(path: Path, log_dir: Path, order: Path | None, official: bool, script: Path = UI_SCRIPT):
    """sys.argv как у `streamlit run annotation_ui.py -- --input ... [--order-file ...] [--official-field]`."""
    saved_argv, saved_main, saved_path = sys.argv, sys.modules.get("__main__"), list(sys.path)
    sys.argv = ([str(script), "--input", str(path)] + (["--order-file", str(order)] if order else [])
                + (["--official-field"] if official else []))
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
    """Нажать кнопку по ключу. Кнопки нет (старый код) - False: падает проверка, а не тест."""
    if key not in keys(at):
        return False
    at.button(key=key).click().run()
    return True


def state(at: AppTest, key: str):
    return at.session_state[key] if key in at.session_state else None


def page_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def errors(at: AppTest) -> str:
    return "\n".join(e.value for e in at.error)


def official_file(order: Path) -> Path:
    return order.with_suffix(".official.json")


def official_values(order: Path) -> dict:
    """{doc_id: значение} из файла оценок; нет файла - пусто."""
    p = official_file(order)
    if not p.exists():
        return {}
    return {k: v.get("value") for k, v in json.loads(p.read_text(encoding="utf-8")).get("values", {}).items()}


def write_order(d: Path, ids: list[str]) -> Path:
    order = d / "queue.csv"
    pd.DataFrame({"doc_id": ids, "priority": "e", "rules": "e: оценка чиновника"}).to_csv(order, index=False)
    return order


# Файлы: обычный (копия recall) и слепой (волна 2 после снимка)
def make_classic(d: Path) -> tuple[Path, list[str]]:
    data = d / "recall_copy.parquet"
    shutil.copyfile(RECALL, data)
    df = pio.read_parquet(data)
    return data, [str(df.loc[p, "doc_id"]) for p in (4, 1, 7)]


def make_blind_complete(d: Path) -> tuple[Path, list[str]]:
    """Файл разметки волны 2: всё размечено, журнал есть, снимок записан (как после freeze)."""
    lab_dir = d / "labelling"
    lab_dir.mkdir(parents=True)
    key = pd.DataFrame({"doc_id": [f"tgpost_@a:{i}" if i % 2 else f"tgcomment_@a:{i}" for i in range(6)],
                        "order": range(6)})
    rows = pd.DataFrame({"doc_id": key["doc_id"], "text": [f"Министр заявил: «цены растут», текст {i}" for i in range(6)],
                         "date": "2026-03-14T20:30:00+00:00", "word_count": 5,
                         "source": ["telegram_comment" if x.startswith("tgcomment") else "telegram_post"
                                    for x in key["doc_id"]]})
    gold = pd.DataFrame({"doc_id": ["u010"], "doc_id_v3": ["tgcomment_@g:1"], "actor_type": ["mass"],
                         "language": ["ru"], "text": ["Пенсии опять задерживают"],
                         "date": ["2026-04-02T09:00:00+00:00"], "word_count": [3],
                         "label_topic": [json.dumps(["pensions"])], "label_sentiment": [-1]})
    lab, _ = wl.build_items(key, rows, gold, ["u010"], "full", seed=3)
    lab["label_sentiment"] = pd.array([0] * len(lab), dtype="Int64")
    lab["label_topic"] = json.dumps(["inflation"])
    lab["label_confidence"] = pd.array([3] * len(lab), dtype="Int64")
    lab["label_codeswitching"] = ["no" if c else None for c in lab["is_comment"]]
    lab["labeled_by"] = "owner"
    lab["labeled_at"] = "2026-10-18T00:00:00"
    path = lab_dir / "wave2_for_labeling.parquet"
    wl.write_labelling(lab, path)
    events = path.with_name(path.stem + ".events.jsonl")
    events.write_text(json.dumps({"t": 1.0, "item": "W2-0001", "event": "save"}) + "\n", encoding="utf-8")
    wl.freeze_labels(path, events, lab_dir / wl.FROZEN_DIRNAME, d / wl.FROZEN_RECORD_PATH.name)
    posts = [int(p) for p in np.flatnonzero(~lab["is_comment"].to_numpy())]
    comments = [int(p) for p in np.flatnonzero(lab["is_comment"].to_numpy())]
    return path, [f"W2-{p + 1:04d}" for p in (posts[1], comments[0], posts[0])]


def change_label(at: AppTest) -> bool:
    """Другая тональность (и не off_topic) - чтобы «Сохранить» изменил метку."""
    cur = state(at, "w_sentiment")
    ok = press(at, f"btn_w_sentiment_{-1 if cur != -1 else 1}")
    if ok and state(at, "w_topics") and "off_topic" in state(at, "w_topics"):
        at.multiselect(key="w_topics").set_value(["other"]).run()
    return ok


def scenario(d: Path, blind: bool, script: Path = UI_SCRIPT) -> dict[str, bool]:
    """F1 на одном файле. Возвращает исход каждой проверки (те же проверки идут на мутантах N1)."""
    path, ids = make_blind_complete(d) if blind else make_classic(d)
    order = write_order(d, ids)
    progress = order.with_suffix(".progress.json")
    schema0 = pio.read_schema(path)
    df0 = pio.read_parquet(path)
    r: dict[str, bool] = {}
    with ui(path, d / "logs", order, True, script) as at:
        r["opens"] = bool(state(at, "list_mode")) and not at.exception and not at.error
        r["field_shown"] = set(OFFICIAL_LITERAL) <= keys(at)
        r["starts_empty"] = r["field_shown"] and state(at, "w_official") is None
        text = page_text(at)
        r["blind_no_leak"] = r["opens"] and (not blind or not [h for h in HIDDEN if h in text])
        raw = sha256(path)
        # Без оценки: «Без изменений» и «Сохранить» - отказ, ничего не записано.
        press(at, "nav_unchanged")
        r["unchanged_requires_official"] = (r["field_shown"] and "ОЦЕНК" in errors(at).upper()
                                            and state(at, "ptr") == 0 and not progress.exists()
                                            and not official_file(order).exists())
        press(at, "nav_save")
        r["save_requires_official"] = (r["field_shown"] and "ОЦЕНК" in errors(at).upper() and sha256(path) == raw
                                       and state(at, "ptr") == 0 and not official_file(order).exists())
        # Документ 1: оценка +1, «Без изменений» -> оценка в отдельном файле, parquet не тронут.
        chosen = press(at, "btn_w_official_+1")
        press(at, "nav_unchanged")
        r["unchanged_writes_official"] = (chosen and official_values(order) == {ids[0]: "+1"}
                                          and sha256(path) == raw and state(at, "ptr") == 1)
        r["field_on_every_doc"] = set(OFFICIAL_LITERAL) <= keys(at) and state(at, "w_official") is None
        chosen = press(at, "btn_w_official_none")
        changed = change_label(at)
        press(at, "nav_save")
        disk = pio.read_parquet(path).set_index(df0["doc_id"].astype(str))
        r["save_writes_both"] = (chosen and changed and official_values(order) == {ids[0]: "+1", ids[1]: "none"}
                                 and H.to_int_or_none(disk.loc[ids[1], "label_sentiment"])
                                 != H.to_int_or_none(df0.set_index(df0["doc_id"].astype(str)).loc[ids[1], "label_sentiment"]))
        r["schema_unchanged"] = (r["save_writes_both"] and pio.read_schema(path).equals(schema0, check_metadata=False)
                                 and not [c for c in pio.read_schema(path).names if "official" in c])
        # «Назад» к документу 1 - сохранённая оценка в форме.
        press(at, "nav_back")
        press(at, "nav_back")
        r["back_shows_saved_official"] = state(at, "ptr") == 0 and state(at, "w_official") == "+1"
    with ui(path, d / "logs", order, True, script) as at:
        resumed = state(at, "ptr") == 2 and state(at, "w_official") is None
        press(at, "nav_back")
        r["new_session_shows_saved"] = resumed and state(at, "w_official") == "none"
    rec = json.loads(official_file(order).read_text(encoding="utf-8")) if official_file(order).exists() else {}
    vals = rec.get("values", {})
    r["file_format"] = (set(vals) <= set(ids) and bool(vals)
                        and all(v.get("value") in set(OFFICIAL_LITERAL.values()) and v.get("at") for v in vals.values())
                        and rec.get("input_file") == path.name and rec.get("order_file") == order.name)
    if blind:
        log = [json.loads(x) for x in path.with_name(path.stem + ".events.jsonl").read_text(encoding="utf-8").splitlines()]
        r["event_logged"] = any(e["event"] == "set" and e.get("field") == "w_official" and e["item"] == ids[0]
                                for e in log)
    return r


def refusals(d: Path) -> dict[str, bool]:
    """F2: отказ словами, ничего не записано."""
    r: dict[str, bool] = {}
    dn = case_dir("refuse_no_list")
    path, ids = make_classic(dn)
    raw = sha256(path)
    with ui(path, dn / "logs", None, True) as at:
        r["needs_order_file"] = ("--order-file" in errors(at) and sha256(path) == raw
                                 and not list(dn.glob("*.official.json")) and not at.exception)
    for case, content, word in (("corrupt", "{не json", "не читается"), ("foreign", None, "другого списка"),
                                ("bad_value", None, "значения не из")):
        dc = case_dir(f"refuse_{case}")
        path, ids = make_classic(dc)
        order = write_order(dc, ids)
        if case == "foreign":
            content = json.dumps({"order_file": "другой_список.csv", "input_file": path.name, "values": {}})
        elif case == "bad_value":
            content = json.dumps({"order_file": order.name, "input_file": path.name,
                                  "values": {ids[0]: {"value": "2", "at": "2026-10-19T00:00:00"}}})
        official_file(order).write_text(content, encoding="utf-8")
        raw, raw_off = sha256(path), sha256(official_file(order))
        with ui(path, dc / "logs", order, True) as at:
            r[f"refuses_{case}"] = (word in errors(at) and not state(at, "list_mode") and not at.exception
                                    and sha256(path) == raw and sha256(official_file(order)) == raw_off
                                    and not order.with_suffix(".progress.json").exists())
    return r


def without_flag(d: Path) -> dict[str, bool]:
    """F3: без --official-field - прежний режим списка."""
    path, ids = make_classic(d)
    order = write_order(d, ids)
    with ui(path, d / "logs", order, False) as at:
        no_field = not (set(OFFICIAL_LITERAL) & keys(at))
        press(at, "nav_unchanged")
        moved = state(at, "ptr") == 1
    return {"no_field": no_field, "unchanged_without_official": moved,
            "no_official_file": not official_file(order).exists()}


# Мутанты N1: (что ломает, якорь в интерфейсе, замена, проверка F1, которая должна поймать).
MUTANTS = (
    ("оценка не обязательна для «Без изменений»", "    if official_missing():\n        st.session_state.flash",
     "    if False:\n        st.session_state.flash", "unchanged_requires_official"),
    ("оценка не обязательна при сохранении", "    if official_missing():\n        problems.append",
     "    if False:\n        problems.append", "save_requires_official"),
    ("оценка не записывается", "    atomic_write_json(record, official_path(st.session_state.order_file))\n",
     "    pass\n", "unchanged_writes_official"),
    ("оценка не подгружается при смене документа",
     "        st.session_state.w_official = saved_official(row[\"doc_id\"])\n",
     "        pass\n", "back_shows_saved_official"),
    ("поле только на первом документе", "        if official_mode():\n            st.markdown(\"**ОЦЕНКА ЧИНОВНИКА**",
     "        if official_mode() and st.session_state.ptr == 0:\n            st.markdown(\"**ОЦЕНКА ЧИНОВНИКА**",
     "field_on_every_doc"),
)

F1_LABELS = {
    "opens": "режим списка с --official-field открывается без ошибки",
    "field_shown": "поле «оценка чиновника» (−1 / 0 / +1 / нет) видно",
    "starts_empty": "при открытии поле пусто",
    "blind_no_leak": "слепой экран: нет канала, слоя, корпусного id",
    "unchanged_requires_official": "«Без изменений» без оценки — отказ с причиной, ничего не записано",
    "save_requires_official": "«Сохранить» без оценки — отказ с причиной, parquet не тронут",
    "unchanged_writes_official": "«Без изменений» с оценкой: оценка в <список>.official.json, parquet не тронут",
    "field_on_every_doc": "поле на следующем документе, пустое",
    "save_writes_both": "«Сохранить» с оценкой: метка в parquet, оценка в отдельном файле",
    "schema_unchanged": "схема Arrow файла меток та же, колонки оценки нет",
    "back_shows_saved_official": "«Назад» показывает сохранённую оценку",
    "new_session_shows_saved": "новая сессия: продолжение с непроверенного, сохранённая оценка видна",
    "file_format": "файл оценок: ключи — doc_id списка, значения из {-1, 0, +1, none}, время, имена файлов",
    "event_logged": "выбор оценки записан в журнал событий",
}


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="annotation_ui_official_"))
    print("=" * 78)
    print("Интерфейс разметки: поле «оценка чиновника» (--official-field)")
    print("=" * 78)
    for name, blind in (("обычный файл (копия recall)", False), ("слепой файл волны 2 после снимка", True)):
        print(f"\n[F1] {name}")
        r = scenario(case_dir("blind" if blind else "classic"), blind)
        for key, label in F1_LABELS.items():
            if key in r:
                check(r[key], label)

    print("\n[F2] отказы")
    r = refusals(OUT_DIR)
    check(r["needs_order_file"], "--official-field без --order-file — отказ словами, ничего не записано")
    check(r["refuses_corrupt"], "файл оценок не читается — отказ с этой причиной, файлы не тронуты")
    check(r["refuses_foreign"], "файл оценок от другого списка — отказ с этой причиной, файлы не тронуты")
    check(r["refuses_bad_value"], "в файле оценок значение не из {-1, 0, +1, none} — отказ с этой причиной")

    print("\n[F3] отрицательный контроль: без --official-field")
    r = without_flag(case_dir("no_flag"))
    check(r["no_field"], "поля оценки нет")
    check(r["unchanged_without_official"], "«Без изменений» работает без оценки")
    check(r["no_official_file"], "файл оценок не создан")

    print("\n[N1] мутанты интерфейса")
    src = UI_SCRIPT.read_text(encoding="utf-8")
    for name, anchor, repl, key in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь в интерфейсе встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_{key}")
        mut = dm / "annotation_ui_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        check(not scenario(dm, False, mut)[key], f"мутант «{name}» пойман проверкой {key}")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_annotation_ui_official(tmp_path: Path) -> None:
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
