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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402
import wave2_labelling as wl  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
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


@contextmanager
def ui(path: Path, log_dir: Path):
    """sys.argv как у `streamlit run annotation_ui.py -- --input <path>`; логи - во временный каталог."""
    saved_argv, saved_main, saved_path = sys.argv, sys.modules.get("__main__"), list(sys.path)
    sys.argv = [str(UI_SCRIPT), "--input", str(path)]
    try:
        with mock.patch.object(H, "_LOG_CONFIGURED", True), mock.patch.object(H, "LOGS_DIR", log_dir):
            at = AppTest.from_file(str(UI_SCRIPT), default_timeout=60)
            at.run()
            yield at
    finally:
        sys.argv = saved_argv
        if saved_main is not None:
            sys.modules["__main__"] = saved_main
        sys.path[:] = saved_path


def page_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def keys(at: AppTest) -> set[str]:
    return {b.key for b in at.button if b.key}


def go(at: AppTest, pos: int) -> None:
    at.session_state["ptr"] = pos
    at.run()


def make_blind(d: Path, prefill_drift: bool = False) -> tuple[Path, pd.DataFrame]:
    """Файл разметки: 6 документов волны 2 (посты и комментарии) и 1 документ дрейфа."""
    key = pd.DataFrame({"doc_id": [f"tgpost_@a:{i}" if i % 2 else f"tgcomment_@a:{i}" for i in range(6)],
                        "order": range(6)})
    rows = pd.DataFrame({"doc_id": key["doc_id"], "text": [f"Цены и тенге, текст {i}" for i in range(6)],
                         "date": "2026-03-14T20:30:00+00:00", "word_count": 5,
                         "source": ["telegram_comment" if d.startswith("tgcomment") else "telegram_post"
                                    for d in key["doc_id"]]})
    gold = pd.DataFrame({"doc_id": ["u010"], "doc_id_v3": ["tgcomment_@g:1"], "actor_type": ["mass"],
                         "language": ["ru"], "text": ["Пенсии опять задерживают"],
                         "date": ["2026-04-02T09:00:00+00:00"], "word_count": [3],
                         "label_topic": [json.dumps(["pensions"])], "label_sentiment": [-1]})
    labelling, items = wl.build_items(key, rows, gold, ["u010"], "full", seed=3)
    if prefill_drift:
        p = int(items.loc[items["kind"] == "drift", "position"].iloc[0])
        labelling["label_sentiment"] = labelling["label_sentiment"].astype(object)
        labelling.loc[p, "label_sentiment"] = -1
        labelling.loc[p, "label_topic"] = json.dumps(["pensions"])
    path = d / "wave2_for_labeling.parquet"
    if prefill_drift:
        labelling.to_parquet(path, index=False)
    else:
        wl.write_labelling(labelling, path)
    return path, items


def positions(items: pd.DataFrame, labelling_path: Path) -> dict[str, int]:
    lab = pd.read_parquet(labelling_path)
    wave2 = items["kind"].to_numpy() == "wave2"
    com = lab["is_comment"].to_numpy()
    return {"comment": int(np.flatnonzero(wave2 & com)[0]), "post": int(np.flatnonzero(wave2 & ~com)[0]),
            "drift": int(np.flatnonzero(~wave2)[0])}


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="annotation_ui_blind_"))
    print("=" * 78)
    print("Слепой режим интерфейса разметки (волна 2)")
    print("=" * 78)
    d = case_dir("blind")
    path, items = make_blind(d)
    pos = positions(items, path)
    with ui(path, d / "logs") as at:
        print("\n[B1–B3] экран, поля, сайдбар")
        go(at, pos["comment"])
        text = page_text(at)
        item = f"W2-{pos['comment'] + 1:04d}"
        check("Документ:" in text and item in text and "Дата:** 2026-03-15" in text and "Длина:** 5 слов" in text,
              f"видно: id {item}, дата по Астане, длина")
        leaked = [h for h in HIDDEN if h in text]
        check(not leaked, f"не видно канала, actor-type, языка, страты, корпусного doc_id, uuid ({leaked})")
        check(not any(k.startswith("btn_w_actor") for k in keys(at)), "кнопок actor-type нет")
        check("stratum_select" not in {s.key for s in at.selectbox}, "фильтра по страте в сайдбаре нет")
        check({"btn_w_cs_yes", "btn_w_cs_no"} <= keys(at), "у комментария есть поле code-switching")
        banner_comment = at.markdown[0].value
        print("\n[B7] горячие клавиши")
        mapped = set(H.BLIND_HOTKEYS.values())
        check(mapped <= keys(at), f"каждая клавиша ведёт на существующую кнопку ({sorted(mapped - keys(at))})")
        js = H.hotkeys_js(H.BLIND_HOTKEYS)
        check(guarded(js), "JS не срабатывает в полях ввода (input, textarea, select, contenteditable) и с Ctrl/Alt")
        print("\n[B4] сохранение комментария")
        at.button(key="btn_w_sentiment_0").click().run()
        at.multiselect(key="w_topics").set_value(["inflation"]).run()
        at.button(key="btn_w_confidence_3").click().run()
        at.button(key="nav_save").click().run()
        disk = pd.read_parquet(path)
        check(any("CODE-SWITCHING" in e.value for e in at.error) and H.is_missing(disk.loc[pos["comment"], "label_sentiment"]),
              "без ответа о code-switching — не сохранено, причина названа")
        at.button(key="btn_w_cs_yes").click().run()
        at.button(key="nav_save").click().run()
        disk = pd.read_parquet(path)
        r = disk.loc[pos["comment"]]
        check(r["label_codeswitching"] == "yes" and int(r["label_sentiment"]) == 0
              and H.parse_topics(r["label_topic"]) == ["inflation"] and int(r["label_confidence"]) == 3
              and H.is_missing(r["label_actor_confirmed"]) and not H.is_missing(r["labeled_at"]),
              "сохранено: label_codeswitching = yes, метки на месте, label_actor_confirmed пуст")
        go(at, pos["post"])
        check(not ({"btn_w_cs_yes", "btn_w_cs_no"} & keys(at)), "у поста поля code-switching нет")
        print("\n[B5] строка дрейфа")
        go(at, pos["drift"])
        state = {k: (at.session_state[k] if k in at.session_state else None) for k in ("w_sentiment", "w_topics", "w_cs")}
        text = page_text(at)
        check(state["w_sentiment"] is None and not state["w_topics"] and state["w_cs"] is None,
              f"форма пуста, меток нет ({state})")
        check(f"W2-{pos['drift'] + 1:04d}" in text and not [h for h in HIDDEN if h in text]
              and at.markdown[0].value == banner_comment,
              "id того же формата, источник не виден, баннер тот же, что у документа волны 2")
    print("\n[B6] журнал событий")
    log = [json.loads(line) for line in (d / "wave2_for_labeling.events.jsonl").read_text(encoding="utf-8").splitlines()]
    kinds = {e["event"] for e in log}
    check({"shown", "set", "save"} <= kinds and all(re.fullmatch(r"W2-\d{4}", e["item"]) for e in log)
          and any(e["event"] == "set" and e.get("field") == "w_cs" for e in log),
          f"события {sorted(kinds)} с id позиции; выбор code-switching записан")

    print("\n[N1] отрицательные контроли")
    dc = case_dir("classic")
    classic = pd.read_parquet(path).assign(actor_type="mass", language="ru", channel_or_portal="@zakonkz",
                                           char_length=30, stratum_id="mass_ru")
    classic_path = dc / "classic.parquet"
    classic.to_parquet(classic_path, index=False)
    with ui(classic_path, dc / "logs") as at:
        check("Источник / канал" in page_text(at), "файл с каналом открывается в обычном режиме и канал виден — B1 поймал бы")
    dp = case_dir("prefilled")
    pre_path, pre_items = make_blind(dp, prefill_drift=True)
    with ui(pre_path, dp / "logs") as at:
        go(at, positions(pre_items, pre_path)["drift"])
        check(at.session_state["w_sentiment"] == -1, "строка с метками показывает метку — B5 поймал бы")
    unguarded = re.sub(r"\n\s*if \(tag === 'input'[^\n]*\n", "\n", js)
    check(not guarded(unguarded), "JS без защиты полей ввода — B7 ловит")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def guarded(js: str) -> bool:
    return all(s in js for s in ("tag === 'input'", "tag === 'textarea'", "isContentEditable", "e.ctrlKey"))


def test_annotation_ui_blind(tmp_path: Path) -> None:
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
