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
import pyarrow.parquet as pq  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import annotation_helpers as H  # noqa: E402
import wave2_labelling as wl  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
HIDDEN = ("Источник / канал", "Actor-type", "Язык (авто)", "Стратум", "doc_id:", "tgpost_", "tgcomment_", "@a:",
          "u010", "ACTOR-TYPE")
# Клавиши слепого режима до пресетов, переписанные вручную: пресеты их не меняют.
OLD_HOTKEYS_LITERAL = {"1": "btn_w_sentiment_1", "2": "btn_w_sentiment_0", "3": "btn_w_sentiment_-1",
                       "4": "btn_w_confidence_1", "5": "btn_w_confidence_2", "6": "btn_w_confidence_3",
                       "y": "btn_w_cs_yes", "n": "btn_w_cs_no", "enter": "nav_save"}
# Пресеты off_topic, переписанные вручную: клавиша -> (тональность, темы, уверенность).
PRESET_LITERAL = {"0": (0, ["off_topic"], 3), "9": (0, ["off_topic"], 2)}
FORM_KEYS = ("w_sentiment", "w_topics", "w_confidence", "w_cs", "w_notes")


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


def injected_map(at: AppTest) -> dict[str, str]:
    """Карта клавиш из JS, который страница действительно внедрила (srcdoc iframe)."""
    for el in at.get("iframe"):
        m = re.search(r"const map = (\{.*?\});", str(getattr(el.proto, "srcdoc", "")))
        if m:
            return json.loads(m.group(1))
    return {}


def press(at: AppTest, key: str) -> bool:
    """Нажать кнопку по ключу. Кнопки нет (старый код) - False: падает проверка, а не тест."""
    if key not in keys(at):
        return False
    at.button(key=key).click().run()
    return True


def form(at: AppTest) -> dict:
    return {k: (at.session_state[k] if k in at.session_state else None) for k in FORM_KEYS}


def as_preset(f: dict) -> tuple:
    return f["w_sentiment"], list(f["w_topics"] or []), f["w_confidence"]


def disk_labels(path: Path, pos: int) -> tuple:
    """Метки строки на диске: (тон, темы, уверенность, code-switching); темы - JSON-список."""
    r = pd.read_parquet(path).loc[pos]
    sent, conf, cs = (None if H.is_missing(r[c]) else r[c]
                      for c in ("label_sentiment", "label_confidence", "label_codeswitching"))
    topics = None if H.is_missing(r["label_topic"]) else json.loads(r["label_topic"])
    return None if sent is None else int(sent), topics, None if conf is None else int(conf), cs


def preset_scenario(d: Path, script: Path = UI_SCRIPT) -> tuple[dict[str, bool], dict]:
    """Пресеты на свежем файле разметки: клавиша (карта со страницы) -> кнопка -> форма -> Enter."""
    path, items = make_blind(d)
    lab = pd.read_parquet(path)
    wave2, com = items["kind"].to_numpy() == "wave2", lab["is_comment"].to_numpy()
    c1, c2 = (int(p) for p in np.flatnonzero(wave2 & com)[:2])
    p1, p2 = (int(p) for p in np.flatnonzero(wave2 & ~com)[:2])
    schema0 = [(f.name, str(f.type)) for f in pq.read_schema(path)]
    r: dict[str, bool] = {}
    with ui(path, d / "logs", script) as at:
        hk = injected_map(at)
        seen = {"map": hk, "help": str(at.checkbox(key="use_hotkeys_blind").help or ""),
                "labels": [str(b.label) for b in at.button if b.key and b.key in {hk.get("0"), hk.get("9")}]}
        # Комментарий без ответа о code-switching: 0 -> форма заполнена, файл не тронут; Enter - отказ.
        go(at, c1)
        raw = path.read_bytes()
        pressed = press(at, hk.get("0", ""))
        f = form(at)
        r["A_fills"] = pressed and as_preset(f) == PRESET_LITERAL["0"]
        r["A_cs_untouched"] = pressed and f["w_cs"] is None
        r["A_not_saved_comment"] = pressed and path.read_bytes() == raw
        press(at, "nav_save")
        r["comment_no_cs_blocked"] = (pressed and any("CODE-SWITCHING" in e.value for e in at.error)
                                      and path.read_bytes() == raw)
        # Пост: 9 -> уверенность 2, файл не тронут; Enter пишет значения пресета.
        go(at, p1)
        raw = path.read_bytes()
        pressed = press(at, hk.get("9", ""))
        r["B_fills"] = pressed and as_preset(form(at)) == PRESET_LITERAL["9"]
        r["B_not_saved_post"] = pressed and path.read_bytes() == raw
        press(at, "nav_save")
        r["B_saved_by_enter"] = pressed and disk_labels(path, p1) == (0, ["off_topic"], 2, None)
        # Комментарий: сначала y и примечание, потом 0 -> ответ и примечание на месте.
        go(at, c2)
        press(at, "btn_w_cs_yes")
        at.text_area(key="w_notes").input("заметка разметчика").run()
        pressed = press(at, hk.get("0", ""))
        f = form(at)
        r["A_keeps_cs_and_notes"] = pressed and f["w_cs"] == "yes" and f["w_notes"] == "заметка разметчика"
        seen["text"] = page_text(at) + "\n" + "\n".join(str(b.label) for b in at.button)
        press(at, "nav_save")
        r["A_comment_saved_with_cs"] = pressed and disk_labels(path, c2) == (0, ["off_topic"], 3, "yes")
        # Второй пост - вручную, без пресета.
        go(at, p2)
        press(at, "btn_w_sentiment_-1")
        at.multiselect(key="w_topics").set_value(["inflation"]).run()
        press(at, "btn_w_confidence_1")
        press(at, "nav_save")
    r["schema_unchanged"] = [(f.name, str(f.type)) for f in pq.read_schema(path)] == schema0
    with ui(path, d / "logs", script) as at:
        go(at, p2)
        manual = as_preset(form(at))
        go(at, p1)
        preset = as_preset(form(at))
        go(at, c1)
        empty = form(at)
    r["labels_reload"] = manual == (-1, ["inflation"], 1) and preset == PRESET_LITERAL["9"]
    r["no_preset_on_load"] = (empty["w_sentiment"] is None and not empty["w_topics"]
                              and empty["w_confidence"] is None and empty["w_cs"] is None)
    log = [json.loads(x) for x in path.with_name(path.stem + ".events.jsonl").read_text(encoding="utf-8").splitlines()]
    p1_log = [e for e in log if e["item"] == str(lab.loc[p1, "doc_id"])]
    first_save = next((i for i, e in enumerate(p1_log) if e["event"] == "save"), -1)
    r["events_marked"] = ({e.get("field") for e in p1_log if e["event"] == "set" and "preset" in e}
                          == {"w_sentiment", "w_topics", "w_confidence"}
                          and not any(e.get("field") == "w_cs" and "preset" in e for e in log)
                          and all(i < first_save for i, e in enumerate(p1_log) if "preset" in e))
    return r, seen


# Мутанты N2: (что ломает, якорь в интерфейсе, замена, проверка B8, которая должна поймать).
PRESET_ANCHOR = '        log_event("set", field=f"w_{field}", value=value, preset=name)\n'
CS_GUARD_ANCHOR = 'if current_is_comment() and st.session_state.get("w_cs") is None:'
MUTANTS = (
    ("пресет сохраняет", PRESET_ANCHOR, PRESET_ANCHOR + "    save_and_next()\n", "B_not_saved_post"),
    ("пресет ставит code-switching", PRESET_ANCHOR, PRESET_ANCHOR + '    st.session_state["w_cs"] = "no"\n',
     "A_cs_untouched"),
    ("code-switching не обязателен", CS_GUARD_ANCHOR, "if False:", "comment_no_cs_blocked"),
)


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

    print("\n[B8] пресеты off_topic")
    r, seen = preset_scenario(case_dir("preset"))
    hk = seen["map"]
    check({k: hk.get(k) for k in OLD_HOTKEYS_LITERAL} == OLD_HOTKEYS_LITERAL
          and set(hk) == set(OLD_HOTKEYS_LITERAL) | set(PRESET_LITERAL),
          f"на странице прежние клавиши без изменений и новые 0, 9 ({sorted(hk)})")
    check(H.BLIND_HOTKEYS == OLD_HOTKEYS_LITERAL,
          "BLIND_HOTKEYS не изменён: пакет второго разметчика собирается как прежде")
    check(all(s in seen["help"] for s in ("0 —", "9 —", "off_topic")),
          "подсказка в сайдбаре называет клавиши 0, 9 и off_topic")
    check(len(seen["labels"]) == 2 and all("off_topic" in s for s in seen["labels"]),
          f"на странице две кнопки пресетов ({seen['labels']})")
    check(r["A_fills"], "0 → тон 0, темы [off_topic], уверенность 3")
    check(r["B_fills"], "9 → тон 0, темы [off_topic], уверенность 2")
    check(r["A_not_saved_comment"] and r["B_not_saved_post"], "пресет не сохраняет: файл не изменился до Enter")
    check(r["B_saved_by_enter"], "Enter после пресета пишет его значения")
    check(r["A_cs_untouched"], "пресет не ставит code-switching (поле осталось пустым)")
    check(r["A_keeps_cs_and_notes"], "пресет не трогает ответ о code-switching и примечания")
    check(r["comment_no_cs_blocked"], "комментарий с пресетом без ответа о code-switching не сохраняется")
    check(r["A_comment_saved_with_cs"], "комментарий с пресетом и ответом сохраняется вместе с code-switching")
    check(r["schema_unchanged"], "Arrow-схема файла после сохранений та же")
    check(r["labels_reload"], "в новой сессии метки (ручные и пресетом) открываются как сохранены")
    check(r["no_preset_on_load"], "при загрузке пресет не применяется: неразмеченный документ пуст")
    check(r["events_marked"], "журнал: выбор пресетом — события set с пометкой preset, без code-switching, до save")
    leaked = [h for h in HIDDEN + ("kappa", "каппа", "drift", "дрейф", "p_on_topic", "stratum") if h in seen["text"]]
    check(not leaked, f"с пресетами не видно канала, страты, корпусного id, kappa, дрейфа, p ({leaked})")

    print("\n[N1] отрицательные контроли")
    dc = case_dir("classic")
    classic = pd.read_parquet(path).assign(actor_type="mass", language="ru", channel_or_portal="@zakonkz",
                                           char_length=30, stratum_id="mass_ru")
    classic_path = dc / "classic.parquet"
    classic.to_parquet(classic_path, index=False)
    with ui(classic_path, dc / "logs") as at:
        check("Источник / канал" in page_text(at), "файл с каналом открывается в обычном режиме и канал виден — B1 поймал бы")
        check(not ({hk.get("0"), hk.get("9")} & keys(at)), "в обычном режиме кнопок пресетов нет")
    dp = case_dir("prefilled")
    pre_path, pre_items = make_blind(dp, prefill_drift=True)
    with ui(pre_path, dp / "logs") as at:
        go(at, positions(pre_items, pre_path)["drift"])
        check(at.session_state["w_sentiment"] == -1, "строка с метками показывает метку — B5 поймал бы")
    unguarded = re.sub(r"\n\s*if \(tag === 'input'[^\n]*\n", "\n", js)
    check(not guarded(unguarded), "JS без защиты полей ввода — B7 ловит")

    print("\n[N2] мутанты интерфейса")
    src = UI_SCRIPT.read_text(encoding="utf-8")
    for name, anchor, repl, key in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь в интерфейсе встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_{key}")
        mut = dm / "annotation_ui_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        mr, _ = preset_scenario(dm, mut)
        check(not mr[key], f"мутант «{name}» пойман проверкой {key}")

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
