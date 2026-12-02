# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import _untracked_data as ud  # noqa: E402
import annotation_helpers as H  # noqa: E402
import parquet_io as pio  # noqa: E402

UI_SCRIPT = PROJECT_ROOT / "scripts" / "annotation_ui.py"
RECALL = H.ANNOTATION_DIR / "filter_rejected_sample_2026-09-10.parquet"
SAVE_KEY, UNCH_KEY = "nav_save_hotkey", "nav_unchanged_hotkey"
FORM_KEYS = ("w_sentiment", "w_confidence", "w_actor_ok", "w_actor_fix")
OWNER = "tests/test_annotation_ui_save_hotkey.py"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
QUIET = False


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


# J: JS в node
HARNESS = r"""
const fakeDoc = (() => {
  const clicks = {}; const handlers = [];
  return { clicks, handlers,
    addEventListener(t, h) { if (t === 'keydown') handlers.push(h); },
    removeEventListener(t, h) { const i = handlers.indexOf(h); if (i >= 0) handlers.splice(i, 1); },
    querySelector(sel) { const m = sel.match(/^\.st-key-(.+)$/); if (!m) return null; const key = m[1];
      return { querySelector: () => ({ click() { clicks[key] = (clicks[key] || 0) + 1; } }) }; },
    dispatch(e) { for (const h of handlers.slice()) h(e); } };
})();
global.window = { parent: { document: fakeDoc } };
global.CSS = { escape: (s) => s };
const INSTALL = () => { /*JS*/ };
INSTALL();
function ev(o) { return Object.assign({ code: '', key: '', repeat: false, shiftKey: false, ctrlKey: false, altKey: false,
  metaKey: false, target: { tagName: 'BODY' }, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } }, o); }
const out = {};
function run(name, events) {
  for (const k of Object.keys(fakeDoc.clicks)) delete fakeDoc.clicks[k];
  const evs = events.map(ev); evs.forEach((e) => fakeDoc.dispatch(e));
  out[name] = { clicks: Object.assign({}, fakeDoc.clicks), prevented: evs.map((e) => e.defaultPrevented) };
}
const E = { code: 'Enter', key: 'Enter' };
run('enter', [E]);
run('held', [E].concat(Array(5).fill(Object.assign({}, E, { repeat: true }))));
run('shift', [Object.assign({}, E, { shiftKey: true })]);
run('notes', [Object.assign({}, E, { target: { tagName: 'TEXTAREA' } })]);
run('notes_shift', [Object.assign({}, E, { shiftKey: true, target: { tagName: 'TEXTAREA' } })]);
run('input', [Object.assign({}, E, { target: { tagName: 'INPUT' } })]);
run('numpad', [{ code: 'NumpadEnter', key: 'Enter' }]);
run('layout', [{ code: 'Enter', key: 'Unidentified' }]);
run('other_code', [{ code: 'KeyM', key: 'Enter' }]);
run('ctrl', [Object.assign({}, E, { ctrlKey: true })]);
INSTALL();
run('reinstalled', [E]);
out.handlers = fakeDoc.handlers.length;
console.log(JSON.stringify(out));
"""


def run_js(js: str) -> dict:
    body = re.sub(r"</?script>", "", js)
    proc = subprocess.run(["node", "-"], input=HARNESS.replace("/*JS*/", body), capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-400:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def j_cases(js_maker) -> bool:
    ok = True
    try:
        js = js_maker()
        r = run_js(js)
    except Exception as exc:  # noqa: BLE001 - нет функции или JS падает: группа не проходит
        check(False, f"J JS горячей клавиши сохранения ({type(exc).__name__}: {exc})")
        return False

    def c(cond, label):
        nonlocal ok
        ok &= bool(cond)
        check(cond, label)
    c(r["enter"]["clicks"] == {SAVE_KEY: 1} and r["enter"]["prevented"] == [True], "J Enter → одно нажатие «Сохранить»")
    c(r["held"]["clicks"] == {SAVE_KEY: 1}, f"J удержанный Enter (5 повторов repeat) → одно нажатие ({r['held']['clicks']})")
    c(r["shift"]["clicks"] == {UNCH_KEY: 1}, "J Shift+Enter → «Без изменений → дальше»")
    c(r["notes"]["clicks"] == {} and r["notes"]["prevented"] == [False] and r["notes_shift"]["clicks"] == {},
      "J Enter и Shift+Enter в примечаниях (textarea) → не сохраняют, перевод строки не отменён")
    c(r["input"]["clicks"] == {}, "J Enter в поле ввода (input) → ничего")
    c(r["numpad"]["clicks"] == {SAVE_KEY: 1} and r["layout"]["clicks"] == {SAVE_KEY: 1} and r["other_code"]["clicks"] == {},
      "J по event.code: NumpadEnter и key ≠ 'Enter' → сохранение; другая клавиша с key = 'Enter' → ничего")
    c(r["ctrl"]["clicks"] == {}, "J Ctrl+Enter → ничего")
    c(r["reinstalled"]["clicks"] == {SAVE_KEY: 1} and r["handlers"] == 1, "J повторная вставка JS → один обработчик")
    return ok


# K: настоящий интерфейс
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


def state(at: AppTest, key: str):
    return at.session_state[key] if key in at.session_state else None


def has_button(at: AppTest, key: str) -> bool:
    return any(b.key == key for b in at.button)


def make_fixture(d: Path) -> tuple[Path, Path, list[str]]:
    data = d / "recall_copy.parquet"
    shutil.copyfile(RECALL, data)
    df = pio.read_parquet(data)
    ids = [str(df.loc[i, "doc_id"]) for i in (0, 1, 2)]
    order = d / "order.csv"
    with order.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "priority", "rules"])
        for i in ids:
            w.writerow([i, "x", "x"])
    return data, order, ids


def progress_of(order: Path) -> dict:
    p = order.with_suffix(".progress.json")
    return json.loads(p.read_text(encoding="utf-8"))["reviewed"] if p.exists() else {}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fresh(at: AppTest) -> None:
    """Документ показан только что (< 2 с)."""
    at.session_state["form_ready_at"] = time.time()


def aged(at: AppTest) -> None:
    """Документ показан 3 с назад."""
    at.session_state["form_ready_at"] = time.time() - 3.0


def messages(at: AppTest) -> str:
    return " ".join(str(m.value) for m in [*at.warning, *at.error])


def k_cases(script: Path, d: Path) -> bool:
    data, order, ids = make_fixture(d)
    ok = True

    def c(cond, label):
        nonlocal ok
        ok &= bool(cond)
        check(cond, label)
    with ui_env(data, order, d / "logs"):
        at = AppTest.from_file(str(script), default_timeout=60)
        at.run()
        if not (has_button(at, SAVE_KEY) and has_button(at, UNCH_KEY)):
            c(False, f"K кнопки клавиш {SAVE_KEY} / {UNCH_KEY} есть в режиме списка")
            return False
        before = sha(data)
        fresh(at)
        at.button(key=SAVE_KEY).click().run()
        c(sha(data) == before and state(at, "ptr") == 0 and not progress_of(order) and "Enter" in messages(at),
          "K клавиша через < 2 с после показа → отклонено, файл не тронут, видно сообщение")
        aged(at)
        at.button(key=SAVE_KEY).click().run()
        c(progress_of(order).get(ids[0], {}).get("action") == "saved" and state(at, "ptr") == 1,
          "K клавиша через ≥ 2 с → сохранено, переход к следующему")
        for _ in range(3):
            fresh(at)
            at.button(key=SAVE_KEY).click().run()
        c(ids[1] not in progress_of(order) and state(at, "ptr") == 1 and len(progress_of(order)) == 1,
          "K повторы клавиши сразу после показа следующего документа → ни одного сохранения (всего одно)")
        a_model = {k: None for k in FORM_KEYS}
        df0 = pio.read_parquet(data)
        a_row = df0.iloc[0]
        a_model.update({"w_sentiment": H.to_int_or_none(a_row["label_sentiment"]),
                        "w_confidence": H.to_int_or_none(a_row["label_confidence"]), "w_actor_ok": "Да"})
        b_before = (df0.iloc[1]["label_sentiment"], df0.iloc[1]["label_topic"], df0.iloc[1]["label_confidence"])
        for k, v in a_model.items():
            at.session_state[k] = v
        at.multiselect(key="w_topics").set_value(H.parse_topics(a_row["label_topic"]))
        at.text_input(key="w_form_doc").set_value(ids[0])
        aged(at)
        at.button(key=SAVE_KEY).click().run()
        df1 = pio.read_parquet(data)
        b_after = (df1.iloc[1]["label_sentiment"], df1.iloc[1]["label_topic"], df1.iloc[1]["label_confidence"])
        c(b_after == b_before and ids[1] not in progress_of(order) and "форма относится к документу" in messages(at),
          "K клавиша с формой прошлого документа (≥ 2 с) → отклонено проверкой формы, B не тронут")
        fresh(at)
        at.button(key=UNCH_KEY).click().run()
        c(ids[1] not in progress_of(order) and "Enter" in messages(at), "K Shift+Enter через < 2 с → отклонено с сообщением")
        aged(at)
        at.button(key=UNCH_KEY).click().run()
        c(progress_of(order).get(ids[1], {}).get("action") == "unchanged" and state(at, "ptr") == 2,
          "K Shift+Enter через ≥ 2 с → «без изменений», переход")
        fresh(at)
        at.button(key="nav_save").click().run()
        c(progress_of(order).get(ids[2], {}).get("action") == "saved", "K мышь («Сохранить») — без ограничения 2 с")
    return ok


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR, FAILURES, QUIET
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="ui_save_hotkey_"))
    FAILURES.clear()
    print("=" * 78)
    print("annotation_ui: горячая клавиша сохранения")
    print("=" * 78)
    node = shutil.which("node")
    print("\n[J] JS клавиши (node)")
    if node:
        j_cases(lambda: H.save_hotkey_js(SAVE_KEY, UNCH_KEY))
        ui_map = getattr(H, "BLIND_UI_HOTKEYS", None)
        check(ui_map is not None and "enter" not in ui_map and H.BLIND_HOTKEYS.get("enter") == "nav_save",
              "J карта цифр слепого интерфейса без Enter; BLIND_HOTKEYS (пакет второго разметчика) не изменён")
    elif ud.full_run():
        check(False, f"{OWNER} J: needs node on PATH")
    else:
        print(f"  [NOT RUN] {OWNER} J: needs node on PATH (system program, not in git)")
    print("\n[K] настоящий интерфейс")
    k_cases(UI_SCRIPT, case_dir("k"))
    print("\n[N] мутанты")
    mutants = []
    if node and hasattr(H, "save_hotkey_js"):
        base = H.save_hotkey_js(SAVE_KEY, UNCH_KEY)
        mutants += [("снята проверка repeat", base, "if (e.repeat)", "if (false)", "J"),
                    ("снята проверка полей ввода", base, "if (tag === 'input' || tag === 'textarea'", "if (false && (tag", "J")]
    src = UI_SCRIPT.read_text(encoding="utf-8")
    mutants.append(("снято правило 2 с", src, "    if dt < HOTKEY_MIN_SECONDS:", "    if False:", "K"))
    for name, text, anchor, repl, case in mutants:
        if text.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {text.count(anchor)} раз, нужен 1")
            continue
        saved_failures, FAILURES, QUIET = FAILURES, [], True
        try:
            mutated = text.replace(anchor, repl)
            if repl == "if (false && (tag":
                mutated = mutated.replace("(t && t.isContentEditable)) return;", "(t && t.isContentEditable))) return;", 1)
            if case == "J":
                caught = not j_cases(lambda m=mutated: m)
            else:
                d = case_dir("mut_k")
                mut = d / "annotation_ui_mut.py"
                mut.write_text(mutated, encoding="utf-8")
                run_dir = d / "run"
                run_dir.mkdir()
                caught = not k_cases(mut, run_dir)
        finally:
            FAILURES, QUIET = saved_failures, False
        check(caught, f"мутант «{name}» пойман группой {case}")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_annotation_ui_save_hotkey(tmp_path: Path) -> None:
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
