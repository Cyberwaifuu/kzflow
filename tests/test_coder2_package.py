# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import ast
import csv
import io
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    import coder2_package as cp  # noqa: E402
except ImportError:
    cp = None

FAILURES: list[str] = []
ITEM_KEYS_LITERAL = ("id", "text", "date", "word_count", "is_comment")
CALIB_KEYS_LITERAL = ("id", "text", "date", "word_count", "is_comment", "kind", "context")
TOPICS_LITERAL = ["currency", "inflation", "tariffs", "fuel", "taxes", "pensions", "wages", "policy_rate", "other",
                  "off_topic"]
# annotation_helpers.BLIND_HOTKEYS + BLIND_PRESET_HOTKEYS, переписанные вручную:
# клавиша -> [поле, значение]; пресет - [preset, имя].
HOTKEYS_LITERAL = {"1": ["sentiment", 1], "2": ["sentiment", 0], "3": ["sentiment", -1],
                   "4": ["confidence", 1], "5": ["confidence", 2], "6": ["confidence", 3],
                   "y": ["codeswitching", "yes"], "n": ["codeswitching", "no"], "enter": ["save", None],
                   "0": ["preset", "A"], "9": ["preset", "B"]}
# annotation_helpers.BLIND_PRESETS, переписанные вручную.
PRESETS_LITERAL = {"A": {"sentiment": 0, "topics": ["off_topic"], "confidence": 3},
                   "B": {"sentiment": 0, "topics": ["off_topic"], "confidence": 2}}
# Физическая клавиша (KeyboardEvent.code, раскладка не важна) -> клавиша интерфейса.
CODES_LITERAL = {"Digit1": "1", "Digit2": "2", "Digit3": "3", "Digit4": "4", "Digit5": "5", "Digit6": "6",
                 "Digit9": "9", "Digit0": "0", "Numpad1": "1", "Numpad2": "2", "Numpad3": "3", "Numpad4": "4",
                 "Numpad5": "5", "Numpad6": "6", "Numpad9": "9", "Numpad0": "0", "KeyY": "y", "KeyN": "n",
                 "Enter": "enter", "NumpadEnter": "enter"}
TRICKY = ["Текст </script><script>alert(1)</script> конец", "<!-- комментарий --> и </SCRIPT >",
          "строка разделитель", "Windows\r\nперевод строки", "нуль\x00символ", 'кавычки " и \\ слэш',
          "Қазақ тілі: әғқңөұүһі 😡👍"]
SENTINELS = ("@SENTINEL_CHANNEL", "UH_SENTINEL_123", "STRATUM_SENTINEL", "OWNER_NOTE_SENTINEL", "W2-0042",
             "0.987654", "sabina")


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def pass2_like(n: int = 7) -> pd.DataFrame:
    """Строки второго прохода с лишними колонками и заполненными метками первого прохода."""
    texts = (TRICKY * 2)[:n]
    return pd.DataFrame({
        "doc_id": [f"K2-{i + 1:03d}" for i in range(n)], "text": texts, "date": "2026-03-15",
        "word_count": [len(t.split()) for t in texts], "is_comment": [i % 3 == 0 for i in range(n)],
        "label_sentiment": 1, "label_topic": '["inflation"]', "notes": "OWNER_NOTE_SENTINEL", "labeled_by": "sabina",
        "channel_or_portal": "@SENTINEL_CHANNEL", "user_hash": "UH_SENTINEL_123", "stratum": "STRATUM_SENTINEL",
        "p_on_topic": 0.987654, "item_id": "W2-0042",
    })


def p1_whitelist() -> None:
    items = cp.package_items(pass2_like())
    check(all(tuple(it) == ITEM_KEYS_LITERAL for it in items), f"ключи документа: {tuple(items[0])}")
    html = cp.render_html("kappa", items)
    leaked = [s for s in SENTINELS if s in html]
    check(not leaked, f"в HTML нет канала, user_hash, страты, p, меток и примечаний 1-го прохода, W2-id (утекло: {leaked})")
    check([it["id"] for it in items] == [f"K2-{i:03d}" for i in range(1, 8)]
          and isinstance(items[0]["word_count"], int) and isinstance(items[0]["is_comment"], bool),
          "id по порядку; word_count — int, is_comment — bool")


def p2_block() -> None:
    items = cp.package_items(pass2_like())
    html = cp.render_html("kappa", items)
    block = cp.extract_block(html, "items")
    check(json.loads(block) == items, "блок документов извлекается из HTML без потерь (</script>, <!--, U+2028, CRLF, NUL)")
    check("<" not in block and "\r" not in block, "в блоке нет «<» и CR (HTML-парсер их не тронет)")
    check(cp.block_sha256(block) == hashlib.sha256(block.encode("utf-8")).hexdigest(),
          "хэш пакета = sha256 байтов блока (hashlib)")
    check(len(re.findall(r'<script type="application/json" id="items">', html)) == 1, "блок документов ровно один")


def synth_wave2():
    import wave2_labelling as wl
    n = 24
    key = pd.DataFrame({"doc_id": [f"tgpost_@a:{i}" if i % 4 else f"tgcomment_@a:{i}" for i in range(n)]})
    key["order"] = np.random.default_rng(2).permutation(n)
    rows = pd.DataFrame({"doc_id": key["doc_id"], "text": [f"Текст {i}" for i in range(n)],
                         "date": "2026-03-14T20:30:00+00:00", "word_count": 2,
                         "source": ["telegram_comment" if d.startswith("tgcomment") else "telegram_post"
                                    for d in key["doc_id"]]})
    gold = pd.DataFrame({"doc_id": ["u1", "u2"], "doc_id_v3": ["tgpost_@g:1", "tgcomment_@g:2"],
                         "text": ["Золото 1", "Золото 2"], "date": "2026-02-01T10:00:00+00:00", "word_count": 2})
    labelling, items = wl.build_items(key, rows, gold, ["u1", "u2"], "full", seed=3)
    return labelling, items


def p3_order() -> None:
    labelling, items = synth_wave2()
    w2 = items[items["kind"] == "wave2"]
    kappa = w2["source_id"].iloc[[9, 1, 15, 4]].tolist()            # порядок списка - не порядок разметки
    labelling.loc[labelling.index[:5], "label_sentiment"] = -1       # первый проход что-то разметил
    rows, mapping = cp.kappa_rows(labelling, items, kappa)
    expected_items = items[items["source_id"].isin(kappa)].sort_values("position")["item_id"].tolist()
    pkg = cp.package_items(rows)
    by_item = labelling.set_index("doc_id")
    check([it["id"] for it in pkg] == ["K2-001", "K2-002", "K2-003", "K2-004"]
          and mapping["item_id"].tolist() == expected_items,
          "K2-001…K2-004 в относительном порядке разметки волны 2 (не в порядке списка)")
    check([it["text"] for it in pkg] == by_item.loc[expected_items, "text"].tolist()
          and [it["date"] for it in pkg] == by_item.loc[expected_items, "date"].tolist(),
          "текст и дата = файлу разметки (тот же вид, что в слепом интерфейсе)")


UI_CONSTANT_NAMES = ("SENT_LABELS", "CONF_LABELS", "CS_LABELS", "SAVE_LABEL", "PRESET_LABELS")


def ui_source() -> str:
    return (PROJECT_ROOT / "scripts" / "annotation_ui.py").read_text(encoding="utf-8")


def ui_constants() -> dict:
    """UI_CONSTANT_NAMES из исходника annotation_ui.py (без импорта)."""
    tree = ast.parse(ui_source())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in UI_CONSTANT_NAMES:
                found[name] = ast.literal_eval(node.value)
    return found


def p4_parity() -> None:
    ui = ui_constants()
    cfg = cp.tool_config("kappa")
    check(len(ui) == len(UI_CONSTANT_NAMES), f"константы интерфейса найдены в исходнике: {sorted(ui)}")
    check({int(k): v for k, v in cfg["sentiment_labels"].items()} == ui.get("SENT_LABELS")
          and {int(k): v for k, v in cfg["confidence_labels"].items()} == ui.get("CONF_LABELS")
          and cfg["cs_labels"] == ui.get("CS_LABELS") and cfg["save_label"] == ui.get("SAVE_LABEL"),
          "подписи тональности, уверенности, code-switching и сохранения = слепому интерфейсу")
    check(cfg["topics"] == TOPICS_LITERAL and cfg["topic_labels"] == cp.H.TOPIC_LABELS_RU,
          "темы: тот же список и подписи")
    check(cfg["hotkeys"] == HOTKEYS_LITERAL, f"клавиши = BLIND_HOTKEYS + BLIND_PRESET_HOTKEYS: {cfg['hotkeys']}")
    check(cfg["presets"] == PRESETS_LITERAL and list(cfg["presets"]) == ["A", "B"],
          f"пресеты = BLIND_PRESETS (литерал): {cfg['presets']}")
    check(cfg["preset_labels"] == ui.get("PRESET_LABELS") and f'st.caption("{cfg["preset_caption"]}")' in ui_source(),
          "подписи пресетов и подпись над ними = слепому интерфейсу")
    check(cfg["tool_version"] == "coder2-tool 1.2", f"версия инструмента: {cfg['tool_version']}")
    html = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    check(json.loads(cp.extract_block(html, "config")) == cfg, "конфигурация встроена в HTML как есть")


def uid(*names: str) -> set[str]:
    """Синтетические uuid золота: длинные, чтобы не совпасть с подстрокой HTML."""
    return {f"uuid-{n}-synthetic" for n in names}


def gold_like() -> pd.DataFrame:
    """(uuid, v3, слой, тема, тональность, текст) -> в пуле калибровки?"""
    import build_wave2_sample as bws
    rereview_v3 = bws.REREVIEW[0][0]
    rows = [
        ("c01", "tgcomment_@x:1", "mass", "inflation", -1, "Цены в Казахстане растут", True),
        ("c02", "tgcomment_@x:2", "mass", "wages", 0, "Зарплаты в Алматы", True),
        ("c03", "tgpost_@x:3", "blogger", "currency", 0, "Курс тенге", True),
        ("c04", "tgcomment_@x:4", "mass", "taxes", -1, "Налоги в РК опять", True),
        ("c05", "tgpost_@x:5", "blogger", "pensions", 0, "ЕНПФ в Казахстане", True),
        ("c06", "tgcomment_@x:6", "mass", "inflation", 0, "Тенге и цены, дрейф", False),     # дрейф
        ("c07", "tgcomment_@x:7", "mass", "inflation", 0, "Тенге и цены, список v1.1", False),  # T1
        ("c08", rereview_v3, "mass", "inflation", 0, "Тенге и цены, re-review", False),         # T2
        ("c09", "tgcomment_@x:9", "mass", "inflation", -1, "Эти СМИ врут про тенге", False),    # «СМИ»
        ("c10", "tgcomment_@x:10", "mass", "other", 0, "Отопление в Астане", False),           # (a)
        ("c11", "tgcomment_@x:11", "mass", "other", 0, "Круизы в США", False),                 # (b)
        ("c12", "tgcomment_@x:12", "mass", "other", 0, "KEGOC в РК", False),                   # (c)
        ("c13", "tgcomment_@x:13", "mass", "other", 0, "Добыча нефти в Казахстане", False),    # (d)
        ("c14", "tgpost_@x:14", "government", "other", 1, "Министр заявил: бюджет РК вырастет", False),  # (e)
        ("c15", "tgcomment_@x:15", "government", "inflation", 0, "Наши СМИ пишут: тенге", True),  # gov: не «СМИ»-5
    ]
    rows += [(f"o{i:02d}", f"tgcomment_@y:{i}", "mass", "off_topic", 0, f"Футбол {i}", True) for i in range(8)]
    rows += [("o90", "tgcomment_@y:90", "mass", "off_topic", 0, "Футбол дрейф", False)]
    return pd.DataFrame({
        "doc_id": [f"uuid-{r[0]}-synthetic" for r in rows], "doc_id_v3": [r[1] for r in rows], "actor_type": [r[2] for r in rows],
        "label_topic": [json.dumps([r[3]]) for r in rows], "label_sentiment": [r[4] for r in rows],
        "text": [r[5] for r in rows], "date": "2026-02-01T21:00:00+00:00", "word_count": 4,
        "language": "ru", "label_confidence": 3, "expected": [r[6] for r in rows],
    })


def p5_calibration() -> None:
    gold = gold_like()
    flags = cp.calibration_flags(gold, drift_ids=uid("c06", "o90"), listed=uid("c07"))
    eligible = gold.loc[gold["expected"], "doc_id"].tolist()
    pool = gold.loc[~flags.any(axis=1).to_numpy(), "doc_id"].tolist()
    check(pool == eligible, f"пул калибровки = ожидаемому вручную (лишние {sorted(set(pool) - set(eligible))}, "
                            f"не хватает {sorted(set(eligible) - set(pool))})")
    a = cp.select_calibration(gold, flags, seed=11, n_on=5, n_off=5)
    b = cp.select_calibration(gold, flags, seed=11, n_on=5, n_off=5)
    topic = gold.set_index("doc_id").loc[a, "label_topic"].map(lambda v: json.loads(v)[0])
    check(a == b and len(set(a)) == 10 and set(a) <= set(eligible)
          and int((topic != "off_topic").sum()) == 5 and int((topic == "off_topic").sum()) == 5,
          "отбор: 5 on-topic + 5 off-topic только из пула; тот же seed — тот же отбор")
    on_pos = [i for i, t in enumerate(topic) if t != "off_topic"]
    check(on_pos != [0, 1, 2, 3, 4], "порядок показа перемешан (on-topic не идут блоком первыми)")


def p6_smi() -> None:
    frame = pd.DataFrame({"actor_type": ["mass", "mass", "mass", "government", "blogger", "mass"],
                          "text": ["Эти СМИ врут", "смирение и смиренность", "СМИ, опечатка в цифре",
                                   "Наши СМИ пишут", "сми.", None]})
    check(cp.smi_only(frame).tolist() == [True, False, False, False, True, False],
          "«СМИ»-5: сми\\b на кириллице (re), не gov, без других альтернатив R2; None — нет")
    import wave2_labelling as wl
    gold = wl.load_gold()
    hits = (gold["actor_type"] != "government").to_numpy() & wl.matches(gold["text"].fillna("").astype(str),
                                                                       cp.R2_PATTERN)
    check(int(hits.sum()) == 29 and int(cp.smi_only(gold).sum()) == 5,
          f"золото: R2 = 29, «СМИ»-5 = 5 (docs/RE2_AUDIT_2026-10-05.md): {int(hits.sum())}, "
          f"{int(cp.smi_only(gold).sum())}")


def p7_examples() -> None:
    md = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    ex = cp.CODEBOOK_EXAMPLES
    check(2 <= len(ex) <= 3 and all(re.fullmatch(r"EX-\d", e["id"]) for e in ex), f"примеров кодбука: {len(ex)}")
    check(all(e["text"] in md for e in ex), "текст каждого примера дословно есть в docs/annotation_guidelines.md")
    check(any(e["sentiment"] == 1 for e in ex), "есть пример +1")
    check(any("§3.3" in e["section"] and "госорган" in e["context"] and "должностн" in e["context"] for e in ex),
          "есть прямая речь должностного лица в канале госоргана (§3.3)")
    check(all("пример кодбука" in e["context"].lower() for e in ex), "каждый помечен «пример кодбука»")


def p8_calibration_html() -> None:
    gold = gold_like()
    flags = cp.calibration_flags(gold, drift_ids=uid("c06", "o90"), listed=uid("c07"))
    sel = cp.select_calibration(gold, flags, seed=11, n_on=5, n_off=5)
    items, answers = cp.calibration_payload(gold, sel)
    html = cp.render_html("calibration", items, answers)
    ids = [it["id"] for it in items]
    n_ex = len(cp.CODEBOOK_EXAMPLES)
    check(ids == [e["id"] for e in cp.CODEBOOK_EXAMPLES] + [f"T-{i:02d}" for i in range(1, 11)],
          f"сначала примеры кодбука, затем T-01…T-10: {ids[:n_ex + 1]}…")
    check(all(tuple(it) == CALIB_KEYS_LITERAL for it in items)
          and [it["kind"] for it in items] == ["example"] * n_ex + ["gold"] * 10,
          "ключи документа калибровки; вид example / gold")
    g = gold.set_index("doc_id")
    ok = all(answers[f"T-{i + 1:02d}"]["sentiment"] == int(g.loc[d, "label_sentiment"])
             and answers[f"T-{i + 1:02d}"]["topics"] == json.loads(g.loc[d, "label_topic"])
             and answers[f"T-{i + 1:02d}"]["source"] == "gold" for i, d in enumerate(sel))
    check(ok and set(answers) == set(ids), "ответы T-NN = метки золота по порядку; ответ есть у каждого документа")
    check(json.loads(cp.extract_block(html, "answers")) == answers
          and "sentiment" not in cp.extract_block(html, "items"), "ответы — отдельный блок, в блоке документов их нет")
    leaked = [u for u in gold["doc_id"].tolist() + gold["doc_id_v3"].tolist() if u in html]
    check(not leaked, f"uuid и doc_id_v3 золота в HTML нет ({leaked[:3]})")
    check(items[n_ex]["date"] == "2026-02-02", "дата — по Астане (21:00 UTC → следующий день)")
    kappa_html = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    check(cp.extract_block(kappa_html, "answers") == "null", "у каппы блок ответов = null")


def p9_write_once() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pkg" / "a.html"
        first = cp.write_once("<html>1</html>", path)
        same = cp.write_once("<html>1</html>", path)
        refused = raises(lambda: cp.write_once("<html>2</html>", path), SystemExit)
        check(first == "written" and same == "unchanged" and refused
              and path.read_text(encoding="utf-8") == "<html>1</html>",
              "запись один раз: тот же текст — без изменений, другой — отказ, файл цел")


def p10_commitment() -> None:
    import build_wave2_sample as bws
    lines = ["a", "b", "c"]
    sealed = {"nonce": "00ff", "doc_ids": lines}
    sha = bws.commitment("00ff", lines)
    check(cp.verify_commitment(sealed, "doc_ids", sha), "запечатанный список сходится с регистрацией")
    check(not cp.verify_commitment({"nonce": "00ff", "doc_ids": ["a", "b", "x"]}, "doc_ids", sha),
          "отр. контроль: подменённая строка — хэш не сходится")


def p11_guidelines() -> None:
    md = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    html = cp.guidelines_html(md)
    n_tables = len(re.findall(r"^\|[ :|-]*---", md, flags=re.MULTILINE))
    n_h2 = len(re.findall(r"^## ", md, flags=re.MULTILINE))
    check(html.count("<table") == n_tables and n_tables > 0, f"таблиц в HTML = в markdown ({n_tables})")
    check(html.count("<h2") == n_h2 and "1.2" in html and "<meta charset=\"utf-8\">" in html,
          f"заголовков ## = {n_h2}; версия 1.2; кодировка utf-8")
    check(cp.raw_html_free(md), "в кодбуке нет сырого HTML: markdown-it глотал бы его без следа в PDF")
    swallowed = cp.guidelines_html("**Версия:** 1.2.3\n\nсюжет, что <id>, где id — номер\n")
    check("id&gt;" not in swallowed and "&lt;id" not in swallowed and "<id>" in swallowed
          and not cp.raw_html_free("сюжет, что <id>, где") and cp.raw_html_free("a < b и 3 > 2"),
          "отр. контроль: «<id>» уходит в HTML как тег (в тексте PDF не виден) — raw_html_free это ловит")


GLOSSARY_CSV = ("word,decision,reason,first_item\n"
                'через,считается,"есть арқылы, обиходное",W2-0123\n'
                "бюджет,не считается,заимствование,W2-0456\n")


def p12_glossary() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cs_glossary.csv"
        path.write_bytes(GLOSSARY_CSV.encode("utf-8"))
        snap = cp.glossary_snapshot(path)
        check(snap.rows == [{"word": "через", "decision": "считается", "reason": "есть арқылы, обиходное"},
                            {"word": "бюджет", "decision": "не считается", "reason": "заимствование"}],
              "снимок: три колонки, порядок файла, запятая в причине цела")
        parsed = list(csv.reader(io.StringIO(snap.text)))
        check(parsed == [["word", "decision", "reason"], ["через", "считается", "есть арқылы, обиходное"],
                         ["бюджет", "не считается", "заимствование"]] and chr(13) not in snap.text
              and snap.sha256 == hashlib.sha256(snap.text.encode("utf-8")).hexdigest()
              and snap.source_sha256 == hashlib.sha256(GLOSSARY_CSV.encode("utf-8")).hexdigest() and snap.n == 2,
              "канонический текст (csv, LF) без first_item; хэш = sha256 текста; хэш исходника и число строк")
        path.write_bytes(GLOSSARY_CSV.replace("W2-0123", "W2-0999").encode("utf-8"))
        same = cp.glossary_snapshot(path).sha256 == snap.sha256
        path.write_bytes(GLOSSARY_CSV.replace("заимствование", "заимствование (газета)").encode("utf-8"))
        changed = cp.glossary_snapshot(path).sha256 != snap.sha256
        check(same and changed, "first_item на хэш снимка не влияет, правка причины — влияет")
        html = cp.render_html("kappa", cp.package_items(pass2_like(2)), glossary=snap.rows)
        check(json.loads(cp.extract_block(html, "glossary")) == snap.rows
              and "W2-0123" not in html and "W2-0456" not in html and "first_item" not in html,
              "в HTML — блок glossary = снимку; W2-id из first_item и имя колонки в файл не попадают")
        path.write_bytes(b"word,decision,reason,first_item\n")
        empty = cp.glossary_snapshot(path)
        html = cp.render_html("kappa", cp.package_items(pass2_like(2)), glossary=empty.rows)
        check(empty.rows == [] and empty.n == 0 and cp.extract_block(html, "glossary") == "[]",
              "только шапка → пустой снимок, блок []")
        path.write_bytes("word,decision|через,считается|".replace("|", chr(10)).encode("utf-8"))
        check(raises(lambda: cp.glossary_snapshot(path), ValueError), "нет колонки reason → ValueError")
        check(raises(lambda: cp.glossary_snapshot(Path(tmp) / "нет.csv"), ValueError), "нет файла → ValueError")
    html = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    check(cp.extract_block(html, "glossary") == "null", "без снимка блок glossary = null")


def p13_replace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "pkg"
        path = folder / "a.html"
        cp.write_once("<html>1</html>", path)
        refused = raises(lambda: cp.write_once("<html>2</html>", path), SystemExit)
        status = cp.write_once("<html>2</html>", path, replace=True)
        check(refused and status == "replaced" and path.read_text(encoding="utf-8") == "<html>2</html>",
              "другой файл: без --replace отказ, с ним — замена")
        stale = folder / "annotation_guidelines_v1.2.pdf"
        stale.write_bytes(b"%PDF old")
        keep = {"a.html", "annotation_guidelines_v1.2.1.pdf"}
        refused = raises(lambda: cp.prepare_folder(folder, keep, replace=False), SystemExit) and stale.exists()
        removed = cp.prepare_folder(folder, keep, replace=True)
        check(refused and removed == ["annotation_guidelines_v1.2.pdf"] and not stale.exists() and path.exists(),
              "устаревший PDF: без --replace отказ (файл цел), с ним — удалён; HTML не тронут")
        foreign = folder / "notes.txt"
        foreign.write_bytes(b"x")
        check(raises(lambda: cp.prepare_folder(folder, keep, replace=True), SystemExit) and foreign.exists(),
              "чужой файл в папке пакета → отказ даже с --replace, файл цел")
        check(cp.prepare_folder(Path(tmp) / "нет_папки", keep, replace=False) == [], "нет папки → нечего удалять")


# Пакеты второго разметчика (каппа 2026-10-18, калибровка) собраны из кодбука v1.2.3: blob этого коммита,
# SHA-256 = guidelines_md_sha256 манифеста пакета каппы (переписано вручную). Рабочий кодбук с 2026-10-19 - v1.3.
PACKAGE_CODEBOOK_COMMIT = "9ea514f7dea7fd79c2ed66125473d9aae15649bd"
PACKAGE_CODEBOOK_SHA256 = "c87b5482e4586252543039972204ea4e4dbb2d2e3eb7d1497b87473f152e714a"


def package_codebook() -> str:
    """Кодбук, из которого собраны пакеты: docs/annotation_guidelines.md на PACKAGE_CODEBOOK_COMMIT (байты blob)."""
    import subprocess
    raw = subprocess.run(["git", "-C", str(PROJECT_ROOT), "cat-file", "blob",
                          f"{PACKAGE_CODEBOOK_COMMIT}:docs/annotation_guidelines.md"], capture_output=True, check=True).stdout
    if hashlib.sha256(raw).hexdigest() != PACKAGE_CODEBOOK_SHA256:
        raise AssertionError("кодбук пакета: SHA-256 blob ≠ записанному")
    return raw.decode("utf-8")


def p14_codebook() -> None:
    md = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    pkg_md = package_codebook()
    check(cp.codebook_version(pkg_md) == "1.2.3" and cp.guidelines_pdf_name("1.2.3") == "annotation_guidelines_v1.2.3.pdf",
          f"версия кодбука пакета (git {PACKAGE_CODEBOOK_COMMIT[:7]}, SHA-256 = манифесту) {cp.codebook_version(pkg_md)!r}; "
          f"имя PDF по версии")
    sec8 = md[md.index("## 8."):md.index("## 9.")]
    app_a = md[md.index("## Приложение А"):md.index("## Приложение Б")]
    check("v1.2.1" in sec8 and "историческ" in sec8 and "v1.2.1" in app_a and "4–5" in app_a
          and "| 2026-10-11 | 1.2.1 |" in md, "редакционные примечания v1.2.1 к §8 и Приложению А, строка журнала")
    sec32 = md[md.index("### 3.2."):md.index("### 3.3.")]
    sec6 = md[md.index("## 6."):md.index("## 7.")]
    low = next(line for line in sec6.splitlines() if line.startswith("| **1 (low)**"))
    check("#ирония" in sec32 and "Confidence: 1" not in sec32 and "§6" in sec32 and "сарказм" not in low.lower()
          and "| 2026-10-12 | 1.2.2 |" in md,
          "v1.2.2: §3.2 — тег #ирония, без «сарказм → уверенность 1», ссылка на §6; в §6 сарказма нет среди причин 1")
    check(raises(lambda: cp.codebook_version("# без версии"), ValueError), "нет строки «Версия» → ValueError")
    heads = re.findall(r"^### (3\.1[0-2])\. ", pkg_md, flags=re.MULTILINE)
    sec33 = pkg_md[pkg_md.index("### 3.3."):pkg_md.index("### 3.4.")]
    check(heads == ["3.10", "3.11", "3.12"] and "OFFICIAL_QUOTE:+1" in sec33 and "OFFICIAL_QUOTE:-1" in sec33
          and "#неприемлемо" in pkg_md[pkg_md.index("### 3.12."):pkg_md.index("## 4.")] and "| 2026-10-16 | 1.2.3 |" in pkg_md,
          "кодбук пакета, v1.2.3: разделы §3.10–§3.12, тег OFFICIAL_QUOTE в §3.3, #неприемлемо в §3.12, строка журнала")
    fuel_row = next(line for line in pkg_md.splitlines() if line.startswith("| `fuel` |"))
    sec310 = pkg_md[pkg_md.index("### 3.10."):pkg_md.index("### 3.11.")]
    sec311 = pkg_md[pkg_md.index("### 3.11."):pkg_md.index("### 3.12.")]
    no_line = next((line for line in sec33.splitlines() if line.startswith("- **тег не ставится**")), "")
    check("Изменение относительно v1.2" in sec33 and "депутаты" in no_line and "иностранные должностные лица" in no_line
          and "Национальный банк" in sec33 and "оптовые" in fuel_row and "аграриев" in fuel_row
          and "цена на заправке" not in pkg_md and "один экономический пункт" in sec310 and "По желанию" in sec311,
          "кодбук пакета, решения 2026-10-16: (e) расширено с записью изменения, список «кто говорит», fuel в объёме "
          "v1.1, дайджест, пометка «тот же сюжет» по желанию")
    check("неполный контекст" not in low.lower() and "Любой внимательный разметчик" in sec6
          and "Другой разметчик мог бы разумно решить иначе" in sec6,
          "v1.2.3: §6 — определения уровней уверенности, «неполный контекст» убран из причин 1")
    # Конфигурация HTML берёт версию из кодбука, из которого собирается пакет: подставлен кодбук пакета.
    with tempfile.TemporaryDirectory() as tmp:
        pkg_path = Path(tmp) / "annotation_guidelines.md"
        pkg_path.write_text(pkg_md, encoding="utf-8")
        with mock.patch.object(cp, "GUIDELINES_MD", pkg_path):
            pkg_cfg = cp.tool_config("kappa")["codebook_version"]
    check(pkg_cfg == "1.2.3", f"версия кодбука пакета — в конфигурации HTML ({pkg_cfg!r})")
    page = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    check("#ирония" in page and "уверенность 1 (§3.2)" not in page and "сомнения: сарказм" not in page,
          "краткий кодбук в HTML: тег #ирония, сарказм не ведёт к уверенности 1")
    check(all(s in page for s in ("OFFICIAL_QUOTE", "#неприемлемо", "§3.10"))
          and "любой внимательный разметчик" in page.lower() and "неполный контекст" not in page.lower()
          and "депутаты" in page and "оптовые" in page and "цена на заправке" not in page,
          "краткий кодбук в HTML — v1.2.3: OFFICIAL_QUOTE, #неприемлемо, уверенность, §3.10")


def codes_cover(cfg: dict) -> bool:
    """Каждая клавиша достижима по физическому коду, и каждый код ведёт к клавише."""
    return set(cfg["hotkey_codes"].values()) == set(cfg["hotkeys"])


def p15_physical_keys() -> None:
    cfg = cp.tool_config("kappa")
    check(cfg["hotkey_codes"] == CODES_LITERAL, f"физические коды клавиш = литералу: {cfg['hotkey_codes']}")
    check(codes_cover(cfg), "у каждой клавиши есть физический код, кодов без клавиши нет")
    check(raises(lambda: cp.physical_codes(["ж"]), ValueError) and raises(lambda: cp.physical_codes(["f1"]), ValueError)
          and raises(lambda: cp.physical_codes(["Y"]), ValueError),
          "клавиша без физического кода (кириллица, F1, заглавная) → ValueError")
    check(cp.physical_codes([]) == {}, "нет клавиш → нет кодов")
    preset_hotkeys = dict(cp.H.BLIND_PRESET_HOTKEYS)
    try:
        cp.H.BLIND_PRESET_HOTKEYS["ж"] = "btn_preset_A"
        refused = raises(lambda: cp.tool_config("kappa"), ValueError)
    finally:
        cp.H.BLIND_PRESET_HOTKEYS.clear()
        cp.H.BLIND_PRESET_HOTKEYS.update(preset_hotkeys)
    check(refused, "пресет на клавише без физического кода → сборка отказывает")


def p16_codebook_ids_and_saving() -> None:
    md = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    check(cp.free_of_item_ids(md), "в кодбуке нет W2-id (PDF кодбука уходит в пакет каппы)")
    check(not cp.free_of_item_ids("пример (W2-0174)") and not cp.free_of_item_ids("K2-007 и W2-1502")
          and cp.free_of_item_ids("W2 и K2-007"), "W2-id в тексте → False; K2-id и «W2» без номера — не W2-id")
    cfg = cp.tool_config("kappa")
    check(cfg["remind_every"] == 25, f"напоминание каждые 25 документов: {cfg['remind_every']}")
    page = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    check("Сохранить прогресс в файл" in page and "Восстановить из файла" in page and 'id="reminder"' in page,
          "в HTML — кнопки «Сохранить прогресс в файл», «Восстановить из файла» и блок напоминания")


def replacement_case(flag_eligible: bool = False) -> dict:
    """18 документов, 3 блока по 6; в блоке 1: каппа K, отмеченный F, дрейф D, калибровка C,
    дубль текста другой каппы U и единственный подходящий E."""
    key = pd.DataFrame({"doc_id": [f"d{i:02d}" for i in range(18)], "order": list(range(18))})
    texts = {d: f"текст {d}" for d in key["doc_id"]}
    texts["d10"] = "Тарифы  РАСТУТ"                       # U: тот же текст, что у каппы d14
    texts["d14"] = "тарифы растут"
    kappa = ["d00", "d07", "d14"]                          # по одному на блок
    flagged = {"d07", "d08"} | ({"d11"} if flag_eligible else set())
    return {"key": key, "kappa": kappa, "flagged": flagged, "drift": {"d06"}, "calib": {"d09"}, "texts": texts}


def p17_replacement() -> None:
    c = replacement_case()
    final, pairs = cp.replace_unsuitable(c["key"], c["kappa"], c["flagged"], c["drift"], c["calib"], c["texts"], seed=5)
    check(pairs == [("d07", "d11")] and final == ["d00", "d11", "d14"],
          f"замена: отмеченный d07 → единственный подходящий d11 того же блока, остальные на месте: {pairs}")
    again = cp.replace_unsuitable(c["key"], c["kappa"], c["flagged"], c["drift"], c["calib"], c["texts"], seed=5)
    check(again == (final, pairs), "тот же seed — та же замена")
    same, none = cp.replace_unsuitable(c["key"], c["kappa"], set(), c["drift"], c["calib"], c["texts"])
    check(same == c["kappa"] and none == [], "ничего не отмечено → список без изменений")
    c = replacement_case(flag_eligible=True)
    check(raises(lambda: cp.replace_unsuitable(c["key"], c["kappa"], c["flagged"], c["drift"], c["calib"],
                                               c["texts"]), ValueError),
          "в блоке не осталось подходящего (E тоже отмечен) → ValueError")
    check(raises(lambda: cp.replace_unsuitable(c["key"], ["d00", "x99", "d14"], set(), set(), set(), c["texts"]),
                 ValueError), "документа каппы нет в выборке → ValueError")
    flags = cp.unsuitable(["Расстрелять их всех", "Цены растут", "школьница и интим", None, "Обычный текст"],
                          ["", "", "", "", "#неприемлемо: см. текст"])
    check(flags.tolist() == [True, False, True, False, True], "словарь S/V и тег #неприемлемо в примечаниях")


def calib_case() -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """Файл разметки и карта W2 -> документ; ожидаемый пул - EXPECTED_POOL (вручную)."""
    rows = {
        1: ("Погода в Астане", 0, '["off_topic"]', 3, False, ""),
        2: ("Тарифы растут", -1, '["tariffs"]', 3, True, ""),                # каппа
        3: ("Золото дрейфа", 0, '["off_topic"]', 3, True, ""),               # дрейф
        4: ("Расстрелять их всех", -1, '["other"]', 3, True, ""),            # неприемлемо (словарь)
        5: ("Курс тенге", 0, '["currency"]', 3, False, ""),                  # список перепроверки
        6: ("Непонятно что", 0, '["off_topic"]', 1, True, ""),               # уверенность 1
        7: ("тарифы  РАСТУТ", -1, '["tariffs"]', 3, True, ""),               # дубль текста каппы
        8: ("Обычный текст", 0, '["off_topic"]', 3, True, "#неприемлемо"),   # тег автора
        9: ("Энергосистема работает стабильно", 0, '["other"]', 3, False, ""),        # 4
        10: ("Опять акимат решил за нас", -1, '["other"]', 2, True, ""),             # 5
        11: ("Открыт новый рейс в Стамбул", 0, '["off_topic"]', 3, False, ""),       # 8
        12: ("Хищение бюджетных средств", -1, '["other"]', 3, False, ""),            # 9
        13: ("Новости:\n• футбол\n• погода\n• концерт", 0, '["off_topic"]', 3, False, ""),  # 12
        14: ("Котик спит", 0, '["off_topic"]', 3, True, ""),
        15: ("Ну и ладно", 0, '["off_topic"]', 2, True, ""),
        16: ("Не размечен", None, None, None, True, ""),
        17: ("Красивый закат", 0, '["off_topic"]', 3, True, ""),
        18: ("Спасибо за фото", 0, '["off_topic"]', 3, True, ""),             # тоже в списке перепроверки
        19: ("Где это?", 0, '["off_topic"]', 2, True, ""),
        20: ("Урожай в этом году рекордный", 0, '["other"]', 3, False, ""),          # 4, второй кандидат
        21: ("Инфляция ускорилась до 12 %", 0, '["inflation"]', 3, False, ""),
        22: ("Зарплаты учителей выросли", 1, '["wages"]', 3, True, ""),
        23: ("Курс тенге упал", -1, '["currency"]', 2, True, ""),
        24: ("Пенсии проиндексируют на 8 %", 0, '["pensions"]', 3, False, ""),
    }
    ids = [f"W2-{i:04d}" for i in rows]
    labelling = pd.DataFrame({"doc_id": ids, "text": [r[0] for r in rows.values()],
                              "label_sentiment": pd.array([r[1] for r in rows.values()], dtype="Int64"),
                              "label_topic": [r[2] for r in rows.values()],
                              "label_confidence": pd.array([r[3] for r in rows.values()], dtype="Int64"),
                              "is_comment": [r[4] for r in rows.values()], "notes": [r[5] for r in rows.values()],
                              "word_count": 3, "label_codeswitching": None})
    items = pd.DataFrame({"item_id": ids, "kind": ["drift" if i == "W2-0003" else "wave2" for i in ids],
                          "source_id": [f"src{i:02d}" for i in rows], "position": range(len(ids))})
    return labelling, items, {"src02"}


EXPECTED_POOL = ["W2-0001", "W2-0009", "W2-0010", "W2-0011", "W2-0012", "W2-0013", "W2-0014", "W2-0015", "W2-0017",
                 "W2-0019", "W2-0020", "W2-0021", "W2-0022", "W2-0023", "W2-0024"]
KEEP = {"W2-0001": "2", "W2-0009": "4", "W2-0010": "5", "W2-0011": "8", "W2-0012": "9"}
# on-topic пула (по метке) без оставленных: ровно пять - перебор обязан взять именно их
ON_TOPIC_REST = {"W2-0020", "W2-0021", "W2-0022", "W2-0023", "W2-0024"}


def p18_wave2_calibration() -> None:
    labelling, items, kappa = calib_case()
    pool = cp.wave2_calibration_pool(labelling, items, kappa)
    check(pool["doc_id"].tolist() == EXPECTED_POOL,
          f"пул: без каппы, дрейфа, неприемлемых (словарь и тег), перепроверки, уверенности 1, дубля текста каппы, "
          f"неразмеченных (лишние {sorted(set(pool['doc_id']) - set(EXPECTED_POOL))}, "
          f"нет {sorted(set(EXPECTED_POOL) - set(pool['doc_id']))})")
    chosen = cp.select_wave2_calibration(pool, seed=3)
    by = dict(chosen)
    check(len(chosen) == 10 and len({d for _, d in chosen}) == 10 and by["5"] == "W2-0010" and by["8"] == "W2-0011"
          and by["9"] == "W2-0012" and by["12"] == "W2-0013" and by["4"] in ("W2-0009", "W2-0020")
          and sum(a == "random" for a, _ in chosen) == 5,
          f"по документу на договорённости 4, 5, 8, 9, 12 из своих кандидатов и 5 случайных: {chosen}")
    check(cp.select_wave2_calibration(pool, seed=3) == chosen, "тот же seed — тот же отбор")
    skipped = dict(cp.select_wave2_calibration(pool, skip={"W2-0009"}, seed=3))
    check(skipped["4"] == "W2-0020", "--skip: пропущенный кандидат заменяется следующим кандидатом той же договорённости")
    check(raises(lambda: cp.select_wave2_calibration(pool, skip={"W2-0009", "W2-0020"}), ValueError),
          "у договорённости не осталось кандидатов → ValueError")
    open12 = cp.select_wave2_calibration(pool, seed=3, uncovered={"12"})
    same_rest = ({a: d for a, d in chosen if a not in ("12", "random")}
                 == {a: d for a, d in open12 if a != "random"})
    check(len(open12) == 10 and "12" not in dict(open12) and sum(a == "random" for a, _ in open12) == 6
          and {d for a, d in chosen if a == "random"} <= {d for a, d in open12 if a == "random"} and same_rest,
          "непокрытая договорённость: её слот — случайный документ, остальные выборы те же (перестановки не сдвинуты)")
    check(raises(lambda: cp.select_wave2_calibration(pool, uncovered={"99"}), ValueError),
          "неизвестная договорённость в uncovered → ValueError")
    cp.check_wave2_calibration([d for _, d in chosen], labelling, items, kappa)
    bad = [x for x in ("W2-0002", "W2-0003", "W2-0004", "W2-0005", "W2-0006", "W2-0007", "W2-0008", "W2-0016")
           if not raises(lambda x=x: cp.check_wave2_calibration(["W2-0001", x], labelling, items, kappa), RuntimeError)]
    check(not bad, f"проверка после отбора ловит каждое исключение напрямую, не по пулу (пропущены: {bad})")
    redrawn = cp.redraw_on_topic(pool, KEEP, n=5, seed=7)
    new = {d for a, d in redrawn if a == "random-on-topic"}
    check(len(redrawn) == 10 and new == ON_TOPIC_REST and {d: a for a, d in redrawn if d in KEEP} == KEEP,
          f"перебор: оставленные на месте, 5 новых — только on-topic пула вне оставленных: {sorted(new)}")
    check(cp.redraw_on_topic(pool, KEEP, n=5, seed=7) == redrawn, "тот же seed — тот же перебор")
    check(raises(lambda: cp.redraw_on_topic(pool, KEEP, n=6, seed=7), ValueError)
          and raises(lambda: cp.redraw_on_topic(pool, {"W2-0002": "5"}, n=1, seed=7), ValueError),
          "on-topic меньше нужного → ValueError; оставленный документ не из пула (каппа) → ValueError")
    check(cp.parse_skips(["W2-0009: не отчёт"]) == {"W2-0009": "не отчёт"}
          and raises(lambda: cp.parse_skips(["W2-0009"]), SystemExit) and raises(lambda: cp.parse_skips(["K2-001:x"]),
                                                                                  SystemExit),
          "--skip: W2-NNNN:причина, без причины или с другим id — отказ")


def p19_lexicon_recorded() -> None:
    text = (PROJECT_ROOT / "docs" / "WAVE2_DECISIONS_2026-10-05.md").read_text(encoding="utf-8")
    block = text[text.index("```text\nMINOR"):]
    recorded = dict(line.split(None, 1) for line in block.splitlines()[1:5])
    code = {"MINOR": cp.UNSUITABLE_MINOR, "SEXUAL": cp.UNSUITABLE_SEXUAL, "CSA": cp.UNSUITABLE_CSA,
            "VIOLENCE": cp.UNSUITABLE_VIOLENCE}
    check(all(recorded.get(k, "").strip() == p.pattern for k, p in code.items()),
          f"словарь в коде дословно = записанному в WAVE2_DECISIONS: "
          f"{[k for k, p in code.items() if recorded.get(k, '').strip() != p.pattern]}")


def p20_story_overlap() -> None:
    texts = ["Нурболға рахмет, ол кооперативті басқарды", "Нурбола Маратовича задержали", "Обычный текст про тенге",
             "Кировское водохранилище обмелело", "Киров көшесінде жөндеу", "Бакалея на углу закрылась",
             "Бакалдың компаниясы үлесін сатып алды", "LRT в Алматы запустят", "LRT в Астане открыли"]
    groups = {"n": [[r"нурбол\w*"]], "kirov": [[r"киров\w*", r"су\s+қойма\w*|водохранилищ\w*"]],
              "bakal": [[r"\bбакал(а|у|ом|е|ды|дың|ға|мен)?\b"]], "lrt": [[r"\blrt\b|\bлрт\b", r"алмат\w*"]]}
    got = {k: cp.overlap_count(texts, g) for k, g in groups.items()}
    check(got == {"n": 2, "kirov": 1, "bakal": 1, "lrt": 1},
          f"пересечение: основы с падежами RU/KZ, группа — все шаблоны в одном тексте; «бакалея» не «Бакал»: {got}")
    check(cp.overlap_count(texts, []) == 0 and cp.overlap_count([], groups["n"]) == 0 and cp.overlap_count([None], groups["n"]) == 0,
          "нет основ / нет текстов / пустой текст → 0")
    check(set(cp.CALIB_OVERLAP) >= {"W2-0710", "W2-0338", "W2-0246", "W2-0706", "W2-0122", "W2-0615", "W2-0343"}
          and all(cp.CALIB_OVERLAP[k] == [] for k in ("W2-0358", "W2-0585", "W2-0420")),
          "основы записаны для каждого документа калибровки (у трёх без имён — пусто)")
    matches = cp.wl.matches
    try:
        cp.wl.matches = lambda t, p: pd.Series(["" if x is None else x for x in t], dtype="string[pyarrow]").str.contains(
            p.pattern, case=False, regex=True).fillna(False).to_numpy(dtype=bool)
        re2 = cp.overlap_count(texts, groups["bakal"])
    finally:
        cp.wl.matches = matches
    check(re2 == 0, "отр. контроль: через pandas/RE2 \\b на кириллице не работает — «Бакалдың» не находится")


def w2_calib_inputs():
    labelling, items, kappa = calib_case()
    labelling = labelling.assign(date="2026-03-15")
    labelling.loc[labelling["doc_id"] == "W2-0022", "notes"] = "#ирония"
    selected = [{"slot": "T-01", "agreement": "random-on-topic", "item_id": "W2-0022"},
                {"slot": "T-02", "agreement": "4", "item_id": "W2-0009"},
                {"slot": "T-03", "agreement": "2", "item_id": "W2-0001"}]
    answers = {"W2-0022": {"sentiment": 1, "topics": ["wages"], "confidence": 3, "codeswitching": None, "tag": "#ирония",
                           "section": "§3.2", "explanation": "Пояснение 22"},
               "W2-0009": {"sentiment": 0, "topics": ["other"], "confidence": 3, "codeswitching": None, "tag": "",
                           "section": "§3.6", "explanation": "Пояснение 9"},
               "W2-0001": {"sentiment": 0, "topics": ["off_topic"], "confidence": 3, "codeswitching": None, "tag": "",
                           "section": "§3.5", "explanation": "Пояснение 1"}}
    return labelling, items, kappa, selected, answers


def p21_wave2_calibration_html() -> None:
    labelling, items, kappa, selected, answers = w2_calib_inputs()
    labelling.loc[labelling["doc_id"] == "W2-0022", "is_comment"] = False      # пост: code-switching = None
    its, ans = cp.wave2_calibration_payload(labelling, selected, answers)
    n_ex = len(cp.CODEBOOK_EXAMPLES)
    check([it["id"] for it in its] == [e["id"] for e in cp.CODEBOOK_EXAMPLES] + ["T-01", "T-02", "T-03"]
          and [it["kind"] for it in its] == ["example"] * n_ex + ["doc"] * 3
          and all(tuple(it) == CALIB_KEYS_LITERAL for it in its),
          "калибровка волны 2: сначала примеры кодбука, затем T-NN в порядке слотов; вид doc; ключи калибровки")
    lab = labelling.set_index("doc_id")
    check([it["text"] for it in its[n_ex:]] == [lab.loc[s["item_id"], "text"] for s in selected]
          and ans["T-01"]["source"] == "codebook_doc" and ans["T-01"]["explanation"] == "Пояснение 22"
          and ans["T-01"]["tag"] == "#ирония" and ans["T-02"]["confidence"] == 3,
          "текст — из файла разметки; ответ по слоту: источник codebook_doc, пояснение, тег, уверенность")
    page = cp.render_html("calibration", its, ans)
    check(cp.free_of_item_ids(page) and "sentiment" not in cp.extract_block(page, "items")
          and not any(s in page for s in items["source_id"]),
          "в HTML нет W2-id и корпусных id; меток нет в блоке документов")
    check(raises(lambda: cp.wave2_calibration_payload(labelling, selected, {k: v for k, v in answers.items()
                                                                           if k != "W2-0009"}), ValueError),
          "нет ответа для документа калибровки → ValueError")
    check(cp.answers_mismatch(labelling, answers) == [], "ответы = текущим меткам владельца (тональность, темы, "
                                                         "уверенность, code-switching, тег)")
    bad = {**answers, "W2-0009": {**answers["W2-0009"], "confidence": 2}}
    no_tag = {**answers, "W2-0022": {**answers["W2-0022"], "tag": ""}}
    check(cp.answers_mismatch(labelling, bad) == ["W2-0009"] and cp.answers_mismatch(labelling, no_tag) == ["W2-0022"],
          "отр. контроль: ответ расходится с меткой владельца (уверенность; тег в примечаниях) → документ назван")


def d1_degenerate() -> None:
    check(raises(lambda: cp.render_html("kappa", []), ValueError), "пустой пакет → ValueError")
    bad = pass2_like(3)
    bad.loc[1, "text"] = None
    check(raises(lambda: cp.package_items(bad), ValueError), "документ без текста → ValueError")
    check(raises(lambda: cp.render_html("other", cp.package_items(pass2_like(2))), ValueError),
          "неизвестный вид пакета → ValueError")
    gold = gold_like()
    flags = cp.calibration_flags(gold, drift_ids=set(), listed=set())
    check(raises(lambda: cp.select_calibration(gold, flags, seed=1, n_on=50, n_off=5), ValueError),
          "пул меньше запрошенного → ValueError")
    check(raises(lambda: cp.extract_block("<html></html>", "items"), ValueError), "нет блока в HTML → ValueError")
    check(len(cp.smi_only(pd.DataFrame({"actor_type": [], "text": []}))) == 0, "пустой кадр → пустая маска")
    labelling, items = synth_wave2()
    check(raises(lambda: cp.kappa_rows(labelling, items, ["нет-такого"]), ValueError),
          "документ каппы не найден в файле разметки → ValueError")
    outside = Path(tempfile.gettempdir()) / "pkg" / "a.html"
    inside = PROJECT_ROOT / "data" / "annotation" / "a.html"
    check(cp.shown_path(outside) == str(outside.resolve()) and cp.shown_path(inside) == "data/annotation/a.html",
          "путь для вывода: вне проекта (--out-dir в другом месте) — полный, внутри — от корня")


def n1_negative() -> None:
    cols = cp.GLOSSARY_COLUMNS
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cs_glossary.csv"
        path.write_bytes(GLOSSARY_CSV.encode("utf-8"))
        try:
            cp.GLOSSARY_COLUMNS = cols + ("first_item",)
            html = cp.render_html("kappa", cp.package_items(pass2_like(2)), glossary=cp.glossary_snapshot(path).rows)
        finally:
            cp.GLOSSARY_COLUMNS = cols
    check("W2-0123" in html, "отр. контроль: first_item в колонках снимка — W2-id утекает в HTML (P12 ловит)")
    keys = cp.ITEM_KEYS
    try:
        cp.ITEM_KEYS = keys + ("notes",)
        html = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    finally:
        cp.ITEM_KEYS = keys
    check("OWNER_NOTE_SENTINEL" in html, "отр. контроль: без белого списка ключей примечание 1-го прохода утекает "
                                         "(P1 это ловит)")
    block_fn = cp.data_block
    try:
        cp.data_block = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        html = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    finally:
        cp.data_block = block_fn
    check(raises(lambda: json.loads(cp.extract_block(html, "items"))), "отр. контроль: без экранирования «<» "
                                                                        "блок с </script> не извлекается (P2 ловит)")
    gold = gold_like()
    flags_fn = cp.calibration_flags

    def no_drift(g, drift_ids, listed):
        return flags_fn(g, set(), listed)
    try:
        cp.calibration_flags = no_drift
        caught = raises(lambda: cp.checked_calibration(gold, drift_ids=uid("c06", "o90"), listed=uid("c07"),
                                                       kappa_ids=set(), seed=11, n_on=5, n_off=9), RuntimeError)
    finally:
        cp.calibration_flags = flags_fn
    check(caught, "отр. контроль: правило без флага дрейфа берёт документ дрейфа — проверка после отбора ловит")
    ok = cp.checked_calibration(gold, drift_ids=uid("c06", "o90"), listed=uid("c07"), kappa_ids=set(), seed=11,
                                n_on=5, n_off=5)
    check(len(ok) == 10, "без мутации — проверка после отбора проходит")
    check(raises(lambda: cp.checked_calibration(gold, drift_ids=set(), listed=set(),
                                                kappa_ids=set(gold["doc_id_v3"]), seed=11, n_on=5, n_off=5),
                 RuntimeError), "отр. контроль: документ калибровки в списке каппы → отказ")
    codes_fn = cp.physical_codes
    try:
        cp.physical_codes = lambda keys: {c: k for c, k in codes_fn(keys).items() if k not in ("9", "0")}
        mutated = cp.tool_config("kappa")
    finally:
        cp.physical_codes = codes_fn
    check(not codes_cover(mutated), "отр. контроль: без кодов для 9 и 0 проверка покрытия (P15) падает")
    md = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    check(not cp.free_of_item_ids(md.replace("### 3.4.", "### 3.4. (см. W2-0174)")),
          "отр. контроль: W2-id, вписанный в кодбук, проверка P16 ловит")
    c = replacement_case(flag_eligible=True)                 # подходящего нет: каждое условие что-то держит

    def pick(**over):
        args = {"flagged": c["flagged"], "drift": c["drift"], "calib": c["calib"], **over}
        return cp.replace_unsuitable(c["key"], c["kappa"], args["flagged"], args["drift"], args["calib"],
                                     c["texts"])[1][0][1]
    norm_fn = cp.norm_text
    try:
        cp.norm_text = lambda t: str(id(t))
        dup = pick()
    finally:
        cp.norm_text = norm_fn
    got = [pick(drift=set()), pick(calib=set()), dup, pick(flagged={"d07", "d11"})]
    check(got == ["d06", "d09", "d10", "d08"],
          f"отр. контроль: без условия замена берёт дрейф, калибровку, дубль текста каппы, отмеченный: {got}")
    labelling, items, kappa = calib_case()
    recheck = cp.POST_WAVE_RECHECK
    try:
        cp.POST_WAVE_RECHECK = ()
        leaked = "W2-0005" in cp.wave2_calibration_pool(labelling, items, kappa)["doc_id"].tolist()
    finally:
        cp.POST_WAVE_RECHECK = recheck
    check(leaked, "отр. контроль: без списка перепроверки W2-0005 попадает в пул (P18 ловит)")
    pool = cp.wave2_calibration_pool(labelling, items, kappa)
    on_fn = cp.on_topic_mask
    try:
        cp.on_topic_mask = lambda frame: np.ones(len(frame), dtype=bool)
        mutated = {d for a, d in cp.redraw_on_topic(pool, KEEP, n=5, seed=7) if a == "random-on-topic"}
    finally:
        cp.on_topic_mask = on_fn
    check(mutated != ON_TOPIC_REST, "отр. контроль: без фильтра on-topic перебор берёт off_topic (P18 ловит)")


def main() -> None:
    FAILURES.clear()
    print("=" * 78)
    print("coder2_package: пакет каппы, калибровка, кодбук")
    print("=" * 78)
    check(cp is not None, "scripts/coder2_package.py импортируется")
    if cp is None:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    for title, fn in (("P1 белый список полей", p1_whitelist), ("P2 блок данных", p2_block),
                      ("P3 порядок K2", p3_order), ("P4 как в слепом интерфейсе", p4_parity),
                      ("P5 правило калибровки", p5_calibration), ("P6 «СМИ»", p6_smi),
                      ("P7 примеры кодбука", p7_examples), ("P8 калибровочный HTML", p8_calibration_html),
                      ("P9 запись один раз", p9_write_once), ("P10 запечатанный список", p10_commitment),
                      ("P11 HTML кодбука", p11_guidelines), ("P12 снимок глоссария", p12_glossary),
                      ("P13 пересборка по --replace", p13_replace), ("P14 кодбук v1.2.3", p14_codebook),
                      ("P15 физические клавиши", p15_physical_keys),
                      ("P16 кодбук без W2-id; сохранение в файл", p16_codebook_ids_and_saving),
                      ("P17 замена неприемлемых в каппе", p17_replacement),
                      ("P18 калибровка из волны 2", p18_wave2_calibration),
                      ("P19 словарь = записи в WAVE2_DECISIONS", p19_lexicon_recorded),
                      ("P20 пересечение сюжетов калибровки и каппы", p20_story_overlap),
                      ("P21 калибровочный HTML из волны 2", p21_wave2_calibration_html),
                      ("D1 вырожденный ввод", d1_degenerate),
                      ("N1 отрицательный контроль", n1_negative)):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_coder2_package() -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main()


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main()
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
