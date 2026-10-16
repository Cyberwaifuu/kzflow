# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import csv
import io
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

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


def p14_codebook() -> None:
    md = (PROJECT_ROOT / "docs" / "annotation_guidelines.md").read_text(encoding="utf-8")
    check(cp.codebook_version(md) == "1.2.3" and cp.guidelines_pdf_name("1.2.3") == "annotation_guidelines_v1.2.3.pdf",
          f"версия кодбука {cp.codebook_version(md)!r}; имя PDF по версии")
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
    heads = re.findall(r"^### (3\.1[0-2])\. ", md, flags=re.MULTILINE)
    sec33 = md[md.index("### 3.3."):md.index("### 3.4.")]
    check(heads == ["3.10", "3.11", "3.12"] and "OFFICIAL_QUOTE:+1" in sec33 and "OFFICIAL_QUOTE:-1" in sec33
          and "#неприемлемо" in md[md.index("### 3.12."):md.index("## 4.")] and "| 2026-10-16 | 1.2.3 |" in md,
          "v1.2.3: разделы §3.10–§3.12, тег OFFICIAL_QUOTE в §3.3, #неприемлемо в §3.12, строка журнала")
    check("неполный контекст" not in low.lower() and "Любой внимательный разметчик" in sec6
          and "Другой разметчик мог бы разумно решить иначе" in sec6,
          "v1.2.3: §6 — определения уровней уверенности, «неполный контекст» убран из причин 1")
    check(cp.tool_config("kappa")["codebook_version"] == "1.2.3", "версия кодбука — в конфигурации HTML")
    page = cp.render_html("kappa", cp.package_items(pass2_like(2)))
    check("#ирония" in page and "уверенность 1 (§3.2)" not in page and "сомнения: сарказм" not in page,
          "краткий кодбук в HTML: тег #ирония, сарказм не ведёт к уверенности 1")
    check(all(s in page for s in ("OFFICIAL_QUOTE", "#неприемлемо", "§3.10"))
          and "любой внимательный разметчик" in page.lower() and "неполный контекст" not in page.lower(),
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
