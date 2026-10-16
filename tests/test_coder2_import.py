# -*- coding: utf-8 -*-
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

try:
    import coder2_import as ci  # noqa: E402
    import coder2_package as cp  # noqa: E402
except ImportError:
    ci = cp = None

FAILURES: list[str] = []
FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "coder2"
SCHEMA_LITERAL = [("doc_id", "string"), ("label_sentiment", "int64"), ("label_topic", "large_string"),
                  ("label_confidence", "int64"), ("label_codeswitching", "large_string"), ("notes", "large_string"),
                  ("labeled_by", "large_string"), ("labeled_at", "large_string"), ("first_shown_at", "large_string"),
                  ("n_saves", "int64"), ("timestamps", "large_string")]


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


def synth_items() -> list[dict]:
    texts = ["Цены растут", "Курс тенге", "Жалақы өсті", "Футбол", "Рынок сам реттейді", "Тарифы"]
    return [{"id": f"K2-{i + 1:03d}", "text": t, "date": "2026-03-15", "word_count": len(t.split()),
             "is_comment": i in (1, 4)} for i, t in enumerate(texts)]


def package_html(items: list[dict]) -> tuple[str, str]:
    html = cp.render_html("kappa", items)
    return html, cp.block_sha256(cp.extract_block(html, "items"))


def good_payload(items: list[dict], sha: str) -> dict:
    """Экспорт так, как его пишет HTML: время с миллисекундами и смещением, по возрастанию."""
    t0 = datetime(2026, 10, 12, 10, 0, tzinfo=timezone(timedelta(hours=5)))
    counter = iter(range(10_000))

    def ts() -> str:
        return (t0 + timedelta(seconds=next(counter))).isoformat(timespec="milliseconds")
    started = ts()
    out = []
    for i, it in enumerate(items):
        shown, s, tp, c = ts(), ts(), ts(), ts()
        cs = [ts()] if it["is_comment"] else []
        notes = [ts()] if i == 0 else []
        saved = ts()
        out.append({"id": it["id"], "saved": True, "sentiment": [1, 0, -1][i % 3] if i != 3 else 0,
                    "topics": ["off_topic"] if i == 3 else ["inflation", "wages"] if i == 2 else ["currency"],
                    "confidence": 1 + i % 3, "codeswitching": ("yes" if i == 4 else "no") if it["is_comment"] else None,
                    "notes": "сомнение" if i == 0 else "",
                    "ts": {"shown": [shown], "sentiment": [s], "topics": [tp], "confidence": [c],
                           "codeswitching": cs, "notes": notes, "saved": [saved]}})
    return {"format": ci.EXPORT_FORMAT, "format_version": ci.EXPORT_FORMAT_VERSION, "tool_version": cp.TOOL_VERSION,
            "package_kind": "kappa", "package_id": cp.PACKAGE_IDS["kappa"], "package_sha256": sha,
            "coder": "Тест Кодер", "started_at": started, "exported_at": ts(), "complete": True,
            "user_agent": "test", "items": out}


def export_text(payload: dict) -> str:
    """Обёртка экспорта как в JS: сумма - sha256 компактного JSON payload."""
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return '{"export_sha256":"' + hashlib.sha256(body.encode("utf-8")).hexdigest() + '","payload":' + body + "}\n"


def problems(payload: dict, items: list[dict], sha: str, validators=None) -> list[str]:
    parsed = ci.parse_export(export_text(payload))
    return ci.validate(parsed, ci.Package(items=items, sha256=sha, tool_version=cp.TOOL_VERSION), validators or ci.VALIDATORS)


def i1_good() -> None:
    items = synth_items()
    html, sha = package_html(items)
    payload = good_payload(items, sha)
    check(problems(payload, items, sha) == [], f"корректный экспорт: замечаний нет {problems(payload, items, sha)[:2]}")
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "pkg.html"
        pkg.write_text(html, encoding="utf-8")
        exp = Path(tmp) / "export.json"
        exp.write_text(export_text(payload), encoding="utf-8")
        out = Path(tmp) / "out" / "kappa_coder2.parquet"
        blocked = raises(lambda: ci.run_import(exp, pkg, out, frozen_ok=lambda: False), SystemExit) and not out.exists()
        report = ci.run_import(exp, pkg, out, frozen_ok=lambda: True)
        frame = pd.read_parquet(out)
        schema = pq.read_schema(out)
    check(blocked, "метки владельца не заморожены → импорт отказывает до чтения экспорта, файл не записан")
    check([(f.name, str(f.type)) for f in schema] == SCHEMA_LITERAL, f"Arrow-схема = литералу: {schema.names}")
    check(frame["doc_id"].tolist() == [it["id"] for it in items], "строки в порядке пакета, id K2-NNN")
    check(frame["label_sentiment"].tolist() == [1, 0, -1, 0, 0, -1]
          and frame["label_topic"].tolist()[2] == cp.H.dump_topics(["inflation", "wages"])
          and frame["label_confidence"].tolist() == [1, 2, 3, 1, 2, 3], "тональность, темы (JSON), уверенность")
    cs = frame["label_codeswitching"].tolist()
    check(cs[1] == "no" and cs[4] == "yes" and all(pd.isna(v) for i, v in enumerate(cs) if i not in (1, 4)),
          "code-switching только у комментариев")
    check(set(frame["labeled_by"]) == {"Тест Кодер"} and frame["labeled_at"].tolist()
          == [it["ts"]["saved"][-1] for it in payload["items"]] and (frame["n_saves"] == 1).all(),
          "разметчик, время последнего сохранения, число сохранений")
    check(json.loads(frame["timestamps"].iloc[0]) == payload["items"][0]["ts"], "время по полям сохранено как есть")
    check(report["rows_in"] == 6 and report["rows_out"] == 6 and report["comments"] == 2 and report["posts"] == 4
          and report["package_sha256"] == sha and report["nulls"]["label_sentiment"] == 0
          and report["nulls"]["label_codeswitching"] == 4,
          f"сводка: строки, комментарии/посты, хэш пакета, пустые значения ({report.get('nulls')})")


def i2_browser() -> None:
    pkg, exp = FIXTURES / "package_synthetic.html", FIXTURES / "export_synthetic.json"
    check(pkg.is_file() and exp.is_file(), f"фикстуры браузера на месте: {pkg.name}, {exp.name}")
    if not (pkg.is_file() and exp.is_file()):
        return
    package = ci.load_package(pkg)
    payload = ci.parse_export(exp.read_text(encoding="utf-8-sig"))
    check(payload["package_sha256"] == package.sha256 == hashlib.sha256(
        cp.extract_block(pkg.read_text(encoding="utf-8"), "items").encode("utf-8")).hexdigest(),
          "хэш пакета, посчитанный JS в браузере = hashlib")
    check(package.tool_version == payload["tool_version"] == "coder2-tool 1.0",
          "версия инструмента: из конфигурации пересланного HTML = из экспорта (фикстура 1.0)")
    found = ci.validate(payload, package)
    check(found == [], f"экспорт из браузера проходит все правила {found[:3]}")
    frame = ci.to_frame(payload, package)
    check(len(frame) == len(package.items) and frame["label_sentiment"].notna().all(),
          f"из браузерного экспорта — {len(frame)} строк, все размечены")


def i3_protect() -> None:
    import wave2_labelling as wl
    items = synth_items()
    html, sha = package_html(items)
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "pkg.html"
        pkg.write_text(html, encoding="utf-8")
        exp = Path(tmp) / "export.json"
        exp.write_text(export_text(good_payload(items, sha)), encoding="utf-8")
        existing = Path(tmp) / "kappa_coder2.parquet"
        existing.write_bytes(b"old")
        refused = raises(lambda: ci.run_import(exp, pkg, existing, frozen_ok=lambda: True), SystemExit)
        check(refused and existing.read_bytes() == b"old", "существующий файл не перезаписывается")
        for target, name in ((cp.H.SAMPLE_PARQUET, "золотой набор"), (wl.LABELLING_DIR / "x.parquet", "labelling/"),
                             (cp.bws.WAVE2_DIR / cp.bws.SEALED_DIRNAME / "x.parquet", "sealed/")):
            check(raises(lambda: ci.guard_output(target), SystemExit), f"запись в {name} — отказ до записи")
        check(raises(lambda: ci.guard_output(Path(tmp) / "a" / "b.parquet", protected=(Path(tmp) / "a",)),
                     SystemExit) and ci.guard_output(Path(tmp) / "a" / "b.parquet", protected=()) is None,
              "отр. контроль: защита по каталогу срабатывает, без неё — пропускает")


def d1_degenerate() -> None:
    for text, name in (("", "пустой файл"), ("not json", "не JSON"), ("{}", "пустой объект"),
                       ('{"export_sha256":"x","payload":{}}', "короткая сумма")):
        check(raises(lambda: ci.parse_export(text), ci.ExportError), f"{name} → ExportError")
    items = synth_items()
    _html, sha = package_html(items)
    empty = good_payload(items, sha)
    empty["items"] = []
    check(any("нет меток для" in p for p in problems(empty, items, sha)), "пустой список документов → все отсутствуют")
    for edit, name in ((lambda p: p["items"][0].update(id=["K2-001"]), "id — список"),
                       (lambda p: p["items"][0].update(topics=[{"t": 1}]), "тема — объект"),
                       (lambda p: p.update(items="abc"), "документы — строка"),
                       (lambda p: p["items"][0].update(ts=None), "время — null")):
        bad = mutate(good_payload(items, sha), edit)
        try:
            found = ci.validate(bad, ci.Package(items=items, sha256=sha, tool_version=cp.TOOL_VERSION))
        except Exception as exc:  # noqa: BLE001 - вырожденный ввод должен давать замечание, а не исключение
            found = [f"исключение {type(exc).__name__}"]
        check(bool(found) and not any(p.startswith("исключение") for p in found),
              f"{name} → замечание, не исключение ({found[:1]})")
    check(raises(lambda: ci.load_package(Path(tempfile.gettempdir()) / "нет_такого_пакета.html"), SystemExit),
          "нет файла пакета → отказ")


def mutate(payload: dict, fn) -> dict:
    p = copy.deepcopy(payload)
    fn(p)
    return p


def n1_rules() -> None:
    items = synth_items()
    _html, sha = package_html(items)
    good = good_payload(items, sha)
    it = lambda p, i: p["items"][i]  # noqa: E731
    cases = [
        ("ids", "неизвестный id", lambda p: it(p, 0).update(id="K2-999")),
        ("ids", "повтор id", lambda p: p["items"].__setitem__(2, copy.deepcopy(it(p, 1)))),
        ("ids", "нет меток для", lambda p: p["items"].pop()),
        ("labels", "уверенность", lambda p: it(p, 1).pop("confidence")),
        ("labels", "тональность", lambda p: it(p, 0).update(sentiment=2)),
        ("labels", "темы", lambda p: it(p, 0).update(topics=[])),
        ("labels", "темы", lambda p: it(p, 0).update(topics=["weather"])),
        ("labels", "уверенность", lambda p: it(p, 0).update(confidence=0)),
        ("labels", "не сохранён", lambda p: it(p, 0).update(saved=False)),
        ("labels", "off_topic", lambda p: it(p, 3).update(topics=["off_topic", "other"])),
        ("labels", "off_topic", lambda p: it(p, 3).update(sentiment=-1)),
        ("labels", "code-switching", lambda p: it(p, 0).update(codeswitching="no")),
        ("labels", "code-switching", lambda p: it(p, 1).update(codeswitching=None)),
        ("header", "вид пакета", lambda p: p.update(package_kind="calibration")),
        ("header", "хэш пакета", lambda p: p.update(package_sha256="0" * 64)),
        ("header", "версия инструмента", lambda p: p.update(tool_version="coder2-tool 0.0")),
        ("header", "имя разметчика", lambda p: p.update(coder="  ")),
        ("times", "смещени", lambda p: it(p, 0)["ts"]["saved"].__setitem__(0, "2026-10-12T10:00:30")),
        ("times", "показ", lambda p: it(p, 0)["ts"]["shown"].__setitem__(0, "2026-10-12T11:00:00.000+05:00")),
        ("times", "после последнего сохранения",
         lambda p: it(p, 2)["ts"]["topics"].append("2026-10-12T10:59:00.000+05:00")),
        ("times", "после экспорта", lambda p: p.update(exported_at="2026-10-12T10:00:05.000+05:00")),
        ("times", "по порядку", lambda p: it(p, 1)["ts"]["saved"].insert(0, "2026-10-12T10:00:59.000+05:00")),
    ]
    for rule, token, edit in cases:
        bad = mutate(good, edit)
        full = problems(bad, items, sha)
        without = problems(bad, items, sha, validators=tuple(v for v in ci.VALIDATORS if v[0] != rule))
        check(any(token in p for p in full) and not any(token in p for p in without),
              f"«{token}» ловит правило {rule}; без него проходит (замечания: {full[:1]})")


def n2_checksum() -> None:
    items = synth_items()
    _html, sha = package_html(items)
    payload = good_payload(items, sha)
    text = export_text(payload)
    old = payload["items"][0]["ts"]["saved"][0]
    new = old[:17] + "09" + old[19:]                       # 10:00:06 -> 10:00:09: порядок внутри документа цел
    edited = text.replace(old, new)
    check(edited != text and raises(lambda: ci.parse_export(edited), ci.ExportError),
          "правка времени без пересчёта суммы → ExportError (контрольная сумма)")
    loose = ci.parse_export(edited, verify_checksum=False)
    check(ci.validate(loose, ci.Package(items=items, sha256=sha, tool_version=cp.TOOL_VERSION)) == [],
          "отр. контроль: без проверки суммы та же правка проходит все правила (её ловит только сумма)")
    pretty = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
    check(raises(lambda: ci.parse_export(pretty), ci.ExportError), "переформатированный JSON → ExportError")
    check(ci.parse_export("﻿" + text)["coder"] == "Тест Кодер", "BOM в начале файла допускается")


def main() -> None:
    FAILURES.clear()
    print("=" * 78)
    print("coder2_import: метки второго разметчика → kappa_coder2.parquet")
    print("=" * 78)
    check(ci is not None and cp is not None, "scripts/coder2_import.py и coder2_package.py импортируются")
    if ci is None or cp is None:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    for title, fn in (("I1 корректный экспорт", i1_good), ("I2 экспорт из браузера", i2_browser),
                      ("I3 защита записи", i3_protect), ("D1 вырожденный ввод", d1_degenerate),
                      ("N1 правила проверки", n1_rules), ("N2 контрольная сумма", n2_checksum)):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_coder2_import() -> None:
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
