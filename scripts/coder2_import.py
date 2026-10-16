"""
Импорт меток второго разметчика: JSON экспорта офлайн-HTML (scripts/coder2_tool.html)
-> data/annotation/wave2/kappa_coder2.parquet и сводка рядом (kappa_coder2_import.json).
Екінші белгілеушінің белгілерін импорттау.

  venv\\Scripts\\python scripts\\coder2_import.py --export <файл.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa

import annotation_helpers as H
import build_wave2_sample as bws
import coder2_package as cp
import wave2_labelling as wl
from utils import atomic_write_json

EXPORT_FORMAT = cp.EXPORT_FORMAT
EXPORT_FORMAT_VERSION = cp.EXPORT_FORMAT_VERSION
EXPORT_HEAD_RE = re.compile(r'\{"export_sha256":"([0-9a-f]{64})","payload":')
DEFAULT_PACKAGE: Path = bws.WAVE2_DIR / bws.SEALED_DIRNAME / cp.PACKAGE_DIRNAME / cp.KAPPA_HTML_NAME
OUTPUT_PATH: Path = bws.WAVE2_DIR / "kappa_coder2.parquet"
TS_FIELDS: tuple[str, ...] = ("shown", "sentiment", "topics", "confidence", "codeswitching", "notes", "saved")
CHOICE_FIELDS: tuple[str, ...] = ("sentiment", "topics", "confidence", "codeswitching", "notes")
OUTPUT_SCHEMA = pa.schema(
    [("doc_id", pa.string())]
    + [(c, H.LABEL_ARROW_TYPES[c]) for c in ("label_sentiment", "label_topic", "label_confidence")]
    + [("label_codeswitching", H.WAVE2_ARROW_TYPES["label_codeswitching"])]
    + [(c, H.LABEL_ARROW_TYPES[c]) for c in ("notes", "labeled_by", "labeled_at")]
    + [("first_shown_at", pa.large_string()), ("n_saves", pa.int64()), ("timestamps", pa.large_string())]
)


class ExportError(ValueError):
    """Файл не является неизменённым экспортом инструмента. / Экспорт файлы емес."""


@dataclass(frozen=True)
class Package:
    """Документы пересланного пакета, его хэш (SHA-256 блока документов) и версия инструмента."""
    items: list[dict]
    sha256: str
    tool_version: str


def parse_export(text: str, verify_checksum: bool = True) -> dict:
    """Текст файла экспорта -> payload; формат и контрольная сумма - по тексту файла."""
    t = text.lstrip("﻿").rstrip()
    m = EXPORT_HEAD_RE.match(t)
    if not m or not t.endswith("}"):
        raise ExportError('формат файла экспорта: ожидается {"export_sha256":…,"payload":…} '
                          "в том виде, как его записал инструмент")
    body = t[m.end():-1]
    if verify_checksum and hashlib.sha256(body.encode("utf-8")).hexdigest() != m.group(1):
        raise ExportError("контрольная сумма экспорта не сходится: файл изменён после экспорта")
    try:
        payload, whole = json.loads(body), json.loads(t)
    except json.JSONDecodeError as exc:
        raise ExportError(f"формат файла экспорта: не JSON ({exc.msg})") from exc
    if not isinstance(payload, dict) or set(whole) != {"export_sha256", "payload"} or whole["payload"] != payload:
        raise ExportError("формат файла экспорта: лишние или повреждённые поля")
    return payload


def load_package(path: Path) -> Package:
    """Документы, хэш и версия из пересланного HTML (тот же блок, что хэширует сам HTML)."""
    if not path.is_file():
        raise SystemExit(f"{path}: нет файла пакета")
    page = path.read_text(encoding="utf-8")
    block = cp.extract_block(page, "items")
    config = json.loads(cp.extract_block(page, "config"))
    return Package(items=json.loads(block), sha256=cp.block_sha256(block), tool_version=config.get("tool_version"))


def parse_time(value) -> datetime | None:
    """ISO 8601 со смещением UTC -> datetime; иначе None."""
    if not isinstance(value, str):
        return None
    try:
        t = datetime.fromisoformat(value)
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def item_id(item: dict) -> str:
    """id документа экспорта как строка (не строка - repr: вырожденный ввод не роняет проверки)."""
    value = item.get("id")
    return value if isinstance(value, str) else repr(value)


def item_dicts(payload: dict) -> list[dict]:
    items = payload.get("items")
    return [it for it in items if isinstance(it, dict)] if isinstance(items, list) else []


# Правила / Ережелер
def v_header(payload: dict, package: Package) -> list[str]:
    out = []
    if payload.get("format") != EXPORT_FORMAT or payload.get("format_version") != EXPORT_FORMAT_VERSION:
        out.append(f"формат payload: {payload.get('format')!r} v{payload.get('format_version')!r}")
    if payload.get("tool_version") != package.tool_version:
        out.append(f"версия инструмента {payload.get('tool_version')!r} ≠ версии пересланного пакета "
                   f"{package.tool_version!r}")
    if payload.get("package_kind") != "kappa" or payload.get("package_id") != cp.PACKAGE_IDS["kappa"]:
        out.append(f"вид пакета {payload.get('package_kind')!r}: импортируется только каппа")
    if payload.get("package_sha256") != package.sha256:
        out.append("хэш пакета не совпадает с пересланным HTML: экспорт сделан в другом пакете")
    coder = payload.get("coder")
    if not isinstance(coder, str) or not coder.strip():
        out.append("имя разметчика пусто")
    if payload.get("complete") is not True:
        out.append("разметка не завершена (complete ≠ true)")
    return out


def v_ids(payload: dict, package: Package) -> list[str]:
    items = payload.get("items")
    if not isinstance(items, list) or any(not isinstance(it, dict) for it in items):
        return ["документы: ожидается список объектов"]
    ids = [item_id(it) for it in items]
    expected = [it["id"] for it in package.items]
    known = set(expected)
    out = []
    unknown = [i for i in ids if i not in known]
    if unknown:
        out.append(f"неизвестный id: {len(unknown)} ({unknown[:3]})")
    dup = [i for i, n in Counter(ids).items() if n > 1]
    if dup:
        out.append(f"повтор id: {len(dup)} ({dup[:3]})")
    missing = [i for i in expected if i not in set(ids)]
    if missing:
        out.append(f"нет меток для {len(missing)} документов ({missing[:3]})")
    if not out and ids != expected:
        out.append("порядок документов отличается от пакета")
    return out


def v_labels(payload: dict, package: Package) -> list[str]:
    comment = {it["id"]: bool(it["is_comment"]) for it in package.items}
    out = []
    for it in item_dicts(payload):
        iid = item_id(it)
        if it.get("saved") is not True:
            out.append(f"{iid}: не сохранён")
            continue
        s, topics, conf, cs = it.get("sentiment"), it.get("topics"), it.get("confidence"), it.get("codeswitching")
        if type(s) is not int or s not in H.SENTIMENTS:
            out.append(f"{iid}: тональность {s!r} вне {{+1, 0, −1}}")
        if not isinstance(topics, list) or not topics:
            out.append(f"{iid}: темы — пусто")
        elif not all(isinstance(t, str) and t in H.TOPICS for t in topics) or len(set(topics)) != len(topics):
            out.append(f"{iid}: темы {topics!r} — неизвестные или с повтором")
        if type(conf) is not int or conf not in H.CONFIDENCES:
            out.append(f"{iid}: уверенность {conf!r} вне {{1, 2, 3}}")
        if comment.get(iid) is True and cs not in ("yes", "no"):
            out.append(f"{iid}: нет code-switching у комментария ({cs!r})")
        if comment.get(iid) is False and cs is not None:
            out.append(f"{iid}: code-switching у поста ({cs!r})")
        if not isinstance(it.get("notes"), str):
            out.append(f"{iid}: примечания — ожидается строка")
        if isinstance(topics, list) and "off_topic" in topics:
            if len(topics) > 1:
                out.append(f"{iid}: off_topic не комбинируется с другими темами")
            if s != 0:
                out.append(f"{iid}: off_topic — тональность должна быть 0")
    return out


def v_times(payload: dict, package: Package) -> list[str]:
    comment = {it["id"]: bool(it["is_comment"]) for it in package.items}
    started, exported = parse_time(payload.get("started_at")), parse_time(payload.get("exported_at"))
    out = []
    if started is None or exported is None:
        out.append("время: started_at или exported_at не ISO 8601 со смещением UTC")
    elif started > exported:
        out.append("время: started_at позже exported_at")
    for it in item_dicts(payload):
        iid, ts = item_id(it), it.get("ts")
        if not isinstance(ts, dict):
            out.append(f"{iid}: время — нет записи")
            continue
        parsed: dict[str, list[datetime]] = {}
        for f in TS_FIELDS:
            raw = ts.get(f, [])
            values = [parse_time(v) for v in raw] if isinstance(raw, list) else [None]
            if any(v is None for v in values):
                out.append(f"{iid}: время {f} — не ISO 8601 со смещением UTC")
            parsed[f] = [v for v in values if v is not None]
            if any(b < a for a, b in zip(parsed[f], parsed[f][1:])):
                out.append(f"{iid}: время {f} не по порядку")
        every = [t for f in TS_FIELDS for t in parsed[f]]
        if started is not None and any(t < started for t in every):
            out.append(f"{iid}: время раньше started_at")
        if exported is not None and any(t > exported for t in every):
            out.append(f"{iid}: время после экспорта")
        if it.get("saved") is not True:
            continue
        if not parsed["shown"] or not parsed["saved"]:
            out.append(f"{iid}: время — нет показа или сохранения")
            continue
        required = ["sentiment", "topics", "confidence"] + (["codeswitching"] if comment.get(iid) else [])
        lacking = [f for f in required if not parsed[f]]
        if lacking:
            out.append(f"{iid}: время — нет выбора поля {lacking}")
        actions = [t for f in (*CHOICE_FIELDS, "saved") for t in parsed[f]]
        if any(t < min(parsed["shown"]) for t in actions):
            out.append(f"{iid}: время — поле или сохранение раньше первого показа")
        if any(t > max(parsed["saved"]) for f in CHOICE_FIELDS for t in parsed[f]):
            out.append(f"{iid}: время — поле после последнего сохранения")
    return out


VALIDATORS: tuple[tuple[str, object], ...] = (("header", v_header), ("ids", v_ids), ("labels", v_labels),
                                              ("times", v_times))


def validate(payload: dict, package: Package, validators=VALIDATORS) -> list[str]:
    """Все замечания всех правил (пусто - экспорт принят). / Барлық ескертулер."""
    out: list[str] = []
    for _name, fn in validators:
        out.extend(fn(payload, package))
    return out


# Выход
def to_frame(payload: dict, package: Package) -> pd.DataFrame:
    """Строки в порядке пакета: id K2-NNN, метки, разметчик, время. Текстов нет."""
    by_id = {it["id"]: it for it in item_dicts(payload)}
    coder = payload["coder"].strip()
    rows = []
    for pit in package.items:
        it = by_id[pit["id"]]
        ts = it["ts"]
        rows.append({"doc_id": pit["id"], "label_sentiment": int(it["sentiment"]),
                     "label_topic": H.dump_topics(it["topics"]), "label_confidence": int(it["confidence"]),
                     "label_codeswitching": it["codeswitching"], "notes": it["notes"], "labeled_by": coder,
                     "labeled_at": ts["saved"][-1], "first_shown_at": ts["shown"][0], "n_saves": len(ts["saved"]),
                     "timestamps": json.dumps(ts, ensure_ascii=False)})
    return pd.DataFrame(rows, columns=OUTPUT_SCHEMA.names)


def guard_output(out_path: Path, protected: tuple[Path, ...] | None = None) -> None:
    """Запись только в новый файл и не туда, где лежат метки основного разметчика или запечатанное:"""
    if protected is None:
        protected = (H.SAMPLE_PARQUET, wl.LABELLING_DIR, bws.WAVE2_DIR / bws.SEALED_DIRNAME)
    target = out_path.resolve()
    for p in protected:
        root = p.resolve()
        if target == root or root in target.parents:
            raise SystemExit(f"{out_path}: запись сюда запрещена — метки владельца и запечатанные файлы не трогаются")
    if out_path.exists():
        raise SystemExit(f"{out_path}: уже есть — не перезаписывается")


def run_import(export_path: Path, package_path: Path, out_path: Path, frozen_ok=None) -> dict:
    """Проверить экспорт и записать kappa_coder2.parquet + сводку. Замечания - отказ."""
    if not (frozen_ok or wl.verify_frozen)():
        raise SystemExit("метки волны 2 не заморожены (wave2_labelling.py freeze) или снимок изменён: "
                         "метки второго разметчика не импортируются")
    guard_output(out_path)
    package = load_package(package_path)
    raw = export_path.read_bytes()
    try:
        payload = parse_export(raw.decode("utf-8"))
    except (ExportError, UnicodeDecodeError) as exc:
        raise SystemExit(f"{export_path.name}: {exc}") from exc
    found = validate(payload, package)
    if found:
        for p in found[:50]:
            print(f"  - {p}")
        raise SystemExit(f"{export_path.name}: экспорт отклонён, замечаний {len(found)}")
    frame = to_frame(payload, package)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bws.write_parquet_checked(frame, out_path, OUTPUT_SCHEMA)
    is_comment = [it["is_comment"] for it in package.items]

    def counts(series) -> dict:
        return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}
    report = {"export_file": export_path.name, "export_file_sha256": hashlib.sha256(raw).hexdigest(),
              "package_file": package_path.name, "package_sha256": package.sha256,
              "tool_version": payload["tool_version"], "coder": payload["coder"].strip(),
              "started_at": payload["started_at"], "exported_at": payload["exported_at"],
              "imported_at": datetime.now().astimezone().isoformat(timespec="seconds"), "output": out_path.name,
              "rows_in": len(payload["items"]), "rows_out": len(frame), "comments": sum(is_comment),
              "posts": len(is_comment) - sum(is_comment), "nulls": {c: int(frame[c].isna().sum()) for c in frame},
              "sentiment": counts(frame["label_sentiment"]), "confidence": counts(frame["label_confidence"]),
              "codeswitching": counts(frame["label_codeswitching"])}
    atomic_write_json(report, out_path.with_name(out_path.stem + "_import.json"))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--export", type=Path, required=True, help="JSON экспорта второго разметчика")
    p.add_argument("--package", type=Path, default=DEFAULT_PACKAGE, help="пересланный HTML пакета каппы")
    p.add_argument("--out", type=Path, default=OUTPUT_PATH)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_import(args.export, args.package, args.out)
    print(json.dumps({k: report[k] for k in ("output", "coder", "rows_in", "rows_out", "comments", "posts", "nulls")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
