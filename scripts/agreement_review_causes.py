# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVIEW_DIR = PROJECT_ROOT / "data" / "annotation" / "agreement_v13" / "coder2_returns"
MD_PATH = REVIEW_DIR / "agreement_v13_sentiment_disagreement_review_2026-10-29.md"
CSV_PATH = REVIEW_DIR / "agreement_v13_sentiment_disagreement_review_2026-10-29.csv"
# записанные базы (WAVE2_DECISIONS, 2026-11-01 п. 5): шапка обновлена, cause_owner пуста
MD_BASE_SHA256 = "0228d4266bad9029a1381456194ec3845143fe2841f3b5fb38c42fd46453cca0"
CSV_BASE_SHA256 = "acba14c2a2ad34b0e5b127da6f10856d3fa449044211d8ee965eed95ca46c6a2"
N_CASES = 37

CAUSES = ("ambiguous rule", "rule gap", "second annotator's error", "owner's error", "genuinely ambiguous text")
GROUPS = ("owner 0, second −1", "owner +1, second 0", "owner 0, second +1", "owner −1, second 0")
CSV_COLUMNS = ["item_id", "disagreement", "date", "word_count", "text", "owner_sentiment", "owner_notes",
               "coder2_sentiment", "coder2_notes", "cause_owner", "cause_allowed"]
CAUSE_PREFIX = "cause:"
NOTE_PREFIX = "note (certainty:"
BOM = b"\xef\xbb\xbf"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --- .md
def edit_problems(md_bytes: bytes, base_sha256: str, n_cases: int = N_CASES) -> list[str]:
    """Правки .md против записанной базы: строки cause очищаются, note сразу после cause удаляется, хеш = базе."""
    try:
        text = md_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f".md is not UTF-8: {exc}"]
    problems: list[str] = []
    parts: list[str] = []
    prev_cause = False
    n_cause = n_note = 0
    for i, line in enumerate(text.splitlines(keepends=True), start=1):
        body = line.rstrip("\r\n")
        term = line[len(body):]
        is_note = body.startswith(NOTE_PREFIX)
        if is_note and prev_cause:
            n_note += 1
            prev_cause = False
            continue
        if prev_cause:
            problems.append(f"line {i - 1}: cause line without a note line directly after it")
        prev_cause = False
        if is_note:
            problems.append(f"line {i}: note line not directly after a cause line")
        if body.startswith(CAUSE_PREFIX):
            n_cause += 1
            parts.append("cause: " + term)
            prev_cause = True
            continue
        parts.append(line)
    if prev_cause:
        problems.append("last cause line without a note line after it")
    if n_cause != n_cases or n_note != n_cases:
        problems.append(f"cause lines {n_cause}, note lines {n_note}, expected {n_cases} each")
    rebuilt = "".join(parts).encode("utf-8")
    if sha256(rebuilt) != base_sha256:
        problems.append("outside the cause and note lines the .md differs from the recorded base")
    return problems


def parse_cases(text: str) -> list[dict]:
    """Случаи по порядку: номер раздела, item, группа (заголовок «## » без «(n)»), строки cause, метки уверенности."""
    group: str | None = None
    cases: list[dict] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("## "):
            group = re.sub(r"\s*\(\d+\)\s*$", "", line[3:]).strip()
        elif line.startswith("### "):
            m = re.match(r"### (\d+)\. (\S+) · ", line)
            cases.append({"n": int(m.group(1)) if m else None, "item_id": m.group(2) if m else line[4:].strip(),
                          "group": group, "causes": [], "certainty": []})
        elif line.startswith(CAUSE_PREFIX) and cases:
            cases[-1]["causes"].append(line[len(CAUSE_PREFIX):].strip())
        elif line.startswith(NOTE_PREFIX) and cases:
            m = re.match(r"note \(certainty: ([^)]*)\)", line)
            cases[-1]["certainty"].append(m.group(1).strip() if m else "")
    return cases


def header_causes(text: str) -> list[str]:
    """Список причин из шапки: строки «- `причина`: ...» до первого заголовка «## »."""
    out = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("## "):
            break
        m = re.match(r"- `([^`]+)`:", line)
        if m:
            out.append(m.group(1))
    return out


def cause_problems(cases: list[dict], text: str, n_cases: int = N_CASES) -> list[str]:
    problems: list[str] = []
    header = header_causes(text)
    if header != list(CAUSES):
        problems.append(f"header list of causes {header} differs from {list(CAUSES)}")
    if len(cases) != n_cases:
        problems.append(f"{len(cases)} cases, expected {n_cases}")
    if [c["n"] for c in cases] != list(range(1, len(cases) + 1)):
        problems.append("section numbers are not 1..n in order")
    ids = [c["item_id"] for c in cases]
    if len(set(ids)) != len(ids):
        problems.append("repeated item ids")
    for c in cases:
        if c["group"] not in GROUPS:
            problems.append(f"{c['item_id']}: unknown group {c['group']!r}")
        if len(c["causes"]) != 1:
            problems.append(f"{c['item_id']}: {len(c['causes'])} cause lines")
        elif c["causes"][0] not in CAUSES:
            problems.append(f"{c['item_id']}: cause {c['causes'][0]!r} not in the header's list")
    return problems


# --- .csv
def parse_csv(b: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(b.decode("utf-8-sig"), newline="")))


def render_csv(rows: list[list[str]]) -> bytes:
    s = io.StringIO(newline="")
    csv.writer(s, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL).writerows(rows)
    return BOM + s.getvalue().encode("utf-8")


def _table(b: bytes) -> list[dict]:
    rows = parse_csv(b)
    if not rows:
        raise ValueError("empty CSV")
    if rows[0] != CSV_COLUMNS:
        raise ValueError(f"CSV columns {rows[0]} differ from {CSV_COLUMNS}")
    if any(len(r) != len(CSV_COLUMNS) for r in rows[1:]):
        raise ValueError("CSV row with a wrong number of fields")
    return [dict(zip(CSV_COLUMNS, r)) for r in rows[1:]]


def _render_table(table: list[dict]) -> bytes:
    return render_csv([CSV_COLUMNS] + [[row[k] for k in CSV_COLUMNS] for row in table])


def blank_csv(b: bytes) -> bytes:
    table = _table(b)
    for row in table:
        row["cause_owner"] = ""
    return _render_table(table)


def fill_csv(b: bytes, cases: list[dict]) -> bytes:
    """cause_owner = причина .md по item; item, порядок и группа должны совпасть; остальные колонки не трогаются."""
    table = _table(b)
    ids = [row["item_id"] for row in table]
    if ids != [c["item_id"] for c in cases]:
        raise ValueError("CSV items or their order differ from the .md")
    col = "cause_owner"
    for row, c in zip(table, cases):
        if row["disagreement"] != c["group"]:
            raise ValueError(f"{c['item_id']}: CSV group {row['disagreement']!r}, .md group {c['group']!r}")
        if len(c["causes"]) != 1 or c["causes"][0] not in CAUSES:
            raise ValueError(f"{c['item_id']}: no single valid cause")
        cause = c["causes"][0]
        row[col] = cause
    return _render_table(table)


def csv_mismatches(b: bytes, cases: list[dict]) -> list[str]:
    """Обратное чтение другим путём (DictReader): cause_owner против .md по item."""
    got = {r["item_id"]: r["cause_owner"] for r in csv.DictReader(io.StringIO(b.decode("utf-8-sig"), newline=""))}
    out = []
    for c in cases:
        want = c["causes"][0] if len(c["causes"]) == 1 else None
        if c["item_id"] not in got:
            out.append(f"{c['item_id']}: missing in CSV")
        elif got[c["item_id"]] != want:
            out.append(f"{c['item_id']}: CSV {got[c['item_id']]!r}, .md {want!r}")
    if len(got) != len(cases):
        out.append(f"CSV has {len(got)} items, .md {len(cases)}")
    return out


# --- счёт и прогон
def counts(cases: list[dict]) -> dict:
    overall = {c: 0 for c in CAUSES}
    by_group = {g: {c: 0 for c in CAUSES} for g in GROUPS}
    for c in cases:
        cause = c["causes"][0]
        overall[cause] += 1
        by_group[c["group"]][cause] += 1
    return {"overall": overall, "by_group": by_group,
            "group_totals": {g: sum(v.values()) for g, v in by_group.items()}, "total": len(cases)}


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def _write_atomic(path: Path, b: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(b)
    tmp.replace(path)


def run(out: Path | None, md_path: Path = MD_PATH, csv_path: Path = CSV_PATH, md_base_sha256: str = MD_BASE_SHA256,
        csv_base_sha256: str = CSV_BASE_SHA256, n_cases: int = N_CASES, identity: dict | None = None,
        write: bool = True) -> dict:
    md_b = Path(md_path).read_bytes()
    csv_b = Path(csv_path).read_bytes()
    problems = edit_problems(md_b, md_base_sha256, n_cases)
    text = md_b.decode("utf-8", errors="replace")
    cases = parse_cases(text)
    problems += cause_problems(cases, text, n_cases)
    try:
        if sha256(blank_csv(csv_b)) != csv_base_sha256:
            problems.append("CSV without cause_owner differs from the recorded base")
    except ValueError as exc:
        problems.append(f"CSV: {exc}")
    if problems:
        raise SystemExit("nothing written: " + "; ".join(problems))
    try:
        new_csv = fill_csv(csv_b, cases)
    except ValueError as exc:
        raise SystemExit(f"nothing written: {exc}") from None
    mism = csv_mismatches(new_csv, cases)
    if mism:
        raise SystemExit("nothing written: " + "; ".join(mism))
    if identity is None:
        import relevance_v0 as rv
        identity = rv.run_identity()
    summary = {
        "run_identity": identity,
        "inputs": {
            "md": {"path": _rel(md_path), "sha256": sha256(md_b), "recorded_base_sha256": md_base_sha256,
                   "edits": f"{n_cases} cause lines filled and {n_cases} note lines added; the rest equals the recorded base"},
            "csv": {"path": _rel(csv_path), "sha256_before": sha256(csv_b), "sha256_after": sha256(new_csv),
                    "recorded_base_sha256": csv_base_sha256, "changed_column": "cause_owner"}},
        "causes": list(CAUSES),
        "groups": list(GROUPS),
        "counts": counts(cases),
        "csv_md_agree": True,
        "note": ("descriptive; causes assigned item by item by the owner, who wrote the codebook, not independent "
                 "adjudication; labels unchanged; aggregates only"),
    }
    if write:
        _write_atomic(Path(csv_path), new_csv)
        mism = csv_mismatches(Path(csv_path).read_bytes(), cases)
        if mism:
            raise SystemExit("CSV read back differs from the .md: " + "; ".join(mism))
        _write_atomic(Path(out), (json.dumps(summary, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Причины 37 расхождений тональности: .md → cause_owner, счёт")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="все проверки и счёт, ничего не пишет")
    a_apply = sub.add_parser("apply", help="записать cause_owner в CSV и сводку")
    a_apply.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    s = run(getattr(a, "out", None), write=a.cmd == "apply")
    c = s["counts"]
    print("cause".ljust(26) + "".join(g.ljust(20) for g in GROUPS) + "total")
    for cause in CAUSES:
        print(cause.ljust(26) + "".join(str(c["by_group"][g][cause]).ljust(20) for g in GROUPS) + str(c["overall"][cause]))
    print("total".ljust(26) + "".join(str(c["group_totals"][g]).ljust(20) for g in GROUPS) + str(c["total"]))
    if a.cmd == "apply":
        import stage_done as sd
        print(f"CSV {s['inputs']['csv']['sha256_after']}; summary {a.out} {sha256(Path(a.out).read_bytes())}", flush=True)
        sd.verified("disagreement review causes", [] if Path(a.out).is_file() else [f"no {a.out}"])
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
