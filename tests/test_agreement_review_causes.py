# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODULE = PROJECT_ROOT / "scripts" / "agreement_review_causes.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None

CAUSES_T = ("ambiguous rule", "rule gap", "second annotator's error", "owner's error", "genuinely ambiguous text")
MINUS = "−"
G_A = f"owner 0, second {MINUS}1"
G_B = "owner +1, second 0"
G_C = "owner 0, second +1"
G_D = f"owner {MINUS}1, second 0"

# случаи синтетики: (номер, item, группа, причина, уверенность)
SPEC = [
    (1, "AG-001", G_A, "second annotator's error", "high"),
    (2, "AG-002", G_A, "ambiguous rule", "medium"),
    (3, "AG-003", G_B, "ambiguous rule", "low"),
    (4, "AG-004", G_C, "genuinely ambiguous text", "medium"),
    (5, "AG-005", G_D, "owner's error", "high"),
]


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("review_causes_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def header_lines(causes=CAUSES_T) -> list[str]:
    defs = {"ambiguous rule": "a rule exists, but its wording allows both labels;", "rule gap": "no rule covers the case;",
            "second annotator's error": "the rule is clear and the second annotator's label does not follow it;",
            "owner's error": "the rule is clear and the owner's label does not follow it;",
            "genuinely ambiguous text": "the rule is clear, but the text itself supports both readings."}
    out = ["# Sentiment disagreement review (synthetic)", "", "Fill one «cause:» line per section.", "",
           "Five causes. Write exactly one of them on each «cause:» line:"]
    out += [f"- `{c}`: {defs.get(c, 'x;')}" for c in causes]
    out += ["The causes are assigned by the owner.", "", "The 3×3 table, descriptive.", ""]
    return out


def base_md(spec=SPEC, causes=CAUSES_T) -> str:
    """Записанная версия: пустые строки «cause: », CRLF, перевод строки в конце."""
    lines = header_lines(causes)
    groups: dict[str, list] = {}
    for s in spec:
        groups.setdefault(s[2], []).append(s)
    for g, items in groups.items():
        lines += [f"## {g} ({len(items)})", ""]
        for n, item, _, _, _ in items:
            lines += [f"### {n}. {item} · 2026-01-0{n % 9 + 1} · 12 words", "", "> text, with «quotes», and a line",
                      "> second line", "", "- owner: 0", "- second annotator: 1", "", "cause: ", ""]
    return "\r\n".join(lines[:-1]) + "\r\n"


def filled_md(spec=SPEC, causes=CAUSES_T, drop_final_newline: bool = True) -> str:
    out, k = [], 0
    for line in base_md(spec, causes).split("\r\n"):
        if line == "cause: ":
            _, _, _, cause, cert = spec[k]
            out += [f"cause: {cause}", f"note (certainty: {cert}): reason for {spec[k][1]}, §2.1."]
            k += 1
        else:
            out.append(line)
    text = "\r\n".join(out)
    return text.rstrip("\r\n") if drop_final_newline else text


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


COLS = ["item_id", "disagreement", "date", "word_count", "text", "owner_sentiment", "owner_notes", "coder2_sentiment",
        "coder2_notes", "cause_owner", "cause_allowed"]


def base_csv(spec=SPEC) -> bytes:
    rows = [COLS] + [[item, g, "2026-01-01", "12", 'text, with "quotes"\nand a line', "0", "", "1", "note; x", "",
                      " | ".join(CAUSES_T)] for _, item, g, _, _ in spec]
    s = io.StringIO(newline="")
    csv.writer(s, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL).writerows(rows)
    return b"\xef\xbb\xbf" + s.getvalue().encode("utf-8")


def read_csv(b: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"), newline="")))


def recount(spec=SPEC) -> tuple[dict, dict]:
    overall = {c: 0 for c in CAUSES_T}
    by_group: dict[str, dict] = {}
    for _, _, g, cause, _ in spec:
        overall[cause] += 1
        by_group.setdefault(g, {c: 0 for c in CAUSES_T})[cause] += 1
    return overall, by_group


# --- группы
def g_edits(m) -> None:
    base = base_md().encode("utf-8")
    b_sha = sha(base)
    good = filled_md().encode("utf-8")
    check(m.edit_problems(good, b_sha, n_cases=len(SPEC)) == [], "R1 заполненный .md без последнего CRLF принят")
    check(m.edit_problems(filled_md(drop_final_newline=False).encode("utf-8"), b_sha, n_cases=len(SPEC)) == [],
          "R1 заполненный .md с последним CRLF принят")
    check(m.edit_problems(good.replace(b"- owner: 0", b"- owner: 1", 1), b_sha, n_cases=len(SPEC)) != [],
          "R1 изменённая метка вне строк cause/note — отказ")
    check(m.edit_problems(good.replace(b"second line", b"second  line", 1), b_sha, n_cases=len(SPEC)) != [],
          "R1 изменённый текст — отказ")
    t = filled_md()
    moved = t.replace("\r\nnote (certainty: high): reason for AG-001, §2.1.", "", 1).replace(
        "> second line", "> second line\r\nnote (certainty: high): reason for AG-001, §2.1.", 1)
    check(m.edit_problems(moved.encode("utf-8"), b_sha, n_cases=len(SPEC)) != [], "R1 note не сразу после cause — отказ")
    missing = t.replace("\r\nnote (certainty: low): reason for AG-003, §2.1.", "", 1)
    check(m.edit_problems(missing.encode("utf-8"), b_sha, n_cases=len(SPEC)) != [], "R1 у случая нет note — отказ")
    double = t.replace("note (certainty: low): reason for AG-003, §2.1.",
                       "note (certainty: low): reason for AG-003, §2.1.\r\nnote (certainty: low): again", 1)
    check(m.edit_problems(double.encode("utf-8"), b_sha, n_cases=len(SPEC)) != [], "R1 две note подряд — отказ")
    check(m.edit_problems(good, "0" * 64, n_cases=len(SPEC)) != [], "R1 чужой хеш базы — отказ")
    check(m.edit_problems(base, b_sha, n_cases=len(SPEC)) != [], "R1 незаполненный .md (нет note) — отказ")


def g_causes(m) -> None:
    check(tuple(m.CAUSES) == CAUSES_T, "R2 CAUSES = пять причин записи в порядке шапки")
    cases = m.parse_cases(filled_md())
    check([(c["n"], c["item_id"], c["group"], c["causes"]) for c in cases] == [(n, i, g, [c]) for n, i, g, c, _ in SPEC],
          "R2 разбор: номер, item, группа, причина")
    check(m.cause_problems(cases, filled_md(), n_cases=len(SPEC)) == [], "R2 корректный файл — без замечаний")
    two = filled_md().replace("cause: ambiguous rule", "cause: ambiguous rule\r\ncause: rule gap", 1)
    check(any("AG-002" in p for p in m.cause_problems(m.parse_cases(two), two, n_cases=len(SPEC))), "R2 две причины — замечание с item")
    unk = filled_md().replace("cause: owner's error", "cause: owners error", 1)
    check(any("AG-005" in p for p in m.cause_problems(m.parse_cases(unk), unk, n_cases=len(SPEC))), "R2 причина не из списка — замечание")
    empty = filled_md().replace("cause: owner's error", "cause: ", 1)
    check(any("AG-005" in p for p in m.cause_problems(m.parse_cases(empty), empty, n_cases=len(SPEC))), "R2 пустая причина — замечание")
    alt = filled_md(causes=CAUSES_T[:4] + ("unclear",))
    check(m.cause_problems(m.parse_cases(alt), alt, n_cases=len(SPEC)) != [], "R2 список шапки ≠ CAUSES — замечание")
    dup = filled_md().replace("AG-004", "AG-003")
    check(m.cause_problems(m.parse_cases(dup), dup, n_cases=len(SPEC)) != [], "R2 повтор item — замечание")
    check(m.cause_problems(cases, filled_md(), n_cases=len(SPEC) + 1) != [], "R2 число случаев ≠ ожидаемого — замечание")
    bad_g = filled_md().replace(f"## {G_C} (1)", "## owner 0, second 0 (1)")
    check(m.cause_problems(m.parse_cases(bad_g), bad_g, n_cases=len(SPEC)) != [], "R2 неизвестная группа — замечание")


def g_csv(m) -> None:
    b = base_csv()
    check(m.render_csv(m.parse_csv(b)) == b, "R3 запись CSV воспроизводит исходные байты (BOM, CRLF, кавычки, переводы строк)")
    cases = m.parse_cases(filled_md())
    out = m.fill_csv(b, cases)
    a, z = read_csv(b), read_csv(out)
    check(len(a) == len(z) == len(SPEC), "R3 число строк не меняется")
    check(all({k: v for k, v in r.items() if k != "cause_owner"} == {k: v for k, v in s.items() if k != "cause_owner"}
              for r, s in zip(a, z)), "R3 все колонки, кроме cause_owner, без изменений")
    check([r["cause_owner"] for r in z] == [s[3] for s in SPEC], "R3 cause_owner = причины .md по item")
    check(sha(m.blank_csv(out)) == sha(b), "R3 очистка cause_owner возвращает хеш базы")
    check(m.csv_mismatches(out, cases) == [], "R3 обратное чтение: CSV и .md совпадают")
    wrong = out.replace(b"owner's error", b"rule gap")
    check(any("AG-005" in p for p in m.csv_mismatches(wrong, cases)), "R3 обратное чтение находит расхождение")
    for label, spec2 in (("чужой item", [SPEC[0], (2, "AG-099", G_A, "ambiguous rule", "medium")] + SPEC[2:]),
                         ("другой порядок", [SPEC[1], SPEC[0]] + SPEC[2:]),
                         ("другая группа", [SPEC[0], (2, "AG-002", G_B, "ambiguous rule", "medium")] + SPEC[2:])):
        try:
            m.fill_csv(base_csv(spec2), cases)
            ok = False
        except ValueError:
            ok = True
        check(ok, f"R3 {label} в CSV — отказ")
    try:
        m.fill_csv(out.replace(b"owner's error", b"rule gap"), cases)
        ok = m.blank_csv(out) == b
    except ValueError:
        ok = False
    check(ok, "R3 повторное заполнение уже заполненного CSV даёт тот же результат")


def g_counts(m) -> None:
    cases = m.parse_cases(filled_md())
    c = m.counts(cases)
    overall, by_group = recount()
    check(c["overall"] == overall, "R4 всего по причинам = независимый пересчёт")
    check(c["by_group"] == {g: by_group.get(g, {k: 0 for k in CAUSES_T}) for g in (G_A, G_B, G_C, G_D)},
          "R4 по группам = независимый пересчёт, все четыре группы")
    check(c["total"] == len(SPEC) and sum(c["overall"].values()) == len(SPEC), "R4 итог = число случаев")
    check(c["group_totals"] == {G_A: 2, G_B: 1, G_C: 1, G_D: 1}, "R4 итоги групп")
    check(list(c["overall"]) == list(CAUSES_T), "R4 порядок причин = порядок шапки")


def g_degenerate(m) -> None:
    check(m.parse_cases("") == [], "R5 пустой .md — пустой список")
    check(m.cause_problems([], "", n_cases=len(SPEC)) != [], "R5 пустой .md — замечание, не падение")
    check(m.edit_problems(b"", sha(base_md().encode()), n_cases=len(SPEC)) != [], "R5 пустой .md — отказ правок")
    try:
        m.fill_csv(b"", m.parse_cases(filled_md()))
        ok = False
    except ValueError:
        ok = True
    check(ok, "R5 пустой CSV — отказ")
    c = m.counts([])
    check(c["total"] == 0 and all(v == 0 for v in c["overall"].values()), "R5 счёт пустого — нули")


def g_run(m) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        md, cs, out = d / "r.md", d / "r.csv", d / "out" / "causes.json"
        md.write_bytes(filled_md().encode("utf-8"))
        cs.write_bytes(base_csv())
        b_md, b_cs = sha(base_md().encode("utf-8")), sha(base_csv())
        s = m.run(out, md_path=md, csv_path=cs, md_base_sha256=b_md, csv_base_sha256=b_cs, n_cases=len(SPEC),
                  identity={"git_commit": "x"})
        written = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        check(written.get("counts") == s["counts"] and s["counts"]["total"] == len(SPEC), "R6 сводка записана, счёт внутри")
        check(written.get("inputs", {}).get("csv", {}).get("sha256_after") == sha(cs.read_bytes()), "R6 SHA-256 CSV после записи")
        check(written.get("inputs", {}).get("md", {}).get("sha256") == sha(md.read_bytes()), "R6 SHA-256 .md")
        check([r["cause_owner"] for r in read_csv(cs.read_bytes())] == [x[3] for x in SPEC], "R6 CSV заполнен")
        check("AG-" not in out.read_text(encoding="utf-8"), "R6 в сводке нет item-уровня")
        out2 = d / "out" / "c2.json"
        cs.write_bytes(base_csv())
        try:
            m.run(out2, md_path=md, csv_path=cs, md_base_sha256="0" * 64, csv_base_sha256=b_cs, n_cases=len(SPEC),
                  identity={"git_commit": "x"})
            ok = False
        except SystemExit:
            ok = True
        check(ok and not out2.exists() and cs.read_bytes() == base_csv(), "R6 чужой хеш .md: отказ, ничего не записано")
        try:
            m.run(out2, md_path=md, csv_path=cs, md_base_sha256=b_md, csv_base_sha256="0" * 64, n_cases=len(SPEC),
                  identity={"git_commit": "x"})
            ok = False
        except SystemExit:
            ok = True
        check(ok and not out2.exists() and cs.read_bytes() == base_csv(), "R6 чужой хеш CSV: отказ, ничего не записано")
        try:
            m.run(out2, md_path=d / "none.md", csv_path=cs, md_base_sha256=b_md, csv_base_sha256=b_cs, n_cases=len(SPEC),
                  identity={"git_commit": "x"})
            ok = False
        except (SystemExit, FileNotFoundError):
            ok = True
        check(ok and not out2.exists(), "R5 нет файла .md — отказ")


GROUPS = [("R1 правки .md", g_edits), ("R2 причины", g_causes), ("R3 CSV", g_csv), ("R4 счёт", g_counts),
          ("R5 вырожденный ввод", g_degenerate), ("R6 run", g_run)]

MUTANTS = [
    ("note не удаляется при реконструкции", "if is_note and prev_cause:", "if False:", g_edits),
    ("хеш базы не сверяется", "if sha256(rebuilt) != base_sha256:", "if False:", g_edits),
    ("две причины проходят", "if len(c[\"causes\"]) != 1:", "if False:", g_causes),
    ("список шапки не сверяется", "if header != list(CAUSES):", "if False:", g_causes),
    ("CSV: порядок не сверяется", "if ids != [c[\"item_id\"] for c in cases]:", "if False:", g_csv),
    ("CSV: пишет не в cause_owner", "row[col] = cause", "row[\"cause_allowed\"] = cause", g_csv),
    ("счёт: группа теряется", "by_group[c[\"group\"]][cause] += 1", "pass", g_counts),
    ("run: CSV пишется до проверок", "    problems = edit_problems(", "    csv_path.write_bytes(b'');problems = edit_problems(", g_run),
]


def main() -> None:
    global SINK
    if not MODULE.is_file():
        check(False, f"нет модуля {MODULE.name}")
        raise AssertionError("провалено: модуль отсутствует")
    src = MODULE.read_text(encoding="utf-8")
    m = load(src)
    for name, g in GROUPS:
        print(f"\n[{name}]")
        g(m)
    print("\n[N мутанты]")
    for name, anchor, repl, g in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз")
            continue
        mm = load(src.replace(anchor, repl))
        SINK = []
        try:
            g(mm)
            caught = not all(SINK)
        except Exception:  # noqa: BLE001
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


def test_agreement_review_causes() -> None:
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
