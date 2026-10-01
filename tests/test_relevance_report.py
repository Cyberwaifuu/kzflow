# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import relevance_cv as rcv  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    """Текст исключения или None. / Ерекшелік мәтіні немесе None."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _rr():
    import relevance_report as rr
    return rr


def evaluate_stub(thr: float, p: float) -> dict:
    """Минимальная запись evaluate() с нужными полями."""
    return {"thresholds_by_fold": {0: thr, 1: thr + 0.01},
            "unweighted": {"macro_f1": 0.7, "macro_f1_ci": [0.6, 0.8], "precision_on": p,
                           "precision_on_ci": [p - 0.05, p + 0.05], "recall_on": 0.9, "recall_on_ci": [0.85, 0.95],
                           "ap": 0.8},
            "precision_on_by_fold": {0: p - 0.02, 1: p + 0.02}, "macro_f1_at_0.5": 0.75,
            "frame_G": {"precision_on": p, "precision_on_ci": [p - 0.1, p + 0.1], "recall_on": 0.9},
            "frame_R": {"flagged_share": 0.2, "flagged_share_ci": [0.1, 0.3], "fp_share": 0.1, "fp_share_ci": [0.05, 0.2]},
            "k_of_K": [15, 19], "k_of_K_conf3": [10, 11], "recall_sample_offtopic_flagged": [12, 101],
            "v5_sample": {"share_mean": 0.3, "share_min": 0.25, "share_max": 0.35, "share_by_cell": {"mass|kw": 0.5}},
            "calibration": {"brier_raw": 0.15, "brier_platt": 0.12, "ece_raw": 0.1, "ece_platt": 0.03,
                            "reliability_raw": [], "reliability_platt": []}}


def g1_render() -> None:
    print("\n[G1] render: блоки из сводок и констант кода")
    rr = _rr()
    d = case_dir("g1")
    text = ("Recall target <!-- gen:const.recall_target -->old<!-- /gen --> inline.\n\n"
            "<!-- gen:c1.labels -->\nстарое\n<!-- /gen -->\n")
    out = rr.render(text, rr.Summaries(d))
    check(f"<!-- gen:const.recall_target -->{rcv.RECALL_TARGET:.2f}<!-- /gen -->" in out,
          f"константа из кода: {rcv.RECALL_TARGET:.2f}")
    check("pending" in out.split("<!-- gen:c1.labels -->")[1] and "старое" not in out,
          "нет сводки → явное pending, старый текст заменён")
    check(raises(rr.render, "<!-- gen:no.such.block -->x<!-- /gen -->", rr.Summaries(d)) is not None,
          "неизвестный блок → ошибка")


def g2_typed_numbers() -> None:
    print("\n[G2] typed_numbers: числа в прозе вне блоков")
    rr = _rr()
    clean = ("# Report 2026-10-02, commit 2bccd3b\n\n"
             "See §C1.5 and checkpoint 2 (a checkpoint-1 draft); items 1–5 done, п. 7 too.\n\n"
             "1. first item\n2. second\n\n"
             "Run `venv\\Scripts\\python scripts\\x.py --n 300` now.\n\n"
             "```powershell\nfoo 123\n```\n\n"
             "Value <!-- gen:const.recall_target -->0.90<!-- /gen --> from code.\n"
             "M1, M3 e5-small, v5, Frame G, C1.5, R.6 are names.\n")
    found = rr.typed_numbers(clean)
    check(found == [], f"даты, хэш, §, checkpoint, items, п., списки, код, блоки, имена → чисто {found}")
    dirty = clean + "\nThe precision was 0.62 and 19 documents.\n"
    found = rr.typed_numbers(dirty)
    check([t for _, t, _ in found] == ["0.62", "19"], f"отрицательный контроль: набранные числа пойманы {found}")


def g3_check() -> None:
    print("\n[G3] check: устаревший блок и набранное число — ошибки")
    rr = _rr()
    d = case_dir("g3")
    s = rr.Summaries(d)
    fresh = rr.render("Target <!-- gen:const.recall_target -->x<!-- /gen -->.\n", s)
    check(rr.check(fresh, s) == [], "свежий отчёт без чисел в прозе — чист")
    stale = fresh.replace(f"{rcv.RECALL_TARGET:.2f}", "0.95")
    problems = rr.check(stale, s)
    check(any("устарел" in p for p in problems), f"устаревший блок пойман {problems}")
    typed = fresh + "\nWe found 42 errors.\n"
    check(any("42" in p for p in rr.check(typed, s)), "набранное число поймано")


def g4_tables() -> None:
    print("\n[G4] Таблицы из синтетических сводок")
    rr = _rr()
    d = case_dir("g4")
    c1 = {"folds": {"merges": {"on|recall|mass": "on|gold|mass"},
                    "cell_sizes": {"on|gold|mass": 85, "on|recall|government": 5},
                    "cell_sizes_before_merge": {"on|gold|mass": 82, "on|recall|mass": 3, "on|recall|government": 5},
                    "merged_docs": {"on|recall|mass": [{"doc_id_v3": "a", "language": "ru", "label_topic": "[]"},
                                                       {"doc_id_v3": "b", "language": "ru", "label_topic": "[]"},
                                                       {"doc_id_v3": "c", "language": "kz", "label_topic": "[]"}]},
                    "table": [], "group_violations": []}}
    (d / "checkpoint1_summary.json").write_text(json.dumps(c1), encoding="utf-8")
    s = rr.Summaries(d)
    merge = rr.RENDERERS["c1.fold_merge"](s)
    check("on\\|recall\\|mass" in merge and "| 3 |" in merge and "| 82 |" in merge and "| 85 |" in merge
          and "`a`" in merge and "`c`" in merge,
          "слияние: 3 → 82 + 3 = 85, документы из сводки")
    cv = {"configs": {"m1|kw=self": {"variants": {"mean": evaluate_stub(0.25, 0.5), "ru": evaluate_stub(0.26, 0.51)},
                                     "final_threshold_all_620": {"mean": 0.24, "ru": 0.24, "unit": 0.25},
                                     "v5_hours_estimate": 0.1}}}
    (d / "cv_m1.json").write_text(json.dumps(cv), encoding="utf-8")
    acc = rr.RENDERERS["c2.results_accuracy"](rr.Summaries(d))
    rows = [ln for ln in acc.splitlines() if ln.startswith("| M1")]
    check(len(rows) == 2 and all("0.25–0.26" in r or "0.26–0.27" in r for r in rows),
          f"строка на конфигурацию × вариант, порог в строке: {len(rows)}")
    check("0.500 [0.450, 0.550]" in acc, "precision с CI из сводки")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    rr = _rr()
    d = case_dir("d1")
    check(rr.render("", rr.Summaries(d)) == "" and rr.typed_numbers("") == [], "пустой отчёт → пусто")
    check(raises(rr.render, "<!-- gen:const.recall_target -->x", rr.Summaries(d)) is not None,
          "блок без закрывающей метки → ошибка")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="relevance_report_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Отчёт из сводок: блоки, набранные числа, устаревшие блоки")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _rr()
        except ImportError as exc:
            check(False, f"relevance_report импортируется ({exc})")
        else:
            g1_render()
            g2_typed_numbers()
            g3_check()
            g4_tables()
            d1_degenerate()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_relevance_report(tmp_path: Path) -> None:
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
