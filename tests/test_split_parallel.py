# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_TESTS = str(PROJECT_ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import pandas as pd  # noqa: E402

import _untracked_data as ud  # noqa: E402
import filter_and_annotate as fa  # noqa: E402
import parquet_io as pio  # noqa: E402

GOLD_SAMPLE = PROJECT_ROOT / "data" / "annotation" / "sample_for_labeling.parquet"
RECALL_SAMPLE = PROJECT_ROOT / "data" / "annotation" / "filter_rejected_sample_2026-09-10.parquet"
V5_GROUPS = "P1 P2 U1 N1 N2"

# Ожидаемые размеры заданы в тесте, а не берутся из детектора.
# Күтілетін өлшемдер - pre-check құжатынан, детектордан емес.
EXPECTED_LABELLED = 620
EXPECTED_PARALLEL_LABELLED = 25
EXPECTED_PARALLEL_V5 = 2000

# Казахские буквы - свой литерал теста, не fa.KAZAKH_SPECIFIC (правило 1).
# Қазақ әріптері - тесттің өз литералы.
KZ_LETTERS = "әғқңөұүіһ"

KNOWN_DETECTOR_KZ_HALF: frozenset[str] = frozenset({
    "tgpost_@aqorda_resmi:32884",     # перевод; казахский заголовок без казахских букв
    "tgpost_@aqorda_resmi:32900",     # то же
    "tgpost_@bessimptomno:36775",     # русский пост, список имён прочитан как kz
    "tgpost_@bessimptomno:34915",     # русский пост, список «область - имя» как kz
    "tgpost_@tv24kz_kaz:52594",       # казахский пост; строка с именами после маски - ru
    "tgpost_@qazaqstantv:57599",      # 13 слов: казахский заголовок + строка расписания
})

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def kz_share(text: str) -> float:
    """Доля казахских букв среди всех букв. / Қазақ әріптерінің үлесі."""
    letters = [c for c in text.lower() if c.isalpha()]
    return sum(c in KZ_LETTERS for c in letters) / len(letters) if letters else 0.0


def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """620 размеченных (doc_id_v3, text) и подмножество v5: 620 + все parallel."""
    labelled = pd.concat(
        [pio.read_parquet(p, columns=["doc_id_v3", "text"]) for p in (GOLD_SAMPLE, RECALL_SAMPLE)],
        ignore_index=True,
    )
    v5 = ud.read_untracked_parquet(
        "v5", ["doc_id", "source", "language", "text", "build_run_id"],
        filters=[[("language", "==", "parallel")],
                 [("doc_id", "in", labelled["doc_id_v3"].tolist())]],
    )
    return labelled, v5


def split_defects(split, texts: dict[str, str]) -> list[str]:
    """Дефекты разбиения по документам; пустой список - все половины в порядке."""
    defects: list[str] = []
    for doc_id, text in texts.items():
        kz, ru = split(text)
        kz_blocks = [b for b in kz.split("\n\n") if b]
        ru_blocks = [b for b in ru.split("\n\n") if b]
        if not kz_blocks or not ru_blocks:
            defects.append(f"{doc_id}: пустая половина")
            continue
        in_order = True
        for blocks in (kz_blocks, ru_blocks):
            pos = 0
            for b in blocks:
                found = text.find(b, pos)
                if found < 0:
                    in_order = False
                    break
                pos = found + len(b)
        if not in_order:
            defects.append(f"{doc_id}: абзац не из текста или не по порядку")
        if set(kz_blocks) & set(ru_blocks):
            defects.append(f"{doc_id}: общий абзац в обеих половинах")
        expected = {"kz": [], "ru": []}
        for block in fa._split_blocks(text):
            lang, _ = fa._block_language(block)
            if lang is not None:
                expected[lang].append(block)
        if kz_blocks != expected["kz"] or ru_blocks != expected["ru"]:
            defects.append(f"{doc_id}: абзацы не по своим половинам")
        if kz_share(kz) <= kz_share(ru):
            defects.append(f"{doc_id}: казахская половина не казахская "
                           f"({kz_share(kz):.3f} ≤ {kz_share(ru):.3f})")
    return defects


def partition(defects: list[str]) -> tuple[list[str], set[str]]:
    """(нарушения разбиения, doc_id с не казахской казахской половиной)."""
    kz_half = {d.split(": ")[0] for d in defects if ": казахская половина" in d}
    return [d for d in defects if ": казахская половина" not in d], kz_half


def label_mismatches(rows: pd.DataFrame) -> list[str]:
    """doc_id, где detect_language ≠ language v5. / Белгі v5-пен сәйкес емес құжаттар."""
    return [
        d for d, t, s, lang in zip(rows["doc_id"], rows["text"], rows["source"], rows["language"])
        if fa.detect_language(t, comment=(s == "telegram_comment"))[0] != lang
    ]


def p1_p2_split(labelled: pd.DataFrame, v5: pd.DataFrame) -> dict[str, str]:
    print("\n[P1] parallel-документы среди 620 размеченных → две половины")
    split = getattr(fa, "split_parallel", None)
    check(callable(split), "fa.split_parallel существует")
    joined = labelled.merge(v5, left_on="doc_id_v3", right_on="doc_id", how="left",
                            suffixes=("_lab", ""))
    check(len(labelled) == EXPECTED_LABELLED, f"размеченных {len(labelled)} = {EXPECTED_LABELLED}")
    check(joined["doc_id"].notna().all() and (joined["text_lab"] == joined["text"]).all(),
          "все 620 найдены в v5 по doc_id_v3, тексты совпадают")
    par = joined[joined["language"] == "parallel"]
    texts620 = dict(zip(par["doc_id"], par["text"]))
    check(len(texts620) == EXPECTED_PARALLEL_LABELLED,
          f"parallel среди 620: {len(texts620)} = {EXPECTED_PARALLEL_LABELLED}")
    if callable(split):
        bad = split_defects(split, texts620)
        check(not bad, f"{len(texts620)} документов: дефектов {len(bad)} {bad[:3]}")

    print("\n[P2] все parallel-посты v5 → две половины")
    par5 = v5[v5["language"] == "parallel"]
    check(len(par5) == EXPECTED_PARALLEL_V5 and (par5["source"] == "telegram_post").all(),
          f"parallel в v5: {len(par5)} = {EXPECTED_PARALLEL_V5}, все — посты "
          f"(build {sorted(v5['build_run_id'].unique())})")
    if callable(split):
        spec, kz_half = partition(split_defects(split, dict(zip(par5["doc_id"], par5["text"]))))
        check(not spec, f"{len(par5)} постов: нарушений разбиения {len(spec)} {spec[:3]}")
        check(kz_half == KNOWN_DETECTOR_KZ_HALF,
              f"казахская половина не казахская ровно у {len(KNOWN_DETECTOR_KZ_HALF)} известных "
              f"(детектор): лишние {sorted(kz_half - KNOWN_DETECTOR_KZ_HALF)[:3]}, "
              f"исчезли {sorted(KNOWN_DETECTOR_KZ_HALF - kz_half)[:3]}")
    return texts620


def u1_labels_unchanged(v5: pd.DataFrame) -> None:
    print("\n[U1] метки детектора = language v5 (620 размеченных + все parallel-посты)")
    bad = label_mismatches(v5)
    check(not bad, f"{len(v5)} документов: расхождений {len(bad)} {bad[:3]}")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    split = getattr(fa, "split_parallel", None)
    if not callable(split):
        check(False, "fa.split_parallel существует")
        return
    ru = "Национальный банк сохранил базовую ставку на прежнем уровне до конца квартала."
    kz = "Ұлттық банк базалық мөлшерлемені тоқсан соңына дейін бұрынғы деңгейде сақтады."
    cases = {
        "пустая строка": ("", ("", "")),
        "пробелы и переводы строк": ("  \n\n \t", ("", "")),
        "без букв": ("➖➖➖\n\n12345 !!!", ("", "")),
        "None": (None, ("", "")),
        "NaN": (float("nan"), ("", "")),
        "pd.NA": (pd.NA, ("", "")),
        "один русский абзац": (ru, ("", ru)),
        "один казахский абзац": (kz, (kz, "")),
        "абзац короче порога детектора": ("Курс тенге", ("", "")),
        "два абзаца, kz затем ru": (f"{kz}\n\n{ru}", (kz, ru)),
        "разделитель без пустых строк": (f"{ru}\n➖➖➖\n{kz}", (kz, ru)),
    }
    for name, (text, expected) in cases.items():
        try:
            got = split(text)
        except Exception as exc:  # noqa: BLE001 - исключение и есть провал
            got = f"{type(exc).__name__}: {exc}"
        check(got == expected, f"{name} → {expected!r}" + ("" if got == expected else f", получено {got!r}"))


def n1_broken_wrappers(v5: pd.DataFrame, texts620: dict[str, str]) -> None:
    print("\n[N1] Отрицательный контроль: сломанные обёртки проваливают P1")
    split = getattr(fa, "split_parallel", None)
    if not callable(split):
        check(False, "fa.split_parallel существует")
        return

    def whole_twice(text):
        return text, text

    def swapped(text):
        k, r = split(text)
        return r, k

    def empty_ru(text):
        return split(text)[0], ""

    def first_block_each(text):
        k, r = split(text)
        return k.split("\n\n")[0], r.split("\n\n")[0]

    multi = {d: t for d, t in texts620.items()
             if min(len(h.split("\n\n")) for h in split(t)) > 1}
    for name, broken, texts in (
        ("весь текст в обеих половинах", whole_twice, texts620),
        ("половины переставлены", swapped, texts620),
        ("пустая русская половина", empty_ru, texts620),
        ("по одному абзацу на язык", first_block_each, multi),
    ):
        bad = split_defects(broken, texts)
        check(len(texts) > 0 and len(bad) >= len(texts),
              f"{name}: пойманы {len(bad)} дефектов на {len(texts)} документах")
    known = v5[v5["doc_id"].isin(KNOWN_DETECTOR_KZ_HALF)]
    _, kz_half = partition(split_defects(swapped, {**texts620, **dict(zip(known["doc_id"], known["text"]))}))
    check(len(known) == len(KNOWN_DETECTOR_KZ_HALF) and kz_half != KNOWN_DETECTOR_KZ_HALF,
          f"перестановка: сверка P2 с известным набором ловит {len(kz_half - KNOWN_DETECTOR_KZ_HALF)} лишних")


def n2_broken_detector(v5: pd.DataFrame, texts620: dict[str, str]) -> None:
    print("\n[N2] Отрицательный контроль: сломанный детектор проваливает U1")
    rows = v5[v5["doc_id"].isin(texts620)]
    original = fa._bilingual_blocks
    try:
        fa._bilingual_blocks = lambda text: False
        bad = label_mismatches(rows)
    finally:
        fa._bilingual_blocks = original
    check(len(rows) > 0 and set(bad) == set(texts620),
          f"_bilingual_blocks → False: расходятся {len(bad)} из {len(rows)} parallel-документов")


def main() -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    FAILURES.clear()
    print("=" * 78)
    print("split_parallel: половины параллельного поста, метки детектора не меняются")
    print("=" * 78)
    print("\n[v5] данные не из git")
    has_v5 = ud.requires("v5", "tests/test_split_parallel.py", V5_GROUPS, check)
    if has_v5:
        labelled, v5 = _load()
        texts620 = p1_p2_split(labelled, v5)
        u1_labels_unchanged(v5)
    d1_degenerate()
    if has_v5:
        n1_broken_wrappers(v5, texts620)
        n2_broken_detector(v5, texts620)
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if has_v5 else f"ЗАПУЩЕННЫЕ ПРОВЕРКИ ПРОЙДЕНЫ; {V5_GROUPS} — NOT RUN (см. выше)")
    print("=" * 78)


def test_split_parallel() -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main()


if __name__ == "__main__":
    # Режим скрипта: консоль в UTF-8 (в cp1251 нет казахских букв).
    # Скрипт режимі: консоль UTF-8.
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
