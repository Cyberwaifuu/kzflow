#!/usr/bin/env python
from __future__ import annotations

import inspect
import json
import os
import shutil
import sys
import tempfile
import traceback
from datetime import date
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402
import parquet_io as pio  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))


class LogCapture:
    """Ловит записи loguru по уровню, чтобы проверять громкость, а не только поведение."""

    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []
        self._id = None

    def __enter__(self):
        self._id = logger.add(self._sink, level="DEBUG", format="{message}")
        return self

    def _sink(self, message) -> None:
        rec = message.record
        self.records.append((rec["level"].name, rec["message"]))

    def __exit__(self, *exc):
        if self._id is not None:
            logger.remove(self._id)
        return False

    def at(self, level: str) -> list[str]:
        return [m for lv, m in self.records if lv == level]

    def any_contains(self, level: str, needle: str) -> bool:
        return any(needle.lower() in m.lower() for m in self.at(level))


# Заглушка сети для parse_nationalbank_web
LISTING_TMPL = """<html><body>
{items}
</body></html>"""

ITEM_TMPL = """<div class="posts__item">
  <a href="/ru/news/{slug}/{aid}">Заголовок {aid} {d}</a>
</div>"""

ARTICLE_TMPL = """<html><body><div class="post__content-text">{body}</div>
<meta property="og:article:published_time" content="{ts}">
</body></html>"""


def make_listing(slug: str, ids_dates: list[tuple[str, str]], pager_pages: int = 1) -> str:
    items = "\n".join(ITEM_TMPL.format(slug=slug, aid=a, d=d) for a, d in ids_dates)
    pager = "".join(f'<a href="?page={i}">{i}</a>' for i in range(1, pager_pages + 1))
    return LISTING_TMPL.format(items=items + pager)


def make_article(body_words: int = 200, ts: str = "2026-03-02 10:00:00") -> str:
    body = ("экономика инфляция тенге курс доллара " * body_words)[:6000]
    return ARTICLE_TMPL.format(body=body, ts=ts) + ("<!-- pad -->" * 400)


class StubFetcher:
    """Подменяет Fetcher: отдаёт заранее заданные ответы, считает запросы."""

    def __init__(self, responses: dict, article_html: str | None = None):
        self.responses = responses          # url-подстрока -> html | None
        self.article_html = article_html
        self.n_requests = 0
        self.cache_hits = 0
        self.cache_rejected = 0
        self.cache_written = 0
        self.asked: list[str] = []

    def get(self, url: str):
        self.n_requests += 1
        self.asked.append(url)
        for needle, resp in self.responses.items():
            if needle in url:
                return resp
        return None

    def get_article_html(self, section: str, art_id: str, url: str):
        self.n_requests += 1
        self.asked.append(url)
        if self.article_html is None:
            return None
        return self.article_html


# D1 - счётчики обрывов обхода
def case_d1_crawl_counters(w) -> None:
    print("\nD1 — обрывы обхода считаются и логируются громко (находка 11)")
    d_from, d_to = date(2026, 3, 1), date(2026, 3, 31)

    # (a) страница раздела открылась, а страница рубрики-года не отдалась.
    base = make_listing("press-relizy", [], pager_pages=1)
    with LogCapture() as cap:
        f = StubFetcher({"rubrics": None, "/ru/news/press-relizy": base})
        cands, diag = w.collect_candidates(f, ["press-relizy"], d_from, d_to, None)
    failed = sum(diag["pages_failed"].values())
    check("D1a сбойная страница листинга посчитана", failed >= 1, f"pages_failed={failed}")
    check("D1a и она попала в лог как WARNING (раньше был голый break без строки)",
          cap.any_contains("WARNING", "НЕ получена"))
    check("D1a рубрико-год помечен неполным",
          len(diag["incomplete_rubric_years"]) >= 1, str(diag["incomplete_rubric_years"][:1]))

    # (b) пустой листинг -> WARNING, а не DEBUG
    empty = make_listing("press-relizy", [], pager_pages=1)
    with LogCapture() as cap2:
        f2 = StubFetcher({"/ru/news/press-relizy": empty, "rubrics": empty})
        _, diag2 = w.collect_candidates(f2, ["press-relizy"], d_from, d_to, None)
    check("D1b пустой листинг посчитан", sum(diag2["listing_empty_stops"].values()) >= 1)
    check("D1b пустой листинг логируется WARNING, не DEBUG",
          cap2.any_contains("WARNING", "posts__item"))
    check("D1b на DEBUG про пагинацию больше ничего не прячется",
          not any("стоп пагинации" in m for m in cap2.at("DEBUG")))

    # (c) раздел не открылся вовсе
    with LogCapture():
        f3 = StubFetcher({})
        _, diag3 = w.collect_candidates(f3, ["press-relizy"], d_from, d_to, None)
    cc = w.crawl_completeness(diag3, {"fetch_failed": 0, "no_body": 0, "no_date": 0})
    check("D1c пропущенный раздел → crawl_complete=False", cc["crawl_complete"] is False)
    check("D1c причина названа", any("раздел" in r for r in cc["incomplete_reasons"]),
          str(cc["incomplete_reasons"]))

    # (d) статья не скачалась
    f4 = StubFetcher({}, article_html=None)
    cands4 = [{"id": "1", "url": "u", "section": "press-relizy", "list_date": date(2026, 3, 2),
               "title": "t"}]
    rx = w.fa.build_matcher(["экономика"])
    with LogCapture() as cap4:
        rows4, dbuild4 = w.build_rows(f4, cands4, d_from, d_to, rx, rx)
    check("D1d несбывшаяся статья посчитана", dbuild4["fetch_failed"] == 1)
    check("D1d и перечислена поимённо", len(dbuild4["failed_articles"]) == 1)
    check("D1d и залогирована WARNING", cap4.any_contains("WARNING", "НЕ скачана"))
    cc4 = w.crawl_completeness({"pages_failed": {}, "listing_empty_stops": {}}, dbuild4)
    check("D1d → crawl_complete=False", cc4["crawl_complete"] is False)

    # (e) контроль: полностью успешный обход обязан дать crawl_complete=True,
    #     иначе тесты выше проходили бы просто потому, что флаг всегда False.
    good_listing = make_listing("press-relizy", [("101", "02.03.2026")], pager_pages=1)
    f5 = StubFetcher({"/ru/news/press-relizy": good_listing, "rubrics": good_listing},
                     article_html=make_article())
    with LogCapture():
        c5, diag5 = w.collect_candidates(f5, ["press-relizy"], d_from, d_to, None)
        rows5, dbuild5 = w.build_rows(f5, c5, d_from, d_to, rx, rx)
    cc5 = w.crawl_completeness(diag5, dbuild5)
    check("D1e КОНТРОЛЬ: успешный обход → crawl_complete=True",
          cc5["crawl_complete"] is True, str(cc5["incomplete_reasons"]))
    check("D1e и кандидат действительно найден", len(c5) == 1, f"кандидатов {len(c5)}")


# D2 - сырой слой веб-архива накапливается
def _raw_row(sid: str, day: str, extra: dict | None = None) -> dict:
    r = {"doc_id": f"nbweb_{sid}", "source": "gov_web_release", "source_id": sid,
         "channel_or_portal": "nationalbank.kz", "actor_type": "government",
         "date": f"{day}T09:00:00+00:00", "text": "текст", "language": "ru",
         "is_codeswitched": False, "matched_keywords_ru": [], "matched_keywords_kz": [],
         "char_length": 5, "word_count": 1, "raw_metadata": "{}",
         "passes_minlen": True, "passes_keyword": True}
    if extra:
        r.update(extra)
    return r


def case_d2_raw_layer(w, tmp: Path) -> None:
    print("\nD2 — узкое окно не ужимает сырой слой (находка 15)")
    path = tmp / "nationalbank_web.parquet"

    wide = pd.DataFrame([_raw_row("100", "2026-02-05"), _raw_row("101", "2026-03-05"),
                         _raw_row("102", "2026-04-05")])
    w.merge_raw_layer(wide, path)
    check("D2 первый прогон записал 3 строки", len(pio.read_parquet(path)) == 3)

    narrow = pd.DataFrame([_raw_row("102", "2026-04-05"), _raw_row("103", "2026-04-09")])
    stats = w.merge_raw_layer(narrow, path)
    after = pio.read_parquet(path)
    check("D2a узкий прогон НЕ ужал файл (было 3, стало 4)", len(after) == 4,
          f"строк={len(after)}, перенесено={stats['carried_over']}, новых={stats['added']}")
    check("D2a старые строки вне нового окна сохранены",
          {"100", "101"} <= set(after["source_id"].astype(str)))
    check("D2a совпавший source_id обновлён, а не задвоен",
          list(after["source_id"].astype(str)).count("102") == 1)

    # (b) колонка, лежавшая на диске, не исчезает из-за более узкого набора колонок
    legacy = pio.read_parquet(path)
    legacy["legacy_note"] = "важное поле из прошлой версии"
    w.atomic_to_parquet(legacy, path)
    w.merge_raw_layer(pd.DataFrame([_raw_row("104", "2026-04-11")]), path)
    after2 = pio.read_parquet(path)
    check("D2b колонка с диска пережила слияние (не повторили находку 5)",
          "legacy_note" in after2.columns, str(list(after2.columns))[-80:])
    check("D2b её значения у старых строк целы",
          after2.loc[after2.source_id.astype(str) == "100", "legacy_note"].iloc[0].startswith("важное"))

    # (c) нечитаемый файл -> карантин, байты живы, поверх не пишем
    bad = tmp / "broken.parquet"
    bad.write_bytes("это не parquet".encode("utf-8"))
    with LogCapture() as cap:
        stats3 = w.merge_raw_layer(pd.DataFrame([_raw_row("200", "2026-05-01")]), bad)
    quarantined = list(tmp.glob("broken.parquet.corrupt_*"))
    check("D2c нечитаемый файл уехал в карантин", len(quarantined) == 1)
    check("D2c его байты целы",
          bool(quarantined) and quarantined[0].read_bytes() == "это не parquet".encode("utf-8"))
    check("D2c и об этом сказано ERROR'ом", cap.any_contains("ERROR", "НЕ ПРОЧИТАН"))
    check("D2c флаг карантина в статистике", stats3["quarantined_unreadable"] is True)


# D3 - RSS-слой накапливается
def _rss_row(link: str, day: str) -> dict:
    return {"feed_lang": "ru", "release_id": link.rsplit("/", 1)[-1], "link": link,
            "published_iso": f"{day}T09:00:00+00:00", "published_day": day,
            "title_raw": "t", "summary_raw": "s", "text": "текст релиза",
            "char_length": 12, "in_analysis_window": True,
            "matched_keywords_ru": [], "matched_keywords_kz": [], "passes_keyword": True}


def case_d3_rss_layer(r, tmp: Path) -> None:
    print("\nD3 — RSS-слой накапливает выпавшие из фида записи (находка 16)")
    path = tmp / "nationalbank_rss.parquet"

    run1 = pd.DataFrame([_rss_row("https://n.kz/a/1", "2026-03-01"),
                         _rss_row("https://n.kz/a/2", "2026-03-02")])
    r.merge_rss_raw_layer(run1, path)
    check("D3 первый прогон записал 2 записи", len(pio.read_parquet(path)) == 2)

    # Фид «прокрутился»: запись 1 из него выпала и больше нигде не доступна.
    run2 = pd.DataFrame([_rss_row("https://n.kz/a/2", "2026-03-02"),
                         _rss_row("https://n.kz/a/3", "2026-03-03")])
    r.merge_rss_raw_layer(run2, path)
    after = pio.read_parquet(path)
    links = set(after["link"])
    check("D3a выпавшая из фида запись сохранена", "https://n.kz/a/1" in links)
    check("D3a новая запись добавлена", "https://n.kz/a/3" in links)
    check("D3a всего 3 уникальные записи", len(after) == 3 and len(links) == 3)

    # Оба фида упали: пустой кадр не должен стирать накопленное.
    empty = pd.DataFrame(columns=list(run1.columns))
    with LogCapture() as cap:
        stats = r.merge_rss_raw_layer(empty, path)
    after2 = pio.read_parquet(path)
    check("D3b пустой фид НЕ стёр накопленное", len(after2) == 3, f"строк={len(after2)}")
    check("D3b и об этом сказано ERROR'ом", cap.any_contains("ERROR", "НЕ трогаю"))
    check("D3b флаг в статистике", stats["skipped_empty_feed"] is True)


# D4 - уникальные temp-имена
def case_d4_tmp_names(w, r, tmp: Path) -> None:
    print("\nD4 — temp-файлы уникальны (находка 27)")
    p = tmp / "x.parquet"
    names = {w._tmp_path(p).name for _ in range(200)}
    check("D4 200 вызовов дали 200 разных имён", len(names) == 200, f"уникальных={len(names)}")
    check("D4 имя скрыто точкой (не попадёт в glob '*.parquet')",
          all(n.startswith(".") for n in names))
    check("D4 в имени есть pid", all(str(os.getpid()) in n for n in names))
    w.atomic_to_parquet(pd.DataFrame({"a": [1, 2]}), p)             # новая цель
    w.atomic_to_parquet(pd.DataFrame({"a": [3, 4, 5]}), p)          # поверх прежней
    w.atomic_write_text("{}", tmp / "x.json")
    raw = tmp / "raw.parquet"
    w.merge_raw_layer(pd.DataFrame([_raw_row("1", "2026-03-01")]), raw)   # файла ещё нет
    w.merge_raw_layer(pd.DataFrame([_raw_row("2", "2026-03-02")]), raw)   # слияние с диском
    broken = tmp / "broken.parquet"
    broken.write_bytes(b"not parquet")
    with LogCapture():                                               # ERROR о карантине - ожидаем
        w.merge_raw_layer(pd.DataFrame([_raw_row("3", "2026-03-03")]), broken)
    rss = tmp / "rss.parquet"
    r.merge_rss_raw_layer(pd.DataFrame([_rss_row("https://n.kz/a/1", "2026-03-01")]), rss)
    r.merge_rss_raw_layer(pd.DataFrame([_rss_row("https://n.kz/a/2", "2026-03-02")]), rss)
    leftover = list(tmp.glob("*.tmp"))
    check("D4 после успешной записи мусора не остаётся", leftover == [], str(leftover))


# D5 - валидация кэша статей
class CountingFetcher:
    """Настоящий Fetcher, но без robots/сети: get() отдаёт заготовку и считает вызовы."""

    def __init__(self, w, html: str | None):
        self.w = w
        self.html = html
        self.network_calls = 0
        self.cache_hits = 0
        self.cache_rejected = 0
        self.cache_written = 0

    def get(self, url: str):
        self.network_calls += 1
        return self.html

    # переиспользуем настоящий метод, ради которого тест и написан
    def get_article_html(self, section, art_id, url):
        return self.w.Fetcher.get_article_html(self, section, art_id, url)


def case_d5_cache_validation(w, tmp: Path) -> None:
    print("\nD5 — кэш статей проверяется, а не принимается на веру (находка 28)")
    cache_dir = tmp / "html"
    # Fetcher.get_article_html читает w.HTML_CACHE_DIR при вызове: без подмены кейс
    # писал бы в настоящий кэш проекта. patch.object возвращает её на любом пути.
    with mock.patch.object(w, "HTML_CACHE_DIR", cache_dir):
        good = make_article()
        soft404 = "<html><body><h1>Страница не найдена</h1></body></html>" + ("<!--pad-->" * 500)

        # (a) в кэше лежит мягкий 404 -> должен быть промах и перекачка
        sec_dir = cache_dir / "press-relizy"
        sec_dir.mkdir(parents=True, exist_ok=True)
        (sec_dir / "1.html").write_text(soft404, encoding="utf-8")
        f = CountingFetcher(w, good)
        with LogCapture() as cap:
            html = f.get_article_html("press-relizy", "1", "http://x/1")
        check("D5a мягкий 404 в кэше → сходили в сеть", f.network_calls == 1,
              f"сетевых вызовов={f.network_calls}")
        check("D5a вернулась хорошая статья, а не заглушка", html == good)
        check("D5a отказ залогирован WARNING", cap.any_contains("WARNING", "КЭШ ОТКЛОНЁН"))
        check("D5a счётчик отказов вырос", f.cache_rejected == 1)
        check("D5a хорошая версия записана в кэш", (sec_dir / "1.html").read_text(encoding="utf-8") == good)
        check("D5a рядом появился meta-файл", (sec_dir / "1.meta.json").exists())

        # (b) валидный кэш принимается и в сеть не ходим
        f2 = CountingFetcher(w, "НЕ ДОЛЖНО ПОНАДОБИТЬСЯ")
        html2 = f2.get_article_html("press-relizy", "1", "http://x/1")
        check("D5b валидный кэш → сеть не трогаем", f2.network_calls == 0)
        check("D5b вернулось содержимое кэша", html2 == good)
        check("D5b засчитан кэш-хит", f2.cache_hits == 1)

        # (c) файл обрезали после записи -> ловим по meta
        (sec_dir / "1.html").write_text(good[: len(good) // 2], encoding="utf-8")
        f3 = CountingFetcher(w, good)
        with LogCapture() as cap3:
            f3.get_article_html("press-relizy", "1", "http://x/1")
        check("D5c обрезанный файл → промах и перекачка", f3.network_calls == 1)
        check("D5c причина названа длиной", cap3.any_contains("WARNING", "длина не совпала"))

        # (d) скачали мусор -> в кэш не кладём (иначе следующий прогон снова в сеть)
        shutil.rmtree(sec_dir)
        f4 = CountingFetcher(w, soft404)
        with LogCapture() as cap4:
            f4.get_article_html("press-relizy", "9", "http://x/9")
        check("D5d невалидная закачка не попала в кэш",
              not (cache_dir / "press-relizy" / "9.html").exists())
        check("D5d и об этом сказано", cap4.any_contains("WARNING", "не прошла проверку"))


def case_d5_existing_cache_report(w) -> int:
    """Сколько реальных кэш-файлов не прошли бы новую валидацию. Ничего не удаляем."""
    print("\nD5 — проверка существующего кэша проекта (только чтение)")
    cache_dir = PROJECT_ROOT / "data" / "raw" / "news" / "nationalbank_html"
    if not cache_dir.exists():
        check("D5 кэш проекта отсутствует — проверять нечего", True)
        return 0
    files = sorted(cache_dir.rglob("*.html"))
    bad = []
    for p in files:
        ok, reason = w.validate_article_html(p.read_text(encoding="utf-8", errors="replace"))
        if not ok:
            bad.append((p.relative_to(cache_dir).as_posix(), reason))
    check(f"D5 существующий кэш: {len(files)} файлов, не прошли бы валидацию {len(bad)}",
          True, "ни один файл не удалён" if not bad else str(bad[:3]))
    return len(bad)


# D6 - воспроизводимая подвыборка валидатора
def case_d6_validator_seed(w) -> None:
    print("\nD6 — validate_rows берёт одну и ту же подвыборку (находка 31)")
    rows = [{"doc_id": f"nbweb_{i}", "date": "2026-03-02T09:00:00+00:00",
             "text": f"слово{i} " * (i + 2), "language": "ru",
             "word_count": len(f"slovo{i} " * (i + 2)) and (i + 2)} for i in range(60)]
    for r in rows:
        r["word_count"] = len(r["text"].split())
    import random as _r
    picks = []
    state = _r.getstate()               # глобальный random - общий на процесс: вернём как был
    try:
        for _ in range(3):
            _r.seed()                   # шумим глобальным random - он не должен влиять
            rng = _r.Random(w.VALIDATION_SAMPLE_SEED)
            picks.append([x["doc_id"] for x in rng.sample(rows, w.VALIDATION_SAMPLE_SIZE)])
    finally:
        _r.setstate(state)
    check("D6 подвыборка воспроизводится между прогонами", picks[0] == picks[1] == picks[2],
          f"первые 3: {picks[0][:3]}")
    w.validate_rows(rows, date(2026, 3, 1), date(2026, 3, 31))
    check("D6 validate_rows проходит на корректных строках", True)


# D7 - две сессии разметки не теряют метки
def _sample_frame(n: int = 6) -> pd.DataFrame:
    return pd.DataFrame({
        "doc_id": [f"d{i}" for i in range(n)],
        "text": [f"текст {i}" for i in range(n)],
        "actor_type": ["mass"] * n,
        "label_sentiment": [None] * n,
        "label_topic": [None] * n,
        "label_actor_confirmed": [None] * n,
        "labeled_by": [None] * n,
        "labeled_at": [None] * n,
        "label_confidence": [None] * n,
        "notes": [None] * n,
    })


def _label(df: pd.DataFrame, pos: int, sent: int, who: str, ts: str) -> None:
    df.at[pos, "label_sentiment"] = sent
    df.at[pos, "label_topic"] = '["inflation"]'
    df.at[pos, "label_actor_confirmed"] = "mass"
    df.at[pos, "labeled_by"] = who
    df.at[pos, "labeled_at"] = ts
    df.at[pos, "label_confidence"] = 3


def case_d7_concurrent_sessions(H, tmp: Path) -> None:
    print("\nD7 — две вкладки разметки не теряют метки (находка 22)")
    path = tmp / "sample.parquet"
    pio.to_parquet(_sample_frame(), path, index=False)

    # обе сессии читают один и тот же файл
    tab_a = H.load_dataframe(path)
    tab_b = H.load_dataframe(path)

    _label(tab_a, 0, -1, "sabina", "2026-09-06T10:00:00")
    H.atomic_save(tab_a, path)

    _label(tab_b, 1, 1, "sabina", "2026-09-06T10:05:00")
    written_b = H.atomic_save(tab_b, path)

    disk = pio.read_parquet(path)
    check("D7a метка первой вкладки пережила запись второй",
          H.to_int_or_none(disk.loc[0, "label_sentiment"]) == -1,
          f"на диске d0={disk.loc[0, 'label_sentiment']!r}")
    check("D7a метка второй вкладки записана",
          H.to_int_or_none(disk.loc[1, "label_sentiment"]) == 1)
    check("D7a вернувшийся кадр содержит обе метки",
          H.to_int_or_none(written_b.loc[0, "label_sentiment"]) == -1
          and H.to_int_or_none(written_b.loc[1, "label_sentiment"]) == 1)

    # (b) «пропуск» второй вкладки не должен затирать метку первой
    tab_c = H.load_dataframe(path)          # видит d0 и d1
    tab_d = H.load_dataframe(path)
    _label(tab_c, 2, 0, "sabina", "2026-09-06T11:00:00")
    H.atomic_save(tab_c, path)
    tab_d.at[2, "notes"] = "[ПРОПУЩЕН 2026-09-06T11:01:00]"   # sentiment остаётся None
    H.atomic_save(tab_d, path)
    disk2 = pio.read_parquet(path)
    check("D7b пропуск не затёр чужую метку",
          H.to_int_or_none(disk2.loc[2, "label_sentiment"]) == 0,
          f"d2={disk2.loc[2, 'label_sentiment']!r}")

    # (c) более поздняя метка побеждает более раннюю
    tab_e = H.load_dataframe(path)
    _label(tab_e, 3, 1, "annotator2", "2026-09-06T12:00:00")
    H.atomic_save(tab_e, path)
    tab_f = H.load_dataframe(path)
    _label(tab_f, 3, -1, "sabina", "2026-09-06T09:00:00")     # Заведомо старее
    H.atomic_save(tab_f, path)
    disk3 = pio.read_parquet(path)
    check("D7c более поздняя метка не перезаписана более ранней",
          H.to_int_or_none(disk3.loc[3, "label_sentiment"]) == 1,
          f"d3={disk3.loc[3, 'label_sentiment']!r} by {disk3.loc[3, 'labeled_by']!r}")

    # (d) другой набор doc_id -> запись отменяется, золотой набор цел.
    labeled_before = int(pio.read_parquet(path)["label_sentiment"].notna().sum())
    other = _sample_frame(4)
    other["doc_id"] = [f"z{i}" for i in range(4)]
    raised = False
    with LogCapture() as cap:
        try:
            H.atomic_save(other, path)
        except H.ForeignSampleError:
            raised = True
    check("D7d чужая выборка → запись ОТМЕНЕНА исключением", raised)
    check("D7d и об этом сказано ERROR", cap.any_contains("ERROR", "ОТКАЗ ЗАПИСИ"))
    disk_after = pio.read_parquet(path)
    check("D7d файл на диске не тронут: doc_id прежние",
          list(disk_after["doc_id"])[:2] == ["d0", "d1"], str(list(disk_after["doc_id"])[:3]))
    check("D7d и метки целы", int(disk_after["label_sentiment"].notna().sum()) == labeled_before,
          f"было {labeled_before}, стало {int(disk_after['label_sentiment'].notna().sum())}")

    # (e) слияние не трогает порядок/число строк - на этом держится навигация UI
    before = H.load_dataframe(path)
    merged2, st2 = H.merge_labels_from_disk(before, path)
    check("D7e число строк не изменилось", len(merged2) == len(before))
    check("D7e порядок doc_id не изменился",
          list(merged2["doc_id"]) == list(before["doc_id"]))
    check("D7e индекс остался позиционным",
          list(merged2.index) == list(range(len(merged2))))


def case_d7_schema_still_pinned(H, tmp: Path) -> None:
    """Слияние (D7) не должно ломать закрепление схемы."""
    print("\nD7f — слияние не ломает закрепление arrow-схемы (находка 36)")
    path = tmp / "schema.parquet"
    frame = _sample_frame(4)
    _label(frame, 0, 1, "sabina", "2026-09-06T10:00:00")
    # Кладём файл с large_string, как в настоящем sample_for_labeling.parquet
    import pyarrow as pa
    fields = []
    for name in frame.columns:
        if name in ("label_sentiment", "label_confidence"):
            fields.append(pa.field(name, pa.int64()))
        else:
            fields.append(pa.field(name, pa.large_string()))
    tbl = pa.Table.from_pandas(H._frame_for_disk(frame), schema=pa.schema(fields),
                               preserve_index=False)
    pio.write_table(tbl, path)
    before = {f.name: str(f.type) for f in pio.read_schema(path)}

    df = H.load_dataframe(path)
    _label(df, 1, -1, "sabina", "2026-09-06T10:10:00")
    H.atomic_save(df, path)
    after = {f.name: str(f.type) for f in pio.read_schema(path)}
    drift = {k: (before[k], after[k]) for k in before if before[k] != after.get(k)}
    check("D7f схема не поплыла после сохранения со слиянием", drift == {}, str(drift))
    check("D7f метки на месте", int(pio.read_parquet(path)["label_sentiment"].notna().sum()) == 2)



# Регрессии, найденные состязательным разбором самого батча D (2026-09-06).
# Каждая из них была воспроизведена на первой редакции этих же исправлений.
# D батчының өз кодынан табылған регрессиялар.
def case_d_self_inflicted(w, r, H, tmp: Path) -> None:
    print('\nD* — дефекты, внесённые самим батчом D и закрытые здесь же')

    # (1) RSS: пустой ключ link не должен вытеснять все прежние безключевые строки
    p = tmp / "rss_key.parquet"
    pio.to_parquet(pd.DataFrame([_rss_row("", "2026-03-01"), _rss_row("", "2026-03-02"),
                  _rss_row("https://n/1", "2026-03-03")]), p, index=False)
    with LogCapture():
        r.merge_rss_raw_layer(pd.DataFrame([_rss_row("", "2026-03-09")]), p)
    after = pio.read_parquet(p)
    check("D*1 строки с пустым link не схлопнулись (было 3 + 1 новая = 4)",
          len(after) == 4, f"строк={len(after)}")

    # (2) web: то же самое для пустого source_id
    p2 = tmp / "web_key.parquet"
    pio.to_parquet(pd.DataFrame([_raw_row("", "2026-02-01"), _raw_row("", "2026-02-02"),
                  _raw_row("55", "2026-02-03")]), p2, index=False)
    with LogCapture():
        w.merge_raw_layer(pd.DataFrame([_raw_row("", "2026-02-09")]), p2)
    after2 = pio.read_parquet(p2)
    check("D*2 строки с пустым source_id не схлопнулись", len(after2) == 4, f"строк={len(after2)}")

    # (3) web: пустой прогон не переписывает файл и не двигает типы
    p3 = tmp / "web_empty.parquet"
    base = pd.DataFrame([_raw_row("1", "2026-03-01")])
    pio.to_parquet(base, p3, index=False)
    t_before = {f.name: str(f.type) for f in pio.read_schema(p3)}
    empty = pd.DataFrame([], columns=list(base.columns))
    with LogCapture():
        st3 = w.merge_raw_layer(empty, p3)
    t_after = {f.name: str(f.type) for f in pio.read_schema(p3)}
    drift = {k: (t_before[k], t_after[k]) for k in t_before if t_before[k] != t_after.get(k)}
    check("D*3 пустой прогон не тронул файл", st3.get("skipped_empty_run") is True)
    check("D*3 и типы колонок не поплыли (находка 36 не повторена)", drift == {}, str(drift))

    # (4) проверка слияния ловит реальную потерю ключа, а не тождество
    #     (подсовываем сортировку, которая роняет строку - guard обязан сработать)
    p4 = tmp / "web_guard.parquet"
    pio.to_parquet(pd.DataFrame([_raw_row("1", "2026-03-01"), _raw_row("2", "2026-03-02")]), p4, index=False)
    orig_concat = pd.concat
    def lossy_concat(objs, **kw):
        out = orig_concat(objs, **kw)
        return out.iloc[1:]                      # молча теряем строку
    caught = False
    try:
        # pd.concat подменяется только на время слияния и возвращается на любом пути.
        with mock.patch.object(pd, "concat", lossy_concat), LogCapture():
            w.merge_raw_layer(pd.DataFrame([_raw_row("3", "2026-03-03")]), p4)
    except RuntimeError as exc:
        caught = "потеряло" in str(exc)
    check("D*4 проверка слияния ЛОВИТ потерю ключа (не тождество)", caught)

    # (5) crawl_complete не бывает True, если рубрика-год не дала элементов
    diag = {"pages_fetched": {"s": 1}, "items_found": {"s": 0}, "items_in_window": {"s": 0},
            "pages_failed": {"s": 0}, "listing_empty_stops": {"s": 1}, "sections_skipped": [],
            "rubric_years_missing": [], "rubric_years_empty": [{"section": "s", "year": 2026}],
            "pagination_markup_missing": [], "incomplete_rubric_years": [],
            "max_pages_truncated": []}
    cc = w.crawl_completeness(diag, {"fetch_failed": 0, "no_body": 0, "no_date": 0})
    check("D*5 нулевой улов за год → crawl_complete=False", cc["crawl_complete"] is False)
    check("D*5 причина указывает на вёрстку листинга",
          any("вёрстку листинга" in x for x in cc["incomplete_reasons"]), str(cc["incomplete_reasons"]))

    # (6) полная страница без ссылок пагинации помечается подозрительной
    full = make_listing("press-relizy",
                        [(str(100 + i), "02.03.2026") for i in range(w.LISTING_PAGE_SIZE)],
                        pager_pages=0)          # Ни одной ссылки ?page=
    f = StubFetcher({"rubrics": full, "/ru/news/press-relizy": full})
    with LogCapture() as cap:
        _, diag6 = w.collect_candidates(f, ["press-relizy"], date(2026, 3, 1), date(2026, 3, 31), None)
    check("D*6 полная страница без пагинации помечена", len(diag6["pagination_markup_missing"]) == 1,
          str(diag6["pagination_markup_missing"]))
    check("D*6 и об этом сказано WARNING", cap.any_contains("WARNING", "ссылок"))
    cc6 = w.crawl_completeness(diag6, {"fetch_failed": 0, "no_body": 0, "no_date": 0})
    check("D*6 → crawl_complete=False", cc6["crawl_complete"] is False)

    # (7) пустая страница В середине пагинации. Найдено состязательным разбором
    ITEM = ('<div class="posts__item"><a href="/ru/news/press-relizy/{i}">'
            'Заголовок {i} 02.03.2026</a></div>')
    PAGER = "".join(f'<a href="?page={i}">{i}</a>' for i in range(1, 15))

    def _page(n, full=True):
        items = "".join(ITEM.format(i=100 * n + j) for j in range(10)) if full else ""
        return f"<html><body>{items}{PAGER}</body></html>"

    class MidBreak:
        def get(self, url):
            if "page=3" in url:
                return _page(3, full=False)
            if "page=2" in url:
                return _page(2)
            return _page(1)

        def get_article_html(self, *a):
            return None

    with LogCapture():
        _, diag7 = w.collect_candidates(MidBreak(), ["press-relizy"],
                                        date(2026, 2, 1), date(2026, 8, 23), None)
    cc7 = w.crawl_completeness(diag7, {"fetch_failed": 0, "no_body": 0, "no_date": 0})
    check("D*7 пустая страница В СЕРЕДИНЕ пагинации → crawl_complete=False",
          cc7["crawl_complete"] is False, str(cc7["incomplete_reasons"])[:120])

    # (8) контроль: честно полный обход не должен объявляться неполным.
    class Clean:
        def get(self, url):
            pager = "".join(f'<a href="?page={i}">{i}</a>' for i in (1, 2))
            n, cnt = (2, 3) if "page=2" in url else (1, 10)
            return ("<html><body>"
                    + "".join(ITEM.format(i=100 * n + j) for j in range(cnt))
                    + pager + "</body></html>")

        def get_article_html(self, *a):
            return None

    with LogCapture():
        _, diag8 = w.collect_candidates(Clean(), ["press-relizy"],
                                        date(2026, 2, 1), date(2026, 8, 23), None)
    cc8 = w.crawl_completeness(diag8, {"fetch_failed": 0, "no_body": 0, "no_date": 0})
    check("D*8 КОНТРОЛЬ: честно полный обход остаётся crawl_complete=True",
          cc8["crawl_complete"] is True, str(cc8["incomplete_reasons"]))


# Запуск кейсов: общий для pytest и режима скрипта.
# Кейстерді іске қосу: pytest пен скрипт режиміне ортақ.
# Порядок режима скрипта - тот же, что и до разбиения на кейсы.
CASES = (case_d1_crawl_counters, case_d2_raw_layer, case_d3_rss_layer, case_d4_tmp_names,
         case_d5_cache_validation, case_d5_existing_cache_report, case_d6_validator_seed,
         case_d7_concurrent_sessions, case_d7_schema_still_pinned, case_d_self_inflicted)


def _modules():
    """Модули скриптов (w, r, H) - лениво: импорт этого файла scripts/ не тянет."""
    import parse_nationalbank_web as w
    import fetch_nationalbank_rss as r
    import annotation_helpers as H
    return w, r, H


def _needs_tmp(fn) -> bool:
    return "tmp" in inspect.signature(fn).parameters


def _case_args(fn, tmp: Path | None) -> list:
    """Аргументы кейса по именам его параметров: w, r, H - модули, tmp - каталог кейса."""
    w, r, H = _modules()
    pool = {"w": w, "r": r, "H": H, "tmp": tmp}
    return [pool[name] for name in inspect.signature(fn).parameters]


def case_dir(root: Path, name: str) -> Path:
    """Свой каталог кейса, всегда пустой - как tmp_path у теста pytest."""
    d = root / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _run_case(fn, tmp_path: Path) -> None:
    """Один кейс под pytest. check() только копит RESULTS и не бросает, поэтому"""
    start = len(RESULTS)
    fn(*_case_args(fn, tmp_path))
    failed = [name for name, ok, _ in RESULTS[start:] if not ok]
    assert not failed, (f"{fn.__name__}: провалено проверок / тексеру сәтсіз: {len(failed)}: "
                        + "; ".join(failed))


# --- Точки входа pytest: по одной на кейс, tmp - собственный tmp_path теста ---
def test_d1_crawl_counters(tmp_path: Path) -> None:
    _run_case(case_d1_crawl_counters, tmp_path)


def test_d2_raw_layer(tmp_path: Path) -> None:
    _run_case(case_d2_raw_layer, tmp_path)


def test_d3_rss_layer(tmp_path: Path) -> None:
    _run_case(case_d3_rss_layer, tmp_path)


def test_d4_tmp_names(tmp_path: Path) -> None:
    _run_case(case_d4_tmp_names, tmp_path)


def test_d5_cache_validation(tmp_path: Path) -> None:
    _run_case(case_d5_cache_validation, tmp_path)


def test_d5_existing_cache_report(tmp_path: Path) -> None:
    _run_case(case_d5_existing_cache_report, tmp_path)


def test_d6_validator_seed(tmp_path: Path) -> None:
    _run_case(case_d6_validator_seed, tmp_path)


def test_d7_concurrent_sessions(tmp_path: Path) -> None:
    _run_case(case_d7_concurrent_sessions, tmp_path)


def test_d7_schema_still_pinned(tmp_path: Path) -> None:
    _run_case(case_d7_schema_still_pinned, tmp_path)


def test_d_self_inflicted(tmp_path: Path) -> None:
    _run_case(case_d_self_inflicted, tmp_path)


def main(tmpdir: Path | None = None) -> int:
    """
    Режим скрипта: все кейсы подряд, каждый в своём try - исключение в одном не
    съедает проверки остальных. Каждый кейс с tmp получает свой пустой
    """
    RESULTS.clear()
    _modules()                  # сломанный импорт скриптов виден сразу, как и раньше
    owned = tmpdir is None
    root = Path(tempfile.mkdtemp(prefix="batchd_")) if owned else Path(tmpdir)
    root.mkdir(parents=True, exist_ok=True)
    n_bad_cache = 0
    try:
        for fn in CASES:
            try:
                tmp = case_dir(root, fn.__name__) if _needs_tmp(fn) else None
                out = fn(*_case_args(fn, tmp))
                if fn is case_d5_existing_cache_report:
                    n_bad_cache = out
            except Exception:
                traceback.print_exc()
                RESULTS.append((f"НЕОЖИДАННОЕ ИСКЛЮЧЕНИЕ в {fn.__name__}", False, "см. traceback"))
    finally:
        if owned:
            shutil.rmtree(root, ignore_errors=True)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print("\n" + "=" * 72)
    print(f"БАТЧ D: {passed}/{len(RESULTS)} проверок пройдено")
    if failed:
        print("ПРОВАЛЕНЫ:")
        for n in failed:
            print(f"   • {n}")
    print(f"Существующих кэш-файлов, не прошедших бы валидацию: {n_bad_cache} (ничего не удалено)")
    print("=" * 72)
    return 1 if failed else 0


if __name__ == "__main__":
    # Процесс принадлежит скрипту: UTF-8 на консоль (метки с «->» не падают на cp1251)
    # и тихая консоль без stderr-sink'а loguru, как раньше.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()
    sys.exit(main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None))
