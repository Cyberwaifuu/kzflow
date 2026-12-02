# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _untracked_data as ud  # noqa: E402
import annotation_helpers as H  # noqa: E402
import coder2_package as cp  # noqa: E402
import parquet_io as pio  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "agreement_v13.py"
IMPORT_MODULE = PROJECT_ROOT / "scripts" / "coder2_import.py"
TL_MODULE = PROJECT_ROOT / "scripts" / "training_labels.py"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
ASTANA = timezone(timedelta(hours=5))
# Решение 2026-10-23, переписано вручную.
ALLOCATION_LITERAL = {f"{layer}|{band}": n for layer in ("government", "blogger", "mass")
                      for band, n in (("P3", 70), ("P2", 20), ("P1", 5), ("P0", 5))}
DEADLINE_LITERAL = datetime(2026, 10, 29, 0, 0, tzinfo=ASTANA)      # сохранение строго раньше: 28.10 23:59
CALIB_CASES_LITERAL = list(range(1, 11))
# Лист «Разметка - коротко» (2026-10-23): пример 1...10 -> случай калибровки и ответ примера.
BRIEF_CASES_LITERAL = (2, 5, 3, 4, 6, 1, 9, 10, 7, 8)
BRIEF_ANSWERS_LITERAL = [("economic", 1), ("economic", -1), ("economic", 0), ("economic", 1), ("off_topic", 0),
                         ("economic", 0), ("economic", 0), ("economic", -1), ("off_topic", 0), ("off_topic", 0)]
FRAUD_LINE_LITERAL = "мошенничество между частными лицами, пирамиды, контрабанда"     # §3.10 v1.3, дословно


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                  # dataclass ищет модуль в sys.modules при загрузке
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def mutant(path: Path, anchor: str, repl: str, name: str):
    """Копия модуля с одной заменой; якорь не единственный - None (проверка падает, а не тест)."""
    src = path.read_text(encoding="utf-8")
    if src.count(anchor) != 1:
        return None
    d = case_dir(f"mut_{name}")
    p = d / f"{name}.py"
    p.write_text(src.replace(anchor, repl), encoding="utf-8")
    return load(p, name)


WORDS = [f"{a}{b}{c}" for a in "бвгдклмнпрст" for b in "аоуеи" for c in "клмнрст"]


def text_of(rng: np.random.Generator, n: int = 18) -> str:
    return " ".join(rng.choice(WORDS, size=n))


def synthetic_docs(seed: int = 1, per_band: dict | None = None, threshold: float = 0.3) -> pd.DataFrame:
    """Документы v5 со скорингом v1: в каждой полосе каждого слоя per_band[полоса] штук, тексты разные."""
    per_band = per_band or {"P3": 80, "P2": 26, "P1": 8, "P0": 8}
    mid = {"P3": 0.8, "P2": (threshold + 0.5) / 2, "P1": (0.05 + threshold) / 2, "P0": 0.01}
    rng = np.random.default_rng(seed)
    rows = []
    for layer in ("government", "blogger", "mass"):
        for band, k in per_band.items():
            for i in range(k):
                did = f"tgpost_@{layer[:3]}:{band}{i}" if layer != "mass" else f"tgcomment_@m:{band}{i}"
                rows.append({"doc_id": did, "actor_type": layer, "p_on_topic": np.float32(mid[band]),
                             "in_training": False, "text": text_of(rng), "language": "ru", "word_count": 18,
                             "source": "telegram_comment" if layer == "mass" else "telegram_post",
                             "date": "2026-03-14T20:30:00+00:00"})
    return pd.DataFrame(rows)


def make_export(items: list[dict], labels: dict, page_sha: str, package_sha: str, *, coder: str = "К2",
                tool_version: str, kind: str = "agreement", package_id: str, fmt_version: int = 2,
                t0: datetime | None = None) -> str:
    """Экспорт так, как его пишет страница (JSON.stringify ≡ компактный json без экранирования не-ASCII)."""
    t0 = t0 or datetime(2026, 10, 24, 10, 0, tzinfo=ASTANA)
    out = []
    for k, it in enumerate(items):
        lab = labels.get(it["id"])
        base = t0 + timedelta(minutes=k)
        iso = lambda s: (base + timedelta(seconds=s)).isoformat(timespec="seconds")  # noqa: E731
        if lab is None:
            out.append({"id": it["id"], "saved": False, "relevance": None, "sentiment": None, "notes": None,
                        "ts": {"shown": [], "relevance": [], "sentiment": [], "notes": [], "saved": []}})
            continue
        out.append({"id": it["id"], "saved": True, "relevance": lab[0], "sentiment": lab[1], "notes": "",
                    "ts": {"shown": [iso(0)], "relevance": [iso(5)], "sentiment": [iso(8)], "notes": [],
                           "saved": [iso(10)]}})
    payload = {"format": "sp-coder-labels", "format_version": fmt_version, "tool_version": tool_version,
               "package_kind": kind, "package_id": package_id, "package_sha256": package_sha,
               "page_sha256": page_sha, "coder": coder, "started_at": t0.isoformat(timespec="seconds"),
               "exported_at": (t0 + timedelta(hours=8)).isoformat(timespec="seconds"),
               "complete": all(x["saved"] for x in out), "user_agent": "test", "items": out}
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return '{"export_sha256":"' + hashlib.sha256(body.encode("utf-8")).hexdigest() + '","payload":' + body + "}\n"


def synthetic_key(n: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = pd.DataFrame({"item_id": [f"AG-{i:03d}" for i in range(1, n + 1)],
                        "doc_id": [f"tgpost_@a:{i}" if i % 2 else f"tgcomment_@a:{i}" for i in range(n)],
                        "order": range(n)})
    rows = pd.DataFrame({"doc_id": key["doc_id"], "text": [f"Цены <b> «тенге» {i}" for i in range(n)],
                         "date": "2026-03-14T20:30:00+00:00", "word_count": 4,
                         "source": ["telegram_post" if i % 2 else "telegram_comment" for i in range(n)]})
    return key, rows


def compute_case(ag, cimp, key, docs, report, d: Path, late_from: int, kw: dict):
    """Синтетика A15: запечатывание, файл и заморозка автора, страница, экспорт второго (позиции с late_from + 1
    сохранены после срока), импорт, compute. Возвращает отчёт и метки."""
    import build_wave2_sample as bws
    ag.seal_draw(key, report, d, nonce="ef" * 32)
    lab = ag.build_labelling(key, docs[["doc_id", "text", "date", "word_count", "source"]])
    rng = np.random.default_rng(15)
    rel = rng.choice(["economic", "off_topic"], size=len(key))
    sent = [0 if r == "off_topic" else int(rng.choice([1, 0, -1])) for r in rel]
    lab["label_relevance"], lab["label_sentiment"] = list(rel), sent
    lab["labeled_at"] = "2026-10-25T10:00:00"
    lab_dir = d / ag.LABELLING_DIRNAME
    lab_dir.mkdir()
    bws.write_parquet_checked(lab, lab_dir / ag.LABELLING_NAME, ag.LABELLING_SCHEMA)
    ev = lab_dir / (Path(ag.LABELLING_NAME).stem + ".events.jsonl")
    ev.write_text("".join(json.dumps({"t": DEADLINE_LITERAL.timestamp() - 3600, "item": i, "event": "save"}) + "\n"
                          for i in lab["doc_id"]), encoding="utf-8")
    ag.freeze_labels(lab_dir / ag.LABELLING_NAME, ev, lab_dir / ag.FROZEN_DIRNAME, d / ag.FROZEN_RECORD_NAME)
    items = ag.package_items(lab)
    page = ag.render_page(items)
    pdir = d / ag.SEALED_DIRNAME / ag.PACKAGE_DIRNAME
    pdir.mkdir(parents=True)
    (pdir / ag.PAGE_NAME).write_bytes(page.encode("utf-8"))
    emb, _ = cp.page_self_sha256(page)
    pk = cimp.load_agreement_package(pdir / ag.PAGE_NAME)
    flip = set(rng.choice(len(key), size=40, replace=False).tolist())
    coder = {}
    for k, it in enumerate(items):
        r, s = rel[k], sent[k]
        if k in flip:
            r = "off_topic" if r == "economic" else "economic"
            s = 0 if r == "off_topic" else 1
        coder[it["id"]] = (str(r), int(s))
    t0 = DEADLINE_LITERAL - timedelta(minutes=late_from, seconds=-30)
    ex = d / "export.json"
    ex.write_text(make_export(items, coder, emb, pk.sha256, t0=t0, **kw), encoding="utf-8")
    cimp.run_import_agreement(ex, pdir / ag.PAGE_NAME, d / ag.RETURNS_DIRNAME / ag.IMPORT_NAME, emb,
                              lambda: ag.frozen_ok(d))
    return ag.run_compute(d, d / "kappa.json", B=50), rel, sent, coder, items


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = out_dir or Path(tempfile.mkdtemp(prefix="test_agreement_v13_"))
    print(f"Каталог / Каталог: {OUT_DIR}")
    ag = load(MODULE, "agreement_v13_under_test")
    import coder2_import as cimp
    import training_labels as TL

    print("\n[A1] константы = литералам")
    check(ag.N_TOTAL == 300 and ag.allocation() == ALLOCATION_LITERAL and sum(ag.allocation().values()) == 300,
          "n = 300; 70/20/5/5 на каждый из трёх слоёв")
    check(ag.LAYERS == ("government", "blogger", "mass") and ag.MIN_PREFIX == 200, "слои; префикс ≥ 200")
    check(ag.DEADLINE == DEADLINE_LITERAL, f"срок: сохранение раньше {DEADLINE_LITERAL.isoformat()}")
    check(ag.CODEBOOK_COMMIT == "50e9b59", "кодбук v1.3 = 50e9b59")
    check((ag.DRAW_SEED, ag.ORDER_SEED, ag.BOOT_SEED, ag.BOOT_B) == (20261023, 20261024, 20261025, 2000),
          "seed жеребьёвки, порядка, бутстрэпа; B = 2000")
    check(sorted(ag.CALIBRATION.values()) == CALIB_CASES_LITERAL and len(ag.CALIBRATION) == 10,
          "калибровка: 10 документов, по одному на случай 1–10")
    check(set(ag.CALIB_STORY_STEMS) == set(ag.CALIBRATION), "у каждого документа калибровки — сюжетные основы")

    print("\n[A2] полосы p")
    t = 0.3
    p = np.array([0.0, 0.0499, 0.05, 0.2999, 0.3, 0.4999, 0.5, 1.0], dtype=np.float32)
    check(list(ag.bands(p, t)) == ["P0", "P0", "P1", "P1", "P2", "P2", "P3", "P3"], "границы [a, b) во float32")
    bad = []
    for thr in (0.05, 0.5, 0.01, 0.7):
        try:
            ag.bands(p, thr)
            bad.append(False)
        except ValueError:
            bad.append(True)
    try:
        ag.bands(np.array([np.nan], dtype=np.float32), t)
        bad.append(False)
    except ValueError:
        bad.append(True)
    check(all(bad), f"порог вне (0.05, 0.5) и NaN p — отказ ({bad})")

    print("\n[A3] рамка и исключения")
    docs = synthetic_docs(threshold=t)
    lab_id = docs.loc[docs["actor_type"] == "blogger", "doc_id"].iloc[0]
    trained = docs.loc[docs["actor_type"] == "mass", "doc_id"].iloc[1]
    docs.loc[docs["doc_id"] == trained, "in_training"] = True
    calib = docs.loc[docs["actor_type"] == "government", "doc_id"].iloc[2]
    near = docs.loc[docs["actor_type"] == "government", "doc_id"].iloc[3]
    docs.loc[docs["doc_id"] == near, "text"] = docs.loc[docs["doc_id"] == calib, "text"].iloc[0] + " ещё"
    near_lab = docs.loc[docs["actor_type"] == "mass", "doc_id"].iloc[4]
    docs.loc[docs["doc_id"] == near_lab, "text"] = docs.loc[docs["doc_id"] == lab_id, "text"].iloc[0] + "!"
    story = docs.loc[docs["actor_type"] == "blogger", "doc_id"].iloc[5]
    docs.loc[docs["doc_id"] == story, "text"] = "Шахмурат Муталип покупает Алтыналмас, сделка века"
    blank = docs.loc[docs["actor_type"] == "mass", "doc_id"].iloc[6]
    docs.loc[docs["doc_id"] == blank, "text"] = "   "
    stems = {calib: ((r"алтыналмас", r"муталип"),)}
    fr = ag.build_frame(docs, {lab_id}, {calib}, t, stems=stems)
    ids = set(fr.frame["doc_id"])
    expect_out = {lab_id, trained, calib, near, near_lab, story, blank}
    check(not (ids & expect_out), "исключены: размеченные, калибровка, почти-копии, сюжет, пустой текст")
    check(len(ids) == len(docs) - len(expect_out), f"остальные {len(docs) - len(expect_out)} — в рамке")
    c = fr.counts
    check((c["labelled"], c["calibration"], c["near_duplicates"], c["story_overlap"], c["no_text"]) == (2, 1, 2, 1, 1),
          f"счётчики исключений ({c})")
    check(set(fr.frame["stratum"]) <= set(ALLOCATION_LITERAL), "страты — слой|полоса")

    print("\n[A4] выборка")
    alloc = ag.allocation()
    units = ag.draw_units(fr.frame, alloc, seed=7)
    real = units["stratum"].value_counts().to_dict()
    check(real == alloc, "n_h по стратам = размещению")
    Nh = fr.frame["stratum"].value_counts()
    check(bool(np.allclose(units["pi"], units["stratum"].map(lambda h: alloc[h] / Nh[h])))
          and bool(np.allclose(units["weight"], 1 / units["pi"])), "π = n_h/N_h, вес = 1/π")
    again = ag.draw_units(fr.frame, alloc, seed=7)
    other = ag.draw_units(fr.frame, alloc, seed=8)
    check(set(again["doc_id"]) == set(units["doc_id"]) and set(other["doc_id"]) != set(units["doc_id"]),
          "тот же seed — та же выборка, другой — другая")
    try:
        ag.draw_units(fr.frame, {**alloc, "government|P3": 10_000}, seed=7)
        check(False, "N_h < n_h — отказ")
    except ValueError:
        check(True, "N_h < n_h — отказ")
    key = ag.assign_order(units, seed=9)
    check(sorted(key["order"]) == list(range(300)) and list(key["item_id"]) == [f"AG-{i:03d}" for i in range(1, 301)]
          and key["order"].is_monotonic_increasing, "порядок — перестановка; id AG-001… по порядку")
    checks = ag.verify_draw(key, fr.frame, alloc, fr.excluded)
    check(all(x["ok"] for x in checks), f"проверки выборки пройдены ({[x['check'] for x in checks if not x['ok']]})")
    spoiled = key.copy()
    spoiled.loc[0, "doc_id"] = calib
    check(not all(x["ok"] for x in ag.verify_draw(spoiled, fr.frame, alloc, fr.excluded)),
          "документ калибровки в выборке — проверки не проходят")

    print("\n[A5] запечатывание")
    d5 = case_dir("a5")
    report = {"counts": c, "run_identity": {"git_commit": "abc"}}
    prereg = ag.seal_draw(key, report, d5, nonce="ab" * 32)
    sealed = json.loads((d5 / ag.SEALED_DIRNAME / ag.COMMIT_SEALED_NAME).read_text(encoding="utf-8"))
    lines = [f"{a}\t{b}" for a, b in zip(key["item_id"], key["doc_id"])]
    recomputed = hashlib.sha256(("ab" * 32 + "\n" + "\n".join(lines)).encode("utf-8")).hexdigest()
    check(prereg["sample"]["commitment_sha256"] == recomputed == sealed["sha256"], "хеш с солью = пересчитанному вручную")
    public_ids = (d5 / ag.IDS_NAME).read_text(encoding="utf-8").split()
    check(public_ids == sorted(key["doc_id"]), "список doc_id для git = отсортированным id выборки")
    check(prereg["sample"]["doc_ids_sha256"] == hashlib.sha256((d5 / ag.IDS_NAME).read_bytes()).hexdigest(),
          "SHA-256 списка — в pre-registration")
    check(ag.public_leaks(d5) == [], "в файлах для git нет страт, полос, p, π, порядка")
    leak = d5 / "leak"
    shutil.copytree(d5, leak, ignore=shutil.ignore_patterns(ag.SEALED_DIRNAME))
    pr = json.loads((leak / ag.PREREG_NAME).read_text(encoding="utf-8"))
    pr["sample"]["by_document"] = [{"doc_id": key["doc_id"][0], "band": "P3"}]
    (leak / ag.PREREG_NAME).write_text(json.dumps(pr), encoding="utf-8")
    check(bool(ag.public_leaks(leak)), "отрицательный контроль: полоса документа в записи — утечка найдена")
    rules = prereg["rules"]
    check(rules["n"] == 300 and rules["min_prefix"] == 200 and rules["deadline"] == DEADLINE_LITERAL.isoformat()
          and "never" in rules["use"] and rules["codebook_commit"] == "50e9b59",
          "правила в записи: n, префикс, срок, ограничение использования, кодбук")
    try:
        ag.seal_draw(key, report, d5, nonce="cd" * 32)
        check(False, "повторное запечатывание — отказ")
    except SystemExit:
        check(True, "повторное запечатывание — отказ")

    print("\n[A6] популяция каппы: срок и префикс")
    order = [f"AG-{i:03d}" for i in range(1, 301)]
    before = (DEADLINE_LITERAL - timedelta(minutes=1)).timestamp()
    after = DEADLINE_LITERAL.timestamp()
    full = {i: before for i in order}
    pop = ag.prefix_population(order, ag.done_by_deadline(full), ag.done_by_deadline(full))
    check(pop["n"] == 300 and pop["complete"] and pop["defined"], "всё до срока — 300")
    coder = {i: before for i in order[:250]} | {i: after for i in order[250:]}
    pop = ag.prefix_population(order, ag.done_by_deadline(full), ag.done_by_deadline(coder))
    check(pop["n"] == 250 and not pop["complete"] and pop["defined"], "второй после срока с 251-го — префикс 250")
    gap = dict(full)
    gap.pop(order[120])
    pop = ag.prefix_population(order, ag.done_by_deadline(gap), ag.done_by_deadline(full))
    check(pop["n"] == 120 and not pop["defined"], "пропуск на 121-м — префикс 120 < 200, не определена")
    late = dict(full)
    late[order[10]] = after
    pop = ag.prefix_population(order, ag.done_by_deadline(late), ag.done_by_deadline(full))
    check(pop["n"] == 10 and not pop["defined"], "последнее сохранение после срока (11-й) — документ не считается")
    edge = {i: DEADLINE_LITERAL.timestamp() - 0.001 for i in order}
    check(ag.prefix_population(order, ag.done_by_deadline(edge), ag.done_by_deadline(edge))["n"] == 300,
          "23:59:59.999 по Астане — ещё до срока")

    print("\n[A7] файл разметки владельца и документы пакета")
    k7, rows7 = synthetic_key(6)
    lab = ag.build_labelling(k7, rows7)
    p7 = case_dir("a7") / "lab.parquet"
    ag.write_labelling(lab, p7)
    s7 = pio.read_schema(p7)
    check(s7.remove_metadata().equals(ag.LABELLING_SCHEMA) and "label_relevance" in s7.names
          and "channel_or_portal" not in s7.names, "схема: слепой файл + label_relevance, канала нет")
    check(list(lab["doc_id"]) == list(k7["item_id"]) and lab[["label_relevance", "label_sentiment"]].isna().all().all(),
          "строки в порядке пакета, метки пусты")
    items = ag.package_items(lab)
    check([set(x) for x in items] == [set(cp.ITEM_KEYS)] * 6 and [x["text"] for x in items] == list(lab["text"])
          and [x["date"] for x in items] == list(lab["date"]), "документы пакета: те же тексты и даты, только ITEM_KEYS")
    check(lab["date"].iloc[0] == "2026-03-15", "дата — календарный день Астаны")

    print("\n[A8] страница второго разметчика")
    page = ag.render_page(items)
    emb, comp = cp.page_self_sha256(page)
    check(emb == comp and len(emb) == 64, "самохеш страницы сходится")
    check(ag.render_page(items) == page, "одна сборка — одни байты")
    tampered = page.replace("Цены", "Цена", 1)
    e2, c2 = cp.page_self_sha256(tampered)
    check(e2 != c2, "изменённый байт страницы ловится")
    cfg = json.loads(cp.extract_block(page, "config"))
    check(not ({"topics", "confidence_order", "cs_labels", "presets"} & set(cfg)) and cfg["kind"] == "agreement"
          and cfg["relevance_order"] == ["economic", "off_topic"], "конфигурация: только релевантность и тональность")
    check(cfg["hotkeys"]["0"] == ["relevance", "off_topic"] and cfg["hotkeys"]["enter"] == ["save", None]
          and cfg["hotkeys"]["1"] == ["sentiment", 1], "клавиши страницы — из REDUCED_HOTKEYS")
    check("в PDF «Разметка — коротко» рядом с этим файлом" in page and "четыре" not in page
          and "лист уточнений и калибровка" not in page, "справка страницы: правила — один PDF «Разметка — коротко»")

    print("\n[A9] импорт экспорта (coder2_import, agreement)")
    d9 = case_dir("a9")
    pkg = d9 / "AG_labelling_tool.html"
    pkg.write_text(page, encoding="utf-8", newline="")
    pk = cimp.load_agreement_package(pkg)
    labels = {it["id"]: (("off_topic", 0) if i % 3 == 0 else ("economic", [1, 0, -1][i % 3])) for i, it in enumerate(items)}
    kw = dict(tool_version=cfg["tool_version"], package_id=cfg["package_id"])

    def attempt(text: str, recorded: str = emb, frozen: bool = True, name: str = "x") -> str:
        ex = d9 / f"{name}.json"
        ex.write_text(text, encoding="utf-8")
        out = d9 / f"{name}.parquet"
        try:
            cimp.run_import_agreement(ex, pkg, out, recorded, lambda: frozen)
            return "ok"
        except SystemExit as exc:
            return str(exc)
    check(attempt(make_export(items, labels, emb, pk.sha256, **kw), name="good") == "ok", "верный экспорт принят")
    got = pio.read_parquet(d9 / "good.parquet")
    check(list(got["doc_id"]) == [x["id"] for x in items] and list(got["label_relevance"]) == [labels[x["id"]][0] for x in items],
          "в выходе — id AG и метки в порядке пакета")
    part = {k: v for k, v in labels.items() if k in ("AG-001", "AG-002")}
    check(attempt(make_export(items, part, emb, pk.sha256, **kw), name="partial") == "ok", "неполный экспорт принят")
    check("самохеш" in attempt(make_export(items, labels, "1" * 64, pk.sha256, **kw), name="bad_page"),
          "чужой самохеш страницы — отказ")
    check("записан" in attempt(make_export(items, labels, emb, pk.sha256, **kw), recorded="2" * 64, name="bad_rec"),
          "хеш страницы ≠ записанному — отказ")
    check("пакет" in attempt(make_export(items, labels, emb, "3" * 64, **kw), name="bad_pkg"), "другой пакет — отказ")
    bad_lab = dict(labels, **{"AG-001": ("off_topic", 1)})
    check("off_topic" in attempt(make_export(items, bad_lab, emb, pk.sha256, **kw), name="bad_off"), "off_topic с +1 — отказ")
    bad_rel = dict(labels, **{"AG-002": ("maybe", 0)})
    check("релевантност" in attempt(make_export(items, bad_rel, emb, pk.sha256, **kw), name="bad_rel"),
          "неизвестная релевантность — отказ")
    check("замороз" in attempt(make_export(items, labels, emb, pk.sha256, **kw), frozen=False, name="nofreeze"),
          "без заморозки меток владельца — отказ")
    pk_t = d9 / "tampered.html"
    pk_t.write_text(tampered, encoding="utf-8", newline="")
    check(not cimp.load_agreement_package(pk_t).page_ok, "изменённая страница: самохеш не сходится")

    print("\n[A10] заморозка меток владельца")
    d10 = case_dir("a10")
    lp, ep = d10 / "lab.parquet", d10 / "lab.events.jsonl"
    ag.write_labelling(lab, lp)
    ep.write_text('{"t": 1.0, "item": "AG-001", "event": "save"}\n', encoding="utf-8")
    rec = ag.freeze_labels(lp, ep, d10 / "frozen", d10 / "record.json")
    check(ag.verify_frozen(d10 / "frozen", d10 / "record.json") and rec["n_labelled"] == 0 and rec["n_items"] == 6,
          "снимок записан и проверяется (неполная разметка допускается)")
    (d10 / "frozen" / rec["labels_file"]).write_bytes(b"x")
    check(not ag.verify_frozen(d10 / "frozen", d10 / "record.json"), "изменённая копия — не проходит")
    try:
        ag.freeze_labels(lp, ep, d10 / "frozen", d10 / "record.json")
        check(False, "повторная заморозка — отказ")
    except SystemExit:
        check(True, "повторная заморозка — отказ")

    print("\n[A11] training_labels")
    d11 = case_dir("a11")
    agr = d11 / TL.AGREEMENT_DIR_REL
    agr.mkdir(parents=True)
    check(TL.agreement_doc_ids(d11) == set(), "до жеребьёвки записи нет — исключать нечего")
    ids_text = "\n".join(sorted(["tgpost_@a:1", "tgpost_@a:2"])) + "\n"
    (agr / TL.AGREEMENT_IDS_NAME).write_text(ids_text, encoding="utf-8", newline="")
    (agr / TL.AGREEMENT_PREREG_NAME).write_text(json.dumps({"sample": {
        "n": 2, "doc_ids_sha256": hashlib.sha256(ids_text.encode("utf-8")).hexdigest()}}), encoding="utf-8")
    check(TL.agreement_doc_ids(d11) == {"tgpost_@a:1", "tgpost_@a:2"}, "список проверки согласия читается по записи")
    labels_df = pd.DataFrame({"doc_id_v3": ["tgpost_@x:9", "tgpost_@a:2"], "label_source": ["gold", "wave2"]})
    try:
        TL.refuse_agreement_labels(labels_df, d11)
        check(False, "документ проверки согласия в метках для обучения — отказ")
    except TL.LabelVersionError:
        check(True, "документ проверки согласия в метках для обучения — отказ")
    TL.refuse_agreement_labels(labels_df.iloc[:1], d11)
    check(True, "без документов проверки согласия — проходит")
    (agr / TL.AGREEMENT_IDS_NAME).write_text(ids_text + "tgpost_@a:3\n", encoding="utf-8")
    try:
        TL.agreement_doc_ids(d11)
        check(False, "список изменён после записи — отказ")
    except TL.LabelVersionError:
        check(True, "список изменён после записи — отказ")
    (agr / TL.AGREEMENT_IDS_NAME).unlink()
    try:
        TL.agreement_doc_ids(d11)
        check(False, "запись есть, списка нет — отказ")
    except TL.LabelVersionError:
        check(True, "запись есть, списка нет — отказ")
    man = json.loads(TL.MANIFEST_PATH.read_text(encoding="utf-8"))
    man["files"]["agreement"] = {**man["files"]["gold"], "path": f"{TL.AGREEMENT_DIR_REL}/labelling/x.parquet"}
    mp = d11 / "manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    try:
        TL.load_manifest(mp)
        check(False, "файл меток проверки согласия в манифесте — отказ")
    except TL.LabelVersionError as exc:
        check("согласия" in str(exc), "файл меток проверки согласия в манифесте — отказ")

    print("\n[A12] статистика")
    f = pd.DataFrame({"o_rel": ["economic", "economic", "off_topic", "economic", "off_topic", "economic"],
                      "c_rel": ["economic", "off_topic", "off_topic", "economic", "off_topic", "economic"],
                      "o_sent": [1, 0, 0, -1, 0, 0], "c_sent": [1, 0, 0, 0, 0, 0],
                      "layer": ["mass"] * 6})
    tab = ag.kappa_table(f)
    # Вручную: релевантность po = 5/6; author econ 4/6, coder econ 3/6 -> pe = 4/6*3/6 + 2/6*3/6 = 1/2 -> κ = 2/3.
    check(abs(tab["relevance"]["estimate"] - 2 / 3) < 1e-12 and tab["relevance"]["n"] == 6, "κ релевантности = 2/3")
    # Тональность на обоих-экономика (строки 0, 3, 5): o = 1, -1, 0; c = 1, 0, 0 -> po = 2/3,
    # pe = (1/3*1/3 + 1/3*2/3 + 1/3*0) = 1/3 -> κ = 1/2.
    check(abs(tab["sentiment"]["estimate"] - 0.5) < 1e-12 and tab["sentiment"]["n"] == 3, "κ тональности = 1/2")
    # Четыре класса: o = 1, 0, off, -1, off, 0; c = 1, off, off, 0, off, 0 -> po = 4/6; pe = Σ: '1' 1/6*1/6,
    # '0' 2/6*2/6, '-1' 1/6*0, off 2/6*3/6 -> (1 + 4 + 0 + 6)/36 = 11/36 -> κ = (24/36 - 11/36)/(25/36) = 13/25.
    check(abs(tab["four_class"]["estimate"] - 13 / 25) < 1e-12, "4-классовая κ = 13/25")
    boot = ag.bootstrap(f.iloc[:2], B=50, seed=1)
    check(boot["sentiment"]["undefined"] + boot["sentiment"]["defined"] == 50 and boot["sentiment"]["undefined"] > 0,
          "бутстрэп считает неопределённые повторы")

    print("\n[A13] калибровка на настоящих данных")
    if (ud.requires("v5", "test_agreement_v13", "A13", check)
            and ud.requires("wave2:training_labels", "test_agreement_v13", "A13", check)):
        rep = ag.calibration_check()
        check(rep["in_v5"] == 10, "все 10 документов калибровки есть в v5")
        check(rep["labelled"] == 0 and rep["near_duplicates_of_labelled"] == 0, "вне размеченных наборов и их почти-копий")
        check(rep["kz"] >= 4, f"казахских не меньше 4 ({rep['kz']})")

    print("\n[A14] лист уточнений и кодбук для PDF")
    sheet = ag.SHEET_PATH.read_text(encoding="utf-8")
    commits = ("095f00b", "344baa7", "d15f146", "fcb0af2")
    check(all(sheet.count(f"`{c}`") == 1 for c in commits) and "`50e9b59`" in sheet
          and sheet.count("\n## ") == 5, "лист: основа 50e9b59, четыре уточнения — каждое со своим коммитом")
    page_sheet = ag.doc_html(sheet, "Лист уточнений к кодбуку v1.3")
    check(page_sheet.count("<h2>") == 5 and "<title>Лист уточнений" in page_sheet, "лист рендерится в HTML для PDF")
    try:
        ag.doc_html("текст <b>жирный</b>", "x")
        check(False, "сырой HTML в markdown — отказ")
    except SystemExit:
        check(True, "сырой HTML в markdown — отказ")
    check(cp.codebook_version(ag.codebook_at_commit()) == "1.3", "кодбук из git на 50e9b59 — версия 1.3")

    print("\n[A15] сквозной расчёт: запечатывание → владелец → экспорт → импорт → compute")
    res, rel15, sent15, coder15, items15 = compute_case(ag, cimp, key, docs, report, case_dir("a15"), 260, kw)
    check(res["population"] == {"n": 260, "complete": False, "defined": True} and res["status"] == "computed",
          f"популяция: префикс 260 — второй разметчик сохранил остальные после срока ({res['population']})")
    c_rel15 = [coder15[x["id"]][0] for x in items15[:260]]
    c_sent15 = [coder15[x["id"]][1] for x in items15[:260]]
    direct = ag.kappa_table(pd.DataFrame({"o_rel": rel15[:260], "c_rel": c_rel15, "o_sent": sent15[:260],
                                          "c_sent": c_sent15, "layer": key["actor_type"].iloc[:260].to_numpy()}))
    got = res["primary"]["statistics"]
    check(all(abs(got[s]["estimate"] - direct[s]["estimate"]) < 1e-12 for s in direct),
          "первичные оценки compute (без весов) = прямому расчёту на тех же 260 позициях")
    check(sum(res["primary"]["layers"].values()) == 260 and res["primary"]["bootstrap"]["B"] == 50,
          "состав слоёв и параметры бутстрэпа — в отчёте")
    wdirect = ag.weighted_table(pd.DataFrame({
        "o_rel": rel15[:260], "c_rel": c_rel15, "o_sent": sent15[:260], "c_sent": c_sent15,
        "weight": key["weight"].iloc[:260].to_numpy(), "stratum": key["stratum"].iloc[:260].to_numpy()}))
    wgot = res["secondary_weighted"]["statistics"]
    check(set(wgot) == {"relevance", "sentiment", "four_class"}
          and all(abs(wgot[s]["estimate"] - wdirect[s]["estimate"]) < 1e-12 for s in wgot),
          "вторичная взвешенная (1/π) каппа = прямому расчёту с весами ключа")
    desc = res["description"]
    check(desc["wave2"]["relevance"] == 0.551 and desc["wave2"]["relevance_ac1"] == 0.73
          and desc["wave2"]["on_topic_share"] == {"owner": 0.18, "coder2": 0.31}
          and set(desc["this_sample"]["on_topic_share"]) == {"owner", "coder2"} and "descriptive" in desc["note"],
          "описание: доли on-topic и AC1 обеих выборок рядом с каппой (волна 2 — из kappa_drift_totals.json)")
    res_b = compute_case(ag, cimp, key, docs, report, case_dir("a15b"), 150, kw)[0]
    check(res_b["status"] == "failed_check" and not res_b["population"]["defined"] and "primary" not in res_b,
          "общий префикс 150 < 200 — проверка не состоялась, каппа не считается")

    print("\n[A16] взвешенная каппа")
    fw = pd.DataFrame({"o_rel": ["economic", "economic", "off_topic", "off_topic"],
                       "c_rel": ["economic", "off_topic", "off_topic", "off_topic"],
                       "o_sent": [1, 0, 0, 0], "c_sent": [1, 0, 0, 0], "weight": [1.0, 1.0, 2.0, 4.0],
                       "stratum": ["a", "a", "b", "b"]})
    # Вручную: po = 7/8; author econ 2/8, coder econ 1/8 -> pe = 2/64 + 42/64 = 11/16 -> κ = (14/16 - 11/16)/(5/16) = 3/5.
    check(abs(ag.weighted_table(fw)["relevance"]["estimate"] - 0.6) < 1e-12, "взвешенная κ релевантности = 3/5")
    fe = f.assign(weight=1.0, stratum="s")
    ue, we = ag.kappa_table(f), ag.weighted_table(fe)
    check(all(abs(ue[s]["estimate"] - we[s]["estimate"]) < 1e-12 for s in we), "равные веса — как без весов")
    sb = ag.stratified_bootstrap(fw, B=40, seed=3)
    check(all(v["undefined"] + v["defined"] == 40 for v in sb.values()), "стратифицированный бутстрэп считает все повторы")

    print("\n[A17] запись полос до жеребьёвки")
    meta = {"threshold_p_on_topic": 0.2875, "commit": "abc", "model_sha256": "m" * 64, "stage": "final"}
    rec = ag.bands_record(meta, "s" * 64)
    check(rec["edges"] == [float(np.float32(0.05)), float(np.float32(0.2875)), float(np.float32(0.5))]
          and rec["allocation"] == ALLOCATION_LITERAL and rec["scored_file_sha256"] == "s" * 64,
          "границы полос (float32), размещение по полосам, SHA-256 файла скоринга")
    check(ag.check_bands(rec, meta, "s" * 64) == [] and bool(ag.check_bands(rec, {**meta, "threshold_p_on_topic": 0.3}, "s" * 64))
          and bool(ag.check_bands(rec, meta, "t" * 64)), "draw сверяет запись: другой порог или другой файл — отказ")
    stops = []
    for thr in (0.05, 0.5, 0.6, 0.01):
        try:
            ag.bands_record({**meta, "threshold_p_on_topic": thr}, "s" * 64)
            stops.append(False)
        except SystemExit:
            stops.append(True)
    check(all(stops), "порог не строго между 0.05 и 0.5 — остановка до жеребьёвки, границы не придумываются")

    print("\n[A18] PDF правил: пакет — те же файлы, что отправлены")
    d18 = case_dir("a18")
    (d18 / "a.pdf").write_bytes(b"%PDF-1.4 a")
    (d18 / "b.pdf").write_bytes(b"%PDF-1.4 b")
    rec18 = ag.rules_pdfs_record({"codebook": d18 / "a.pdf", "sheet": d18 / "b.pdf"})
    check(ag.check_rules_pdfs(rec18, {"codebook": d18 / "a.pdf", "sheet": d18 / "b.pdf"}) == [],
          "те же байты — проходит")
    (d18 / "b2.pdf").write_bytes(b"%PDF-1.4 b changed")
    check(bool(ag.check_rules_pdfs(rec18, {"codebook": d18 / "a.pdf", "sheet": d18 / "b2.pdf"})),
          "другой PDF листа — отказ")
    check(bool(ag.check_rules_pdfs(rec18, {"codebook": d18 / "a.pdf"})), "PDF листа не передан — отказ")
    check(ag.PACKAGE_PDFS == ("brief",) and ag.PDF_NAMES["brief"] == "labelling_brief_v1.3.pdf",
          "в пакете — один PDF, labelling_brief_v1.3.pdf")
    (d18 / "brief.pdf").write_bytes(b"%PDF-1.4 brief")
    rec18b = {**rec18, **ag.rules_pdfs_record({"brief": d18 / "brief.pdf"})}
    check(ag.package_pdf_problems(rec18b, {"brief": d18 / "brief.pdf"}) == [],
          "записанный PDF «Разметка — коротко» — проходит; старые записи пакету не нужны")
    check(bool(ag.package_pdf_problems(rec18, {"brief": d18 / "brief.pdf"})), "PDF не записан — отказ")
    (d18 / "brief2.pdf").write_bytes(b"%PDF-1.4 brief changed")
    check(bool(ag.package_pdf_problems(rec18b, {"brief": d18 / "brief2.pdf"})), "другие байты — отказ")
    check(bool(ag.package_pdf_problems(rec18b, {"brief": d18 / "brief.pdf", "codebook": d18 / "a.pdf"})),
          "лишний PDF в пакете — отказ")
    check(bool(ag.package_pdf_problems(rec18b, {})), "PDF не передан — отказ")
    d18c = case_dir("a18c")
    ag.main(["record-pdfs", "--codebook-pdf", str(d18 / "a.pdf"), "--sheet-pdf", str(d18 / "b.pdf"), "--out-dir", str(d18c)])
    ag.main(["record-pdfs", "--brief-pdf", str(d18 / "brief.pdf"), "--out-dir", str(d18c)])
    r18 = json.loads((d18c / ag.RULES_PDFS_NAME).read_text(encoding="utf-8"))
    check(set(r18) == {"codebook", "sheet", "brief"} and r18["codebook"]["sha256"] == rec18["codebook"]["sha256"]
          and r18["brief"]["sha256"] == hashlib.sha256(b"%PDF-1.4 brief").hexdigest()
          and (d18c / "pdf" / "labelling_brief_v1.3.pdf").read_bytes() == b"%PDF-1.4 brief",
          "record-pdfs --brief-pdf: новая запись и копия в pdf/, старые записи остаются")
    try:
        ag.main(["record-pdfs", "--brief-pdf", str(d18 / "brief2.pdf"), "--out-dir", str(d18c)])
        check(False, "записанный PDF с другими байтами — отказ")
    except SystemExit:
        check(True, "записанный PDF с другими байтами — отказ")
    args = ag.parse_args(["package", "--brief-pdf", "x.pdf"])
    check(args.brief_pdf == Path("x.pdf") and not args.supersede and not hasattr(args, "codebook_pdf"),
          "package: только --brief-pdf (и --supersede)")

    print("\n[A19] калибровочный PDF: ответ владельца и причина")
    check(ag.CALIB_EXPECTED == {1: ("economic", 0), 2: ("economic", 1), 3: ("economic", 0), 4: ("economic", 1),
                                5: ("economic", -1), 6: ("off_topic", 0), 7: ("off_topic", 0), 8: ("off_topic", 0),
                                9: ("economic", 0), 10: ("economic", -1)}, "ответы случаев = списку владельца")
    reasons = {c: f"причина {c}" for c in range(1, 11)}
    owner = {c: ag.CALIB_EXPECTED[c] for c in range(1, 11)}
    docs19 = [{"case": c, "text": "Текст <script>x</script> «цены»", "date": "2026-03-15", "word_count": 4,
               "is_comment": c == 5, "relevance": owner[c][0], "sentiment": owner[c][1], "reason": reasons[c]}
              for c in range(1, 11)]
    page19 = ag.calibration_html(docs19)
    check("<script>x" not in page19 and "&lt;script&gt;" in page19 and all(f"<b>Причина:</b> причина {c}<" in page19 for c in range(1, 11)),
          "текст экранирован, у каждого случая — причина")
    check(ag.calibration_mismatches(owner) == [], "метки владельца = ответам случаев — расхождений нет")
    off = {**owner, 3: ("economic", 1)}
    check(ag.calibration_mismatches(off) == [3], "другая метка владельца — случай назван (PDF не собирается)")
    check(ag.calibration_mismatches({c: v for c, v in owner.items() if c != 7}) == [7], "неразмеченный случай назван")

    print("\n[A20] PDF «Разметка — коротко»: лист, приложения A, B, C")
    brief = ag.BRIEF_PATH.read_text(encoding="utf-8")
    check(ag.brief_example_answers(brief) == BRIEF_ANSWERS_LITERAL, "ответы 10 примеров листа = тексту владельца")
    check(tuple(ag.BRIEF_EXAMPLE_CASES) == BRIEF_CASES_LITERAL
          and [ag.CALIB_EXPECTED[c] for c in BRIEF_CASES_LITERAL] == BRIEF_ANSWERS_LITERAL,
          "пример листа → случай калибровки; ответ примера = ответу случая")
    check(ag.brief_mismatches(brief, owner) == [], "метки владельца = ответам примеров листа")
    flipped = brief.replace("→ экономика, +1 (польза для детей)", "→ экономика, 0 (польза для детей)")
    check(flipped != brief and ag.brief_mismatches(flipped, owner) == [4], "другой ответ примера 4 — назван (PDF не собирается)")
    check(ag.brief_mismatches(brief, {**owner, 6: ("economic", 0)}) == [5], "другая метка владельца (случай 6) — назван пример 5")
    check(ag.brief_mismatches("", owner) == list(range(1, 11)), "нет раздела примеров — названы все 10")
    codebook20 = ag.codebook_at_commit()
    sheet20 = ag.SHEET_PATH.read_text(encoding="utf-8")
    check(brief.count(FRAUD_LINE_LITERAL) == 1 and FRAUD_LINE_LITERAL in codebook20,
          "строка исключения в листе — дословно из §3.10 кодбука v1.3")
    docs20 = [{**d, "text": f"текст случая {d['case']} <i>x</i>"} for d in docs19]
    page20 = ag.brief_html(brief, docs20, codebook20, sheet20)
    at = [page20.find(f"Приложение {x}</p>") for x in "ABC"]
    check(all(page20.count(f"Приложение {x}</p>") == 1 for x in "ABC") and 0 < at[0] < at[1] < at[2]
          and 0 <= page20.find("<h1>Разметка — коротко</h1>") < at[0] and "<title>Разметка — коротко</title>" in page20,
          "лист, затем приложения A, B, C — по одному разу")
    pos = [page20.find(f"<h2>Пример {n}</h2>") for n in range(1, 11)]
    seg = [page20[a:b] for a, b in zip(pos, pos[1:] + [at[1]])]
    check(at[0] < pos[0] and all(f"текст случая {c} " in s and f"<b>Причина:</b> причина {c}<" in s
                                 for c, s in zip(BRIEF_CASES_LITERAL, seg)),
          "приложение A: примеры в порядке листа, у каждого — свой текст и причина")
    check("<i>x</i>" not in page20 and "&lt;i&gt;x&lt;/i&gt;" in page20, "тексты примеров экранированы")
    part_b, part_c = page20[at[1]:at[2]], page20[at[2]:]
    check("Журнал изменений" in part_b and "Типичные неоднозначные случаи" in part_b and part_b.count("<h2>") == codebook20.count("\n## ")
          and "<h1>Лист уточнений к кодбуку v1.3</h1>" in part_c and part_c.count("<h2>") == sheet20.count("\n## "),
          "приложение B — кодбук целиком, приложение C — лист уточнений целиком")
    for bad, name in ((("текст <b>x</b>", docs20), "сырой HTML в листе"), ((brief, docs20[:-1]), "не 10 случаев")):
        try:
            ag.brief_html(bad[0], bad[1], codebook20, sheet20)
            check(False, f"{name} — отказ")
        except SystemExit:
            check(True, f"{name} — отказ")

    print("\n[A21] замена пакета до разметки")
    def prereg_with_package(d: Path) -> None:
        (d / ag.PREREG_NAME).write_text(json.dumps({"rules": {"n": 300}, "package": {"page": "p", "pdfs": {"x.pdf": "1"}}}),
                                        encoding="utf-8")
        old = d / ag.SEALED_DIRNAME / ag.PACKAGE_DIRNAME
        old.mkdir(parents=True)
        (old / "x.pdf").write_bytes(b"old")
    d21 = case_dir("a21")
    prereg_with_package(d21)
    ag.supersede_package(d21)
    pr21 = json.loads((d21 / ag.PREREG_NAME).read_text(encoding="utf-8"))
    moved = d21 / ag.SEALED_DIRNAME / "package_superseded_1"
    check("package" not in pr21 and pr21["rules"] == {"n": 300}
          and pr21["superseded_packages"] == [{"page": "p", "pdfs": {"x.pdf": "1"}, "folder": "sealed/package_superseded_1"}]
          and (moved / "x.pdf").read_bytes() == b"old" and not (d21 / ag.SEALED_DIRNAME / ag.PACKAGE_DIRNAME).exists(),
          "старая папка и старая запись сохранены отдельно, остальная запись не тронута")
    started = {}
    for name in ("owner_label", "frozen", "returns"):
        d = case_dir(f"a21_{name}")
        prereg_with_package(d)
        if name == "owner_label":
            (d / ag.LABELLING_DIRNAME).mkdir()
            pio.to_parquet(pd.DataFrame({"doc_id": ["AG-001", "AG-002"], "label_relevance": [None, "economic"]}), 
                d / ag.LABELLING_DIRNAME / ag.LABELLING_NAME)
        elif name == "frozen":
            (d / ag.FROZEN_RECORD_NAME).write_text("{}", encoding="utf-8")
        else:
            (d / ag.RETURNS_DIRNAME).mkdir()
        try:
            ag.supersede_package(d)
            started[name] = False
        except SystemExit:
            started[name] = "package" in json.loads((d / ag.PREREG_NAME).read_text(encoding="utf-8"))
    check(all(started.values()), f"метка владельца, снимок или импорт уже есть — отказ, запись не тронута ({started})")
    d21e = case_dir("a21_empty")
    prereg_with_package(d21e)
    (d21e / ag.LABELLING_DIRNAME).mkdir()
    pio.to_parquet(pd.DataFrame({"doc_id": ["AG-001"], "label_relevance": [None]}), d21e / ag.LABELLING_DIRNAME / ag.LABELLING_NAME)
    ag.supersede_package(d21e)
    check("package" not in json.loads((d21e / ag.PREREG_NAME).read_text(encoding="utf-8")),
          "файл владельца без меток — замена разрешена")
    pkg21 = case_dir("a21_folder")
    for name in (ag.PAGE_NAME, "labelling_brief_v1.3.pdf", "annotation_guidelines_v1.3.pdf"):
        (pkg21 / name).write_bytes(b"x")
    check(ag.stale_package_files(pkg21, {"brief": Path("b.pdf")}) == ["annotation_guidelines_v1.3.pdf"]
          and ag.stale_package_files(pkg21 / "none", {"brief": Path("b.pdf")}) == [],
          "старый PDF в папке пакета найден; папки нет — чужих файлов нет")

    print("\n[N1] мутанты модуля")
    m = mutant(MODULE, "    excluded_calib = calib_ids & set(base[\"doc_id\"])\n",
               "    excluded_calib = set()\n", "ag_no_calib")
    # Документ калибровки тогда уходит как почти-копия самого себя (страховка), но счётчик A3 это видит.
    caught = m is not None and m.build_frame(docs, {lab_id}, {calib}, t, stems=stems).counts["calibration"] != 1
    check(caught, "исключение калибровки снято — счётчик A3 ловит")
    m = mutant(MODULE, "    story = story_mask(base[\"text\"].tolist(), stems)\n",
               "    story = np.zeros(len(base), dtype=bool)\n", "ag_no_story")
    caught = m is not None and story in set(m.build_frame(docs, {lab_id}, {calib}, t, stems=stems).frame["doc_id"])
    check(caught, "исключение сюжетов снято — A3 ловит")
    m = mutant(MODULE, "    return {i for i, ts in last_save.items() if ts is not None and ts < deadline.timestamp()}\n",
               "    return {i for i, ts in last_save.items() if ts is not None}\n", "ag_no_deadline")
    caught = m is not None and m.prefix_population(order, m.done_by_deadline(full), m.done_by_deadline(coder))["n"] == 300
    check(caught, "срок не проверяется — A6 ловит")
    m = mutant(MODULE, "    defined = complete or n >= min_n\n", "    defined = True\n", "ag_no_min")
    caught = m is not None and m.prefix_population(order, m.done_by_deadline(gap), m.done_by_deadline(full))["defined"]
    check(caught, "порог префикса снят — A6 ловит")
    m = mutant(MODULE, "    problems += [f\"PDF «{n}» не входит в пакет\" for n in pdfs if n not in PACKAGE_PDFS]\n",
               "", "ag_extra_pdf")
    caught = m is not None and m.package_pdf_problems(rec18b, {"brief": d18 / "brief.pdf", "codebook": d18 / "a.pdf"}) == []
    check(caught, "лишний PDF в пакете не проверяется — A18 ловит")
    m = mutant(MODULE, "            if i >= len(shown) or i >= len(expected) or shown[i] != expected[i]]\n",
               "            if False]\n", "ag_no_brief_check")
    caught = m is not None and m.brief_mismatches(flipped, owner) == []
    check(caught, "ответы примеров листа не сверяются — A20 ловит")
    m = mutant(MODULE, "        started.append(f\"{LABELLING_NAME}: есть метки\")\n", "        pass\n", "ag_no_started")
    d_m = case_dir("mut_started_case")
    prereg_with_package(d_m)
    (d_m / ag.LABELLING_DIRNAME).mkdir()
    pio.to_parquet(pd.DataFrame({"doc_id": ["AG-001"], "label_relevance": ["economic"]}), d_m / ag.LABELLING_DIRNAME / ag.LABELLING_NAME)
    caught = m is not None and m.supersede_package(d_m) is not None
    check(caught, "метка владельца не проверяется при замене пакета — A21 ловит")
    m = mutant(MODULE, "    return sorted(p.name for p in folder.iterdir() if p.name not in allowed) if folder.is_dir() else []\n",
               "    return []\n", "ag_no_stale")
    caught = m is not None and m.stale_package_files(pkg21, {"brief": Path("b.pdf")}) == []
    check(caught, "старые файлы в папке пакета не проверяются — A21 ловит")

    print("\n[N2] мутанты охраны")
    m = mutant(TL_MODULE, "    bad = labels[\"doc_id_v3\"].astype(str).isin(agreement)\n",
               "    bad = labels[\"doc_id_v3\"].astype(str).isin(set())\n", "tl_no_guard")
    if m is None:
        check(False, "мутант training_labels: якорь не найден")
    else:
        (agr / TL.AGREEMENT_IDS_NAME).write_text(ids_text, encoding="utf-8", newline="")
        try:
            m.refuse_agreement_labels(labels_df, d11)
            check(True, "проверка doc_id снята — A11 ловит (отказа нет)")
        except m.LabelVersionError:
            check(False, "проверка doc_id снята — мутант всё ещё отказывает")
    m = mutant(IMPORT_MODULE, "    if not package.page_ok or payload.get(\"page_sha256\") != package.page_sha256:\n",
               "    if False:\n", "cimp_no_page")
    if m is None:
        check(False, "мутант coder2_import: якорь не найден")
    else:
        ex = d9 / "mut.json"
        ex.write_text(make_export(items, labels, "1" * 64, pk.sha256, **kw), encoding="utf-8")
        try:
            m.run_import_agreement(ex, pkg, d9 / "mut.parquet", emb, lambda: True)
            check(True, "проверка самохеша снята — A9 ловит (чужой хеш принят)")
        except SystemExit:
            check(False, "проверка самохеша снята — мутант всё ещё отказывает")

    print("\n" + "=" * 78)
    if FAILURES:
        for x in FAILURES:
            print(f"  x {x}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_agreement_v13(tmp_path: Path) -> None:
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
