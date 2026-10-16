# -*- coding: utf-8 -*-
from __future__ import annotations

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
    import wave2_labelling as wl  # noqa: E402
except ImportError:
    wl = None

FAILURES: list[str] = []
# Записано в docs/WAVE2_DECISIONS_2026-10-05.md (таблица правила и сводка отбора).
RECORDED = {"criteria": {"T1_list": 81, "T2_rereview": 2, "a_heat_tariffs": 21, "b_no_kz_anchor": 77,
                         "c_grid_generation": 19, "d_fuel_production": 22, "e_gov_official_speech": 41},
            "touched": 170, "pool": 330,
            "layer": {"mass": 10, "blogger": 10},
            "topic": {"off_topic": 10, "other": 5, "pensions": 2, "inflation": 1, "currency": 1, "wages": 1},
            "sentiment": {"0": 18, "-1": 2}, "language": {"ru": 11, "kz": 7, "mixed": 2}}


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def gold_like() -> pd.DataFrame:
    """Строки «золотого набора»: (uuid, слой, тема, текст) -> ожидаемые критерии."""
    rows = [
        ("g01", "mass", "inflation", "Цены в Казахстане растут", []),
        ("g02", "mass", "tariffs", "Тарифы в Алматы опять подняли", ["a_heat_tariffs"]),
        ("g03", "mass", "other", "Отопление в Астане включили поздно", ["a_heat_tariffs"]),
        ("g04", "blogger", "other", "Круизные компании в США растут", ["b_no_kz_anchor"]),
        ("g05", "blogger", "off_topic", "Футбол в США", []),
        ("g06", "blogger", "other", "KEGOC строит новые сети в РК", ["c_grid_generation"]),
        ("g07", "mass", "other", "Добыча нефти в Казахстане упала", ["d_fuel_production"]),
        ("g08", "mass", "fuel", "Бензин в Казахстане подорожал", ["d_fuel_production"]),
        ("g09", "government", "other", "Министр заявил: бюджет Казахстана вырастет", ["e_gov_official_speech"]),
        ("g10", "blogger", "other", "Министр заявил: бюджет Казахстана вырастет", []),
        ("g11", "government", "off_topic", "Министр заявил о погоде в Астане", []),
        ("g12", "mass", "other", "Тенге укрепился", []),
        ("g13", "mass", "other", "Аким пообещал снизить цены", []),
        ("g14", "blogger", "other", "Новая ГЭС на реке Или", ["b_no_kz_anchor", "c_grid_generation"]),
        ("g15", "mass", "wages", "МРП снова подняли", []),
    ]
    df = pd.DataFrame([{"doc_id": u, "doc_id_v3": f"tgcomment_@x:{i}" if layer == "mass" else f"tgpost_@x:{i}",
                        "actor_type": layer, "language": "ru", "text": text,
                        "date": "2026-03-14T20:30:00+00:00", "word_count": len(text.split()),
                        "label_topic": json.dumps([topic]), "label_sentiment": 0}
                       for i, (u, layer, topic, text, _) in enumerate(rows)])
    expected = {u: set(c) for u, _l, _t, _x, c in rows}
    return df, expected


def l1_rule() -> None:
    gold, expected = gold_like()
    flags = wl.drift_touched(gold, listed={"g12"})
    got = {u: {c for c in wl.TOUCHED_COLUMNS if flags.loc[i, c]} for i, u in zip(gold.index, gold["doc_id"])}
    expected["g12"] = {"T1_list"}
    bad = {u: (got[u], expected[u]) for u in expected if got[u] != expected[u]}
    check(not bad, f"{len(gold)} строк: критерии совпали с ожидаемыми; расхождений {len(bad)} {list(bad.items())[:2]}")


def synth_gold_pool(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame({
        "doc_id": [f"u{i:03d}" for i in range(n)], "doc_id_v3": [f"tgcomment_@x:{i}" for i in range(n)],
        "actor_type": "mass", "language": "ru", "text": [f"Тенге и цены, документ {i}" for i in range(n)],
        "date": "2026-02-01T10:00:00+00:00", "word_count": 5,
        "label_topic": [json.dumps(["off_topic" if rng.random() < 0.5 else "inflation"]) for _ in range(n)],
        "label_sentiment": 0,
    })


def l2_select() -> None:
    gold = synth_gold_pool()
    flags = wl.drift_touched(gold, listed={"u000", "u001"})
    a = wl.select_drift(gold, flags, seed=5, n_on=3, n_off=3)
    b = wl.select_drift(gold, flags, seed=5, n_on=3, n_off=3)
    topics = gold.set_index("doc_id").loc[a, "label_topic"].map(wl.gold_topic)
    check(a == b and len(set(a)) == 6 and not {"u000", "u001"} & set(a)
          and (topics[:3] != "off_topic").all() and (topics[3:] == "off_topic").all(),
          "отбор: 3 on-topic + 3 off-topic, без затронутых, тот же seed — тот же отбор")


def synth_build(n_wave2: int = 30, date_mode: str = "full", seed: int = 7):
    key = pd.DataFrame({"doc_id": [f"tgpost_@a:{i}" if i % 3 else f"tgcomment_@a:{i}" for i in range(n_wave2)]})
    key["order"] = np.random.default_rng(1).permutation(n_wave2)
    wave2_rows = pd.DataFrame({"doc_id": key["doc_id"], "text": [f"Текст {i}" for i in range(n_wave2)],
                               "date": "2026-03-14T20:30:00+00:00", "word_count": 2,
                               "source": ["telegram_comment" if d.startswith("tgcomment") else "telegram_post"
                                          for d in key["doc_id"]]})
    gold = synth_gold_pool()
    drift = ["u010", "u011", "u012", "u013"]
    labelling, items = wl.build_items(key, wave2_rows, gold, drift, date_mode, seed=seed)
    return key, gold, drift, labelling, items


def l3_build() -> None:
    key, gold, drift, labelling, items = synth_build()
    check(list(labelling.columns) == wl.LABELLING_COLUMNS
          and not {"channel_or_portal", "actor_type", "stratum", "stratum_id", "p_on_topic", "keyword_pass",
                   "language", "source"} & set(labelling.columns),
          f"колонки файла разметки: {list(labelling.columns)[:6]}… — без канала, слоя, страты, p, ключей, языка")
    check(labelling["doc_id"].tolist() == [f"W2-{i:04d}" for i in range(1, len(labelling) + 1)],
          "id W2-0001…W2-NNNN подряд")
    w2 = items[items["kind"] == "wave2"].sort_values("position")["source_id"].tolist()
    check(w2 == key.sort_values("order")["doc_id"].tolist(), "порядок документов волны 2 = закоммиченный порядок")
    pos = items.loc[items["kind"] == "drift", "position"].to_numpy()
    blocks = np.array_split(np.arange(len(items)), len(drift))
    check(sorted(items.loc[items["kind"] == "drift", "source_id"]) == sorted(drift)
          and all(((pos >= b[0]) & (pos <= b[-1])).sum() == 1 for b in blocks),
          "дрейф: все 4 документа, по одному в каждом из 4 блоков последовательности")
    check(wl.indistinguishable(labelling, items) == [], "неразличимость: замечаний нет, метки пусты")
    dates = {m: synth_build(date_mode=m)[3]["date"].iloc[0] for m in wl.DATE_MODES}
    check(dates == {"none": "", "month": "2026-03", "full": "2026-03-15"},
          f"дата 2026-03-14 20:30 UTC по Астане (UTC+5): {dates}")
    com = labelling["is_comment"].to_numpy()
    check(com.dtype == bool and com.sum() > 0 and (~com).sum() > 0, "is_comment — bool, есть и посты, и комментарии")


def l4_seal() -> None:
    _key, _gold, _drift, _labelling, items = synth_build()
    tmp = Path(tempfile.mkdtemp(prefix="wave2_drift_"))
    (tmp / "wave2_preregistration.json").write_text(json.dumps({"kappa": {"sha256": "x"}}), encoding="utf-8")
    nonce = "cd" * 32
    prereg = wl.seal_drift(items, tmp, nonce=nonce)
    d = items[items["kind"] == "drift"].sort_values("position")
    lines = [f"{s}\t{p}" for s, p in zip(d["source_id"], d["position"])]
    own = hashlib.sha256((nonce + "\n" + "\n".join(lines)).encode("utf-8")).hexdigest()
    check(prereg["drift"]["sha256"] == own and prereg["kappa"] == {"sha256": "x"},
          "хэш дрейфа = свой пересчёт; запись каппы в pre-registration не тронута")
    try:
        wl.seal_drift(items, tmp)
        again = False
    except SystemExit:
        again = True
    check(again, "повторная регистрация дрейфа → отказ")
    swapped = lines[1:] + [lines[0].replace("\t", "\t9")]
    check(wl.bws.commitment(nonce, swapped) != own, "отр. контроль: подменённый список дрейфа не сходится с хэшем")


def l5_pass2() -> None:
    _key, _gold, _drift, labelling, items = synth_build()
    kappa = items[items["kind"] == "wave2"]["source_id"].iloc[[2, 7, 11]].tolist()
    labelling.loc[labelling.index[0], "label_sentiment"] = 1          # первый проход что-то разметил
    rows, mapping = wl.kappa_pass2(labelling, items, kappa)
    first = items[items["source_id"].isin(kappa)].sort_values("position")["item_id"].tolist()
    check(rows["doc_id"].tolist() == ["K2-001", "K2-002", "K2-003"] and mapping["item_id"].tolist() == first
          and rows["text"].tolist() == labelling.set_index("doc_id").loc[first, "text"].tolist(),
          "второй проход: только документы каппы, тот же порядок, новые id K2-NNN")
    check(rows[[*wl.H.LABEL_COLS, *wl.H.WAVE2_LABEL_COLS]].isna().all().all()
          and list(rows.columns) == wl.LABELLING_COLUMNS, "второй проход: метки пусты, колонки как в первом")


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def l6_freeze() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        lab, events = tmp / "lab.parquet", tmp / "lab.events.jsonl"
        frozen, record = tmp / "frozen", tmp / "frozen.json"
        full = pd.DataFrame({"doc_id": ["W2-0001", "W2-0002"], "label_sentiment": pd.array([0, 1], dtype="Int64")})
        part = full.assign(label_sentiment=pd.array([0, None], dtype="Int64"))
        part.to_parquet(lab, index=False)
        events.write_text('{"t": 1.0, "item": "W2-0001", "event": "save"}\n', encoding="utf-8")
        refused = raises(lambda: wl.freeze_labels(lab, events, frozen, record), SystemExit) and not record.exists()
        check(refused, "заморозка до конца волны 2 (есть неразмеченные) → отказ, ничего не записано")
        full.to_parquet(lab, index=False)
        rec = wl.freeze_labels(lab, events, frozen, record)
        on_disk = json.loads(record.read_text(encoding="utf-8"))
        check(rec["labels_sha256"] == hashlib.sha256(lab.read_bytes()).hexdigest() == on_disk["labels_sha256"]
              and rec["events_sha256"] == hashlib.sha256(events.read_bytes()).hexdigest() and rec["n_items"] == 2
              and (frozen / wl.FROZEN_NAME).read_bytes() == lab.read_bytes(),
              "заморозка: копия файла разметки и журнала, SHA-256 = hashlib, запись на диске")
        check(wl.verify_frozen(frozen, record), "проверка заморозки: копии совпадают с записанными хэшами")
        check(raises(lambda: wl.freeze_labels(lab, events, frozen, record), SystemExit),
              "повторная заморозка → отказ (снимок пишется один раз)")
        (frozen / wl.FROZEN_NAME).write_bytes(b"tampered")
        check(not wl.verify_frozen(frozen, record), "отр. контроль: изменённая копия → проверка не проходит")
        check(not wl.verify_frozen(tmp / "nothing", tmp / "no.json"), "нет записи заморозки → проверка не проходит")


def r1_real() -> None:
    gold = wl.load_gold()
    flags = wl.drift_touched(gold, wl.listed_gold_ids())
    s = wl.drift_summary(gold, flags, wl.select_drift(gold, flags))
    got = {"criteria": s["criteria"], "touched": s["touched"], "pool": s["pool"],
           **{k: s["selected"][k] for k in ("layer", "topic", "sentiment", "language")}}
    check(got == RECORDED, "сводка правила и отбора на золотом наборе = записанной в docs/WAVE2_DECISIONS "
                           f"(расходится: {[k for k in RECORDED if got.get(k) != RECORDED[k]]})")


def d1_degenerate() -> None:
    check(wl.display_date(None, "full") == "" and wl.display_date(float("nan"), "month") == "",
          "пустая дата → пусто")
    try:
        wl.display_date("2026-01-01", "week")
        ok = False
    except ValueError:
        ok = True
    check(ok, "неизвестный режим даты → ValueError")
    check(len(wl.spread_positions(10, 0, np.random.default_rng(1))) == 0, "k = 0 → нет позиций")
    gold = synth_gold_pool(6)
    try:
        wl.select_drift(gold, wl.drift_touched(gold, set()), n_on=10, n_off=10)
        ok = False
    except ValueError:
        ok = True
    check(ok, "пул меньше запрошенного → ValueError")


def n1_negative() -> None:
    _key, gold, _drift, labelling, items = synth_build()
    drift_rows = items["kind"].to_numpy() == "drift"
    copied = labelling.copy()
    copied.loc[drift_rows, "label_sentiment"] = 0                  # метки из золота
    check(any("непустых меток" in p for p in wl.indistinguishable(copied, items)),
          "отр. контроль: метки из золота в строках дрейфа → замечание")
    uuid_id = labelling.copy()
    uuid_id.loc[drift_rows, "doc_id"] = items.loc[drift_rows, "source_id"].to_numpy()
    check(any("формате" in p for p in wl.indistinguishable(uuid_id, items)),
          "отр. контроль: uuid золота вместо id позиции → замечание")
    channel = labelling.assign(channel_or_portal="@x")
    check(any("колонки" in p for p in wl.indistinguishable(channel, items)),
          "отр. контроль: колонка канала в файле → замечание")
    typed = labelling.copy()
    typed["word_count"] = typed["word_count"].astype(object)
    typed.loc[drift_rows, "word_count"] = typed.loc[drift_rows, "word_count"].astype(str)
    check(any("word_count" in p for p in wl.indistinguishable(typed, items)),
          "отр. контроль: другой тип значения у строк дрейфа → замечание")


def main() -> None:
    FAILURES.clear()
    print("=" * 78)
    print("wave2_labelling: дрейф, слепой файл разметки, второй проход каппы")
    print("=" * 78)
    check(wl is not None, "scripts/wave2_labelling.py импортируется")
    if wl is None:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    for title, fn in (("L1 правило «затронут»", l1_rule), ("L2 отбор", l2_select), ("L3 сборка файла", l3_build),
                      ("L4 запечатывание дрейфа", l4_seal), ("L5 второй проход каппы", l5_pass2),
                      ("L6 заморозка меток", l6_freeze),
                      ("R1 реальный золотой набор", r1_real), ("D1 вырожденный ввод", d1_degenerate),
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


def test_wave2_labelling() -> None:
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
