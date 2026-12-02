# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_TESTS = str(PROJECT_ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _pinned_labels as PL  # noqa: E402
import _untracked_data as ud  # noqa: E402
import relevance_v0 as rv  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
OWNER = "tests/test_relevance_encoders.py"
# Литералы теста (правило 1): карточки моделей, pre-check §2.
MAX_INPUT = {"labse": 512, "e5-base": 512, "e5-small": 512}
PREFIX = {"labse": "", "e5-base": "query: ", "e5-small": "query: "}
HEAD_A = {"git_commit": "a" * 40, "git_dirty": False, "code_clean": True}
HEAD_B = {**HEAD_A, "git_commit": "b" * 40}
TOKENIZER_DATA = {"labse": "hf:labse-tokenizer", "e5-base": "hf:e5-base-tokenizer",
                  "e5-small": "hf:e5-small-tokenizer"}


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


def _renc():
    import relevance_encoders as renc
    return renc


def e1_max_length(names: list[str]) -> None:
    print("\n[E1] Максимальная длина входа энкодеров")
    renc = _renc()
    for name in names:
        got = renc.max_input_tokens(name, local_files_only=True)
        check(got == MAX_INPUT[name], f"{name}: {got} = {MAX_INPUT[name]}")
    if "e5-base" in names:
        raw = renc.model_config("e5-base", local_files_only=True)["max_position_embeddings"]
        check(raw == 514, f"e5-base: max_position_embeddings {raw} = 514 (XLM-R, смещение 2 учтено)")


def chunk_defects(chunker, full: list[int], n_prefix: int, max_tokens: int) -> list[str]:
    """Нарушения разбиения на куски, сверка с полным списком id. / Бөлік ақаулары."""
    chunks = chunker(full, n_prefix, max_tokens)
    head, tail, body = full[:1 + n_prefix], full[-1:], full[1 + n_prefix:-1]
    bad = []
    if not chunks:
        return ["нет кусков"]
    if any(len(c) > max_tokens for c in chunks):
        bad.append("кусок длиннее лимита")
    if any(c[:1 + n_prefix] != head or c[-1:] != tail for c in chunks):
        bad.append("кусок без [CLS]+префикса или [SEP]")
    if [t for c in chunks for t in c[1 + n_prefix:-1]] != body:
        bad.append("тела кусков ≠ тело текста")
    return bad


def e2_variants(names: list[str], texts: list[str]) -> None:
    print("\n[E2] Варианты (a) 256, (b) 512, (c) куски по 256 — на 620 текстах")
    renc = _renc()
    for name in names:
        tok = renc.load_tokenizer(name, local_files_only=True)
        prefix_ids = tok(PREFIX[name], add_special_tokens=False)["input_ids"] if PREFIX[name] else []
        bad, n_long, n_over_512 = [], 0, 0
        for i, text in enumerate(texts):
            full = tok(PREFIX[name] + text, add_special_tokens=True, truncation=False)["input_ids"]
            n_long += len(full) > 256
            n_over_512 += len(full) > 512
            a = renc.variant_inputs(tok, name, text, "a")
            b = renc.variant_inputs(tok, name, text, "b")
            c = renc.variant_inputs(tok, name, text, "c")
            exp_a = full if len(full) <= 256 else full[:255] + full[-1:]
            exp_b = full if len(full) <= 512 else full[:511] + full[-1:]
            if a != [exp_a] or b != [exp_b]:
                bad.append(f"{i}: (a)/(b) ≠ срез полного списка")
            if full[1:1 + len(prefix_ids)] != prefix_ids:
                bad.append(f"{i}: префикс не в начале")
            chunk_bad = chunk_defects(lambda f, p, m, cc=c: cc, full, len(prefix_ids), 256)
            if chunk_bad:
                bad.append(f"{i}: (c) {chunk_bad}")
            if len(full) <= 256 and c != [full]:
                bad.append(f"{i}: короткий текст — (c) не один кусок = (a)")
        check(not bad, f"{name}: 620 текстов, длиннее 256: {n_long}, длиннее 512: {n_over_512}; "
                       f"нарушений {len(bad)} {bad[:2]}")

    long_full = list(range(0, 1)) + list(range(10, 13)) + list(range(100, 700)) + [2]

    def drops_tail(full, n_prefix, max_tokens):
        return renc.chunk_ids(full, n_prefix, max_tokens)[:-1]

    def no_prefix_after_first(full, n_prefix, max_tokens):
        chunks = renc.chunk_ids(full, n_prefix, max_tokens)
        return chunks[:1] + [c[:1] + c[1 + n_prefix:] for c in chunks[1:]]

    def one_too_long(full, n_prefix, max_tokens):
        return renc.chunk_ids(full, n_prefix, max_tokens + 1)

    check(not chunk_defects(renc.chunk_ids, long_full, 3, 256), "chunk_ids на 605 id: нарушений нет")
    for title, broken in (("теряет хвост", drops_tail), ("без префикса во втором куске", no_prefix_after_first),
                          ("кусок 257", one_too_long)):
        check(bool(chunk_defects(broken, long_full, 3, 256)), f"отрицательный контроль: кусочник «{title}» ловится")


def e3_pool() -> None:
    print("\n[E3] Пулинг кусков: среднее, затем L2-нормировка")
    renc = _renc()
    chunk_emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    owner = np.array([0, 0, 1])
    got = renc.pool_chunks(chunk_emb, owner, 2)
    expected = np.array([[2 ** -0.5, 2 ** -0.5], [0.0, 1.0]])
    check(np.allclose(got, expected), f"[1,0]+[0,1] → [0.707, 0.707]; [0,2] → [0, 1]: {got.round(3).tolist()}")

    def unnormalised(emb, own, n):
        return np.vstack([emb[own == u].mean(axis=0) for u in range(n)])

    check(not np.allclose(unnormalised(chunk_emb, owner, 2), expected), "отрицательный контроль: без нормировки ловится")
    check(raises(renc.pool_chunks, chunk_emb, owner, 3) is not None, "единица без кусков → ошибка")


def e4_encode_ids(texts: list[str]) -> None:
    print("\n[E4] Кодирование по id = SentenceTransformer.encode (e5-small, (a))")
    renc = _renc()
    model = renc.load_encoder("e5-small", local_files_only=True)
    tok = model.tokenizer
    model.max_seq_length = 256
    sample = [texts[0], "Курс тенге", texts[1], max(texts, key=len), "", texts[2]]
    reference = model.encode([PREFIX["e5-small"] + t for t in sample], normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    inputs = [renc.variant_inputs(tok, "e5-small", t, "a")[0] for t in sample]
    for bs in (1, 3):
        got = renc.encode_ids(model, inputs, tok.pad_token_id, batch_size=bs)
        diff = float(np.abs(got - reference).max())
        check(diff < 1e-5, f"batch {bs}: max |разность| {diff:.2e} < 1e-5")
    original = renc.batch_features

    def no_mask(batch, pad_id):
        feats = original(batch, pad_id)
        feats["attention_mask"] = feats["attention_mask"].clone().fill_(1)
        return feats

    with mock.patch.object(renc, "batch_features", no_mask):
        broken = renc.encode_ids(model, inputs, tok.pad_token_id, batch_size=3)
    check(float(np.abs(broken - reference).max()) > 1e-3, "отрицательный контроль: маска без паддинга ловится")


def _e5_off_windows(renc) -> None:
    """Контракт вне Windows: значения None, окно считает замеры и не падает."""
    check(all(v is None for v in renc.process_memory_mb().values()), "вне Windows process_memory_mb → все None")
    check(all(v is None for v in renc.system_memory_mb().values()), "вне Windows system_memory_mb → все None")
    with renc.MemorySampler(interval_s=0.005) as s:
        renc.time.sleep(0.05)
    check(s.peak_private_mb is None and s.peak_ws_mb is None and s.n_samples > 1,
          f"MemorySampler: пики None, замеров {s.n_samples}")
    check(s.as_dict() == {"peak_working_set_mb": None, "peak_private_mb": None, "samples": s.n_samples},
          "as_dict пишет None, запись прогона не падает")
    with mock.patch.object(renc, "process_memory_mb", lambda: dict.fromkeys(renc.PROCESS_MEMORY_KEYS, 5.0)):
        with renc.MemorySampler(interval_s=0.005) as numeric:
            pass
    check(numeric.peak_private_mb == 5.0, "отрицательный контроль: числа в окне видны, условие None их ловит")
    print("  [NOT RUN] tests/test_relevance_encoders.py E5 пики памяти: needs Windows memory API; rebuild: none")


def e5_memory() -> None:
    print("\n[E5] MemorySampler: пик в своём окне")
    renc = _renc()
    if sys.platform != "win32":
        _e5_off_windows(renc)
        return
    big = np.ones(400 * 2 ** 20 // 8)
    lifetime_peak = renc.process_memory_mb()["peak_private_mb"]
    del big
    base = renc.process_memory_mb()
    with renc.MemorySampler(interval_s=0.005) as small:
        x = np.ones(20 * 2 ** 20 // 8)
        del x
    check(small.peak_private_mb is not None and small.peak_private_mb < lifetime_peak - 300,
          f"400 МБ до окна в пик окна не входят: окно {small.peak_private_mb} < пик процесса {lifetime_peak} − 300")
    with renc.MemorySampler(interval_s=0.005) as s:
        y = np.ones(300 * 2 ** 20 // 8)
        renc.time.sleep(0.05)
        del y
    check(s.peak_private_mb >= base["private_mb"] + 250 and s.peak_ws_mb >= base["working_set_mb"] + 250
          and s.n_samples > 1,
          f"300 МБ в окне видны: private {base['private_mb']} → {s.peak_private_mb}, "
          f"ws {base['working_set_mb']} → {s.peak_ws_mb}, замеров {s.n_samples}")


def e6_cache() -> None:
    print("\n[E6] Кэш эмбеддингов: без pickle, сверка единиц и текстов")
    renc = _renc()
    d = case_dir("e6")
    units = pd.DataFrame({"unit_id": ["u1", "u2#kz", "u2#ru"], "text": ["а", "б", "в"]})
    emb = np.arange(6, dtype=np.float32).reshape(3, 2)
    renc.save_cached("e5-small", "a", emb, units, {"tokens": [3, 4, 5]}, cache_dir=d, identity=HEAD_A)
    npy, meta = renc.cache_paths("e5-small", "a", cache_dir=d)
    check(npy.is_file() and meta.is_file() and renc.cache_exists("e5-small", "a", cache_dir=d),
          f"записаны {npy.name} и {meta.name}")
    got, m = renc.load_cached("e5-small", "a", units, cache_dir=d, current=HEAD_A)
    check(np.array_equal(got, emb) and m["tokens"] == [3, 4, 5] and m["run_identity"] == HEAD_A,
          "чтение = запись, коммит записан в кэш")
    check(np.load(npy, allow_pickle=False).shape == (3, 2), "np.load(allow_pickle=False) читает")
    check(raises(renc.load_cached, "e5-small", "a", units.iloc[::-1], cache_dir=d, current=HEAD_A) is not None,
          "другой порядок единиц → ошибка")
    check(raises(renc.load_cached, "e5-small", "a", units.assign(text=["а", "б", "г"]), cache_dir=d,
                 current=HEAD_A) is not None, "другой текст → ошибка")
    check(not renc.cache_exists("e5-small", "b", cache_dir=d), "нет кэша (b) → False")

    # Кэш чужого коммита или без коммита (смоук на незакоммиченном коде) не читается.
    legacy = json.loads(meta.read_text(encoding="utf-8"))
    legacy.pop("run_identity")
    renc.save_cached("e5-small", "c", emb, units, {}, cache_dir=d, identity=HEAD_A)
    meta_c = renc.cache_paths("e5-small", "c", cache_dir=d)[1]
    meta_c.write_text(json.dumps(legacy), encoding="utf-8")

    def stale_defects() -> list[str]:
        out = []
        for name, variant, current in (("другой коммит", "a", HEAD_B), ("без коммита", "c", HEAD_A)):
            err = raises(renc.load_cached, "e5-small", variant, units, cache_dir=d, current=current)
            if err is None or "StaleArtifact" not in err:
                out.append(f"{name}: прочитан ({err})")
        return out

    check(not stale_defects(), f"кэш другого коммита и кэш без коммита → StaleArtifact {stale_defects()}")
    with mock.patch.object(renc.rv, "artifact_is_current", lambda recorded, current: True):
        check(bool(stale_defects()), "отрицательный контроль: без сверки коммита устаревший кэш читается — ловится")
    check(raises(renc.save_cached, "e5-small", "a", emb, units, {}, cache_dir=d) is not None,
          "запись кэша без identity → ошибка")


def e7_v5_hours() -> None:
    print("\n[E7] Часы скоринга v5 по времени выборки: постстратификация по ячейкам")
    renc = _renc()
    timing = {"a": {"A|short": {"seconds": 2.0}, "A|long": {"seconds": 1.0}, "B|short": {"seconds": 1.0},
                    "B|long": {"seconds": 0.5}},
              "b": {"A|long": {"seconds": 3.0}, "B|long": {"seconds": 1.0}}}
    sample_units = {"A": 10, "B": 5}
    v5_units = {"A": 1000, "B": 100}
    got_b = renc.v5_hours(timing, "b", sample_units, v5_units)
    got_a = renc.v5_hours(timing, "a", sample_units, v5_units)
    check(abs(got_b - (100 * (2 + 3) + 20 * (1 + 1)) / 3600) < 1e-12, f"(b): короткие из (a) + длинные (b) = {got_b:.4f} ч")
    check(abs(got_a - (100 * 3 + 20 * 1.5) / 3600) < 1e-12, f"(a): все единицы (a) = {got_a:.4f} ч")
    no_long = {"a": {"A|short": {"seconds": 2.0}}, "c": {}}
    check(renc.v5_hours(no_long, "c", {"A": 10}, {"A": 1000}) == 100 * 2 / 3600, "ячейка без длинных единиц → только короткие")
    check(raises(renc.v5_hours, timing, "b", {"A": 10}, {"A": 1000, "B": 100}) is not None,
          "ячейка v5 без единиц в выборке → ошибка")


class _FakeEncoder:
    """«Модель»: эмбеддинг = [длина входа, сумма id mod 97, 1]; помнит длины входов."""

    def __init__(self):
        self.seen: list[int] = []

    def get_embedding_dimension(self) -> int:
        return 3

    def __call__(self, feats):
        import torch

        ids, mask = feats["input_ids"], feats["attention_mask"]
        lengths = mask.sum(1)
        self.seen += lengths.tolist()
        sums = (ids * mask).sum(1) % 97
        return {"sentence_embedding": torch.stack([lengths.float(), sums.float(), torch.ones(len(ids))], 1)}


def e8_encode_variant(texts: list[str]) -> None:
    print("\n[E8] (b) и (c) перекодируют только длинные единицы, короткие — из (a)")
    renc = _renc()
    tok = renc.load_tokenizer("e5-small", local_files_only=True)
    sample = texts[:40] + [max(texts, key=len)]
    groups = np.array(["g1"] * 20 + ["g2"] * 21)
    tokens = np.array([len(renc.full_ids(tok, "e5-small", t)) for t in sample])
    long = tokens > rv.MAX_TOKENS
    fake = _FakeEncoder()
    emb_a, timing_a = renc.encode_variant(fake, tok, "e5-small", sample, "a", 8, groups, long, None)
    check(len(fake.seen) == len(sample) and set(timing_a) == {f"{g}|{p}" for g in ("g1", "g2") for p in ("short", "long")
                                                             if ((groups == g) & (long if p == "long" else ~long)).any()},
          f"(a): каждая единица один раз, время по ячейке и части {sorted(timing_a)}")
    fake.seen.clear()
    emb_b, timing_b = renc.encode_variant(fake, tok, "e5-small", sample, "b", 8, groups, long, emb_a)
    check(len(fake.seen) == int(long.sum()) and np.array_equal(emb_b[~long], emb_a[~long])
          and all(k.endswith("|long") for k in timing_b),
          f"(b): закодировано {len(fake.seen)} = длинных {int(long.sum())}, короткие — из (a)")
    check(bool(long.any()) and not np.array_equal(emb_b[long], emb_a[long]), "(b): длинные единицы изменились")


def d1_degenerate(names: list[str]) -> None:
    print("\n[D1] Вырожденный ввод")
    renc = _renc()
    for name in names:
        tok = renc.load_tokenizer(name, local_files_only=True)
        a = renc.variant_inputs(tok, name, "", "a")
        c = renc.variant_inputs(tok, name, "", "c")
        full = tok(PREFIX[name], add_special_tokens=True)["input_ids"]
        check(a == [full] and c == [full], f"{name}: пустой текст → [CLS] префикс [SEP] в (a) и (c)")
        check(raises(renc.variant_inputs, tok, name, "текст", "d") is not None, f"{name}: вариант d → ошибка")
    check(raises(renc.max_input_tokens, "bert-unknown") is not None, "неизвестный энкодер → ошибка")
    check(renc.chunk_ids([0, 2], 0, 256) == [[0, 2]], "chunk_ids: только спецтокены → один кусок")


def labels_for_checks(**kwargs) -> pd.DataFrame:
    """Метки для проверок (тексты 620 документов) - закреплённые версии из git (tests/_pinned_labels.py), не рабочие
    файлы: перепроверка v1.3 меняет рабочее золото (2026-10-20)."""
    return PL.load_labels(**kwargs)


def p0_pinned_labels() -> None:
    with PL.tampered_live_gold() as fake, mock.patch.dict(rv.LABEL_FILES, {"gold": fake}):
        err = raises(labels_for_checks)
    check(err is None, "метки проверок не зависят от рабочих файлов: при изменённом рабочем золоте "
                       f"(1 on-topic → off_topic) по-прежнему 620 / 233 ({err})")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="relevance_encoders_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("M3: длина входа, варианты длинных текстов, пулинг, память, кэш")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        print("\n[P0] метки проверок — закреплённые версии из git")
        p0_pinned_labels()
        try:
            _renc()
        except ImportError as exc:
            check(False, f"relevance_encoders импортируется ({exc})")
        else:
            print("\n[HF] модели и токенизаторы не из git")
            names = [n for n in ("labse", "e5-base", "e5-small")
                     if ud.requires(TOKENIZER_DATA[n], OWNER, f"E1 E2 D1 ({n})", check)]
            texts = labels_for_checks()["text"].tolist()
            e1_max_length(names)
            e2_variants(names, texts)
            e3_pool()
            if ud.requires("hf:e5-small", OWNER, "E4", check):
                e4_encode_ids(texts)
            e5_memory()
            e6_cache()
            e7_v5_hours()
            if "e5-small" in names:
                e8_encode_variant(texts)
            d1_degenerate(names)
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ЗАПУЩЕННЫЕ ПРОВЕРКИ ПРОЙДЕНЫ (строки [NOT RUN] — выше, если есть)")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_relevance_encoders(tmp_path: Path) -> None:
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
