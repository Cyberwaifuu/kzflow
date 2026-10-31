# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import parquet_io as pio  # noqa: E402
if str(PROJECT_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
import _untracked_data as ud  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
LAYERS = ("government", "blogger", "mass")
DIM = 4
COEF = np.array([0.8, -1.5, 2.0, 0.6, 0.3, 0.2])
INTERCEPT = -0.4
PLATT = (1.2, -0.3)
KZ = ("Қазақстан Ұлттық банкі базалық мөлшерлемені өзгеріссіз қалдыру туралы шешім қабылдады. "
      "Инфляция деңгейі биыл төмендеуді жалғастыруда деп хабарлады банк өкілдері.")
RU = ("Национальный банк Казахстана принял решение сохранить базовую ставку без изменений. "
      "Уровень инфляции в этом году продолжает снижаться, сообщили представители банка.")
PARALLEL_AT = (4, 11)
KZ_IDS = ["tg_004", "tg_011"]
MACHINE = {"os": "Darwin", "machine": "arm64", "processor": "arm"}
IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}
DIRTY = {**IDENT, "git_dirty": True, "dirty_paths": ["scripts/x.py"], "code_clean": False}


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _es():
    import embed_store as es
    return es


def unit_text(i: int) -> str:
    """Текст единицы документа i по построению (у parallel - русская половина)."""
    return RU if i in PARALLEL_AT else f"текст {i} " + "налог бюджет " * (i % 3) + "сегодня"


def synth_v5(path: Path, n: int = 25, *, tag: str = "") -> pd.DataFrame:
    """Мини-v5: колонки, которые читает хранилище, и pandas-метаданные; два parallel."""
    rows = [{"doc_id": f"tg_{i:03d}", "source": "telegram_post" if i % 2 else "telegram_comment",
             "actor_type": LAYERS[i % 3], "language": "parallel" if i in PARALLEL_AT else ("ru" if i % 4 else "kz"),
             "text": (KZ + "\n\n" + RU) if i in PARALLEL_AT else unit_text(i) + tag,
             "word_count": 3 + i, "n_keywords_self": i % 3, "parent_keyword_pass": None if i % 2 else bool(i % 3),
             "keyword_pass": bool(i % 3), "build_run_id": "synth"} for i in range(n)]
    df = pd.DataFrame(rows)
    if n == 0:
        df = pd.DataFrame({c: pd.Series(dtype=t) for c, t in (
            ("doc_id", str), ("source", str), ("actor_type", str), ("language", str), ("text", str),
            ("word_count", "int64"), ("n_keywords_self", "int64"), ("parent_keyword_pass", "boolean"),
            ("keyword_pass", bool), ("build_run_id", str))})
    pio.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
    return df


def fake_encode(texts) -> np.ndarray:
    """Детерминированные единичные векторы размерности DIM из простых свойств текста."""
    v = np.array([[len(t) + 1.0, t.count("а") + 0.5, t.count("е") + 0.25, (sum(map(ord, t)) % 97) / 10 + 0.1]
                  for t in texts], dtype=np.float64).reshape(len(texts), DIM)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32) if len(texts) else v.astype(np.float32)


def config(**over) -> dict:
    return {**_es().store_config(dim=DIM), **over}


def fake_model(variant: str = "ru"):
    es = _es()
    rs = es.rs
    head = rs.Head(mean=np.zeros(DIM + 2), scale=np.ones(DIM + 2), coef=COEF.copy(), intercept=INTERCEPT)
    cfg = config()
    return rs.ScoringModel(head=head, platt=PLATT, variant=variant, kw="self+parent", threshold_raw=0.5,
                           threshold_p=float(rs.rcv.platt_apply([0.5], *PLATT)[0]), training_doc_ids=[],
                           info={"encoder": cfg["encoder"], "repo": cfg["repo"], "revision": cfg["revision"],
                                 "prefix": cfg["prefix"], "long_variant": cfg["long_variant"]}, sha256="a" * 64)


def expected_p(df: pd.DataFrame) -> np.ndarray:
    """Независимо от модуля: float32 эмбеддинг текста единицы + ключевые -> LR -> sigmoid -> Platt."""
    emb = fake_encode([unit_text(i) for i in range(len(df))]).astype(np.float64)
    x = np.column_stack([emb, np.log1p(df["n_keywords_self"].astype(float)),
                         df["parent_keyword_pass"].fillna(False).astype(float)]) if len(df) else np.zeros((0, DIM + 2))
    raw = 1 / (1 + np.exp(-(x @ COEF + INTERCEPT)))
    s = np.clip(raw, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(PLATT[0] * np.log(s / (1 - s)) + PLATT[1])))


def write_scored(path: Path, df: pd.DataFrame, drop: int | None = None) -> None:
    p = expected_p(df).astype(np.float32)
    ids = df["doc_id"].astype(str).tolist()
    if drop is not None:
        ids, p = ids[:drop] + ids[drop + 1:], np.delete(p, drop)
    pio.write_table(pa.table({"doc_id": pa.array(ids, pa.large_string()), "p_on_topic": pa.array(p, pa.float32())}), path)


def build(d: Path, df_n: int = 25, *, batch: int = 7, identity: dict = IDENT, encode=fake_encode,
          require_clean: bool = True) -> tuple[Path, Path, pd.DataFrame]:
    es = _es()
    v5 = d / "v5.parquet"
    df = synth_v5(v5, df_n)
    es.encode_batches(v5, encode, d / "parts", batch_docs=batch, identity=identity, v5_sha=es.rs.file_sha256(v5),
                      config=config())
    es.assemble(v5, d / "parts", d / "store.parquet", identity=identity, config=config(), require_clean=require_clean,
                machine=MACHINE)
    return v5, d / "store.parquet", df


def rewrite_store(src: Path, dst: Path, fn) -> None:
    t = pio.read_table(src)
    md = t.schema.metadata
    pio.write_table(fn(t).replace_schema_metadata(md), dst)


def set_meta(src: Path, dst: Path, **over) -> None:
    es = _es()
    t = pio.read_table(src)
    md = json.loads(t.schema.metadata[es.METADATA_KEY])
    for k, v in over.items():
        if k == "config":
            md["config"] = {**md["config"], **v}
        else:
            md[k] = v
    pio.write_table(t.replace_schema_metadata({es.METADATA_KEY: json.dumps(md).encode("utf-8")}), dst)


def e1_end_to_end() -> None:
    print("\n[E1] Сквозной прогон")
    es = _es()
    import filter_and_annotate as fa

    check(fa.split_parallel(KZ + "\n\n" + RU) == (KZ, RU), "предусловие: нарезка parallel даёт (KZ, RU) теста")
    d = case_dir("e1")
    v5, store, df = build(d)
    ids, units, emb, md = es.load_store(store)
    check(ids == df["doc_id"].tolist(), "doc_id = v5 в том же порядке")
    want_units = ["ru" if i in PARALLEL_AT else "" for i in range(len(df))]
    check(units == want_units, "unit = 'ru' ровно у parallel")
    want = fake_encode([unit_text(i) for i in range(len(df))]).astype(np.float16)
    check(emb.dtype == np.float16 and emb.shape == (len(df), DIM) and np.array_equal(emb, want),
          "emb = float16(энкодер(текст единицы)) поэлементно")
    sch = pio.read_schema(store)
    check(str(sch.field("emb").type) == f"fixed_size_list<element: halffloat>[{DIM}]"
          and sch.field("doc_id").type == pa.large_string(), f"типы колонок ({sch.field('emb').type})")
    import hashlib
    check(md["config"] == config() and md["code_clean"] is True and md["run_identity"]["git_commit"] == IDENT["git_commit"]
          and md["emb_sha256"] == hashlib.sha256(want.tobytes()).hexdigest() and md["rows"] == len(df),
          "метаданные: конфигурация, коммит, хэш эмбеддингов, строки")


def e2_resume() -> None:
    print("\n[E2] Возобновление после обрыва")
    es = _es()
    d = case_dir("e2")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    sha = es.rs.file_sha256(v5)
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("обрыв")
        return fake_encode(texts)

    err = raises(es.encode_batches, v5, flaky, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha, config=config())
    check(err is not None and len(list((d / "parts").glob("part_*.parquet"))) == 2, f"обрыв на третьем батче ({err})")
    again = es.encode_batches(v5, fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha, config=config())
    check(again["reused"] == 2 and again["computed"] == 2, f"готовые части не пересчитаны {again}")
    es.assemble(v5, d / "parts", d / "store.parquet", identity=IDENT, config=config())
    ref = case_dir("e2_ref")
    _, ref_store, _ = build(ref)
    a, b = es.load_store(d / "store.parquet"), es.load_store(ref_store)
    check(a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]), "итог = прогону без обрыва")


def e3_assemble_guards() -> None:
    print("\n[E3] assemble отказывает")
    es = _es()
    d = case_dir("e3")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    sha = es.rs.file_sha256(v5)
    es.encode_batches(v5, fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha, config=config())
    out = d / "store.parquet"
    check(raises(es.assemble, v5, d / "parts", out, identity=IDENT, config=config()) is None,
          "отр. контроль: верные части собираются")

    def variant(name: str, mutate) -> Path:
        p = d / name
        shutil.copytree(d / "parts", p)
        mutate(p)
        return p

    p = variant("missing", lambda p: (p / "part_00002.parquet").unlink())
    check(raises(es.assemble, v5, p, out, identity=IDENT, config=config()) is not None, "нет части → отказ")
    p = variant("dup", lambda p: shutil.copy(p / "part_00000.parquet", p / "part_09999.parquet"))
    check("дубли" in (raises(es.assemble, v5, p, out, identity=IDENT, config=config()) or ""), "копия части → отказ (дубли)")
    check(raises(es.assemble, v5, d / "parts", out, identity=IDENT, config=config(revision="0" * 40)) is not None,
          "другая конфигурация → отказ")
    check(raises(es.assemble, v5, d / "parts", out, identity={**IDENT, "git_commit": "e" * 40}, config=config()) is not None,
          "часть другого коммита → отказ")
    dirty = case_dir("e3_dirty")
    es.encode_batches(v5, fake_encode, dirty, batch_docs=7, identity=DIRTY, v5_sha=sha, config=config())
    check(raises(es.assemble, v5, dirty, out, identity=DIRTY, config=config()) is not None,
          "часть незакоммиченного кода → отказ по умолчанию")
    err = raises(es.assemble, v5, dirty, d / "smoke.parquet", identity=DIRTY, config=config(), require_clean=False)
    check(err is None and json.loads(pio.read_schema(d / "smoke.parquet").metadata[es.METADATA_KEY])["code_clean"] is False,
          f"смоук собирается и помечен code_clean = false ({err})")
    check(raises(es.load_store, d / "smoke.parquet") is not None and raises(es.load_store, d / "smoke.parquet",
                                                                           require_clean=False) is None,
          "load_store не читает хранилище смоука без require_clean=False")
    synth_v5(v5, tag=" изм")
    check(raises(es.assemble, v5, d / "parts", out, identity=IDENT, config=config()) is not None, "v5 изменился → отказ")


def e4_reuse() -> None:
    print("\n[E4] Переиспользование частей")
    es = _es()
    d = case_dir("e4")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    sha = es.rs.file_sha256(v5)
    kw = dict(batch_docs=7, v5_sha=sha)
    es.encode_batches(v5, fake_encode, d / "parts", identity=IDENT, config=config(), **kw)
    same = es.encode_batches(v5, fake_encode, d / "parts", identity=IDENT, config=config(), **kw)
    check(same["reused"] == 4 and same["computed"] == 0, f"та же конфигурация и коммит → все переиспользованы {same}")
    other = es.encode_batches(v5, fake_encode, d / "parts", identity=IDENT, config=config(revision="1" * 40), **kw)
    check(other["computed"] == 4, f"отр. контроль: другая ревизия → пересчёт {other}")
    case = case_dir("e4_dirty")
    es.encode_batches(v5, fake_encode, case, identity=DIRTY, config=config(), **kw)
    again = es.encode_batches(v5, fake_encode, case, identity=DIRTY, config=config(), **kw)
    check(again["computed"] == 4 and again["reused"] == 0, f"отр. контроль: незакоммиченный код → не переиспользуется {again}")


def e5_atomic() -> None:
    print("\n[E5] Атомарная запись")
    es = _es()
    d = case_dir("e5")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    es.encode_batches(v5, fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=es.rs.file_sha256(v5),
                      config=config())

    def broken(table, where, *a, **k):
        Path(where).write_bytes(b"partial")
        raise OSError("диск")

    with mock.patch.object(es.pio, "write_table", broken):
        err = raises(es.assemble, v5, d / "parts", d / "store.parquet", identity=IDENT, config=config())
    check(err is not None and not (d / "store.parquet").exists() and not (d / "store.parquet.tmp").exists(),
          f"сбой записи → нет файла и временного файла ({err})")


def e6_verify() -> None:
    print("\n[E6] verify")
    es = _es()
    d = case_dir("e6")
    v5, store, df = build(d)
    scored = d / "scored.parquet"
    write_scored(scored, df)
    model = fake_model()
    ok = es.verify(v5, store, scored, model, encode=None)
    check(ok["all_ok"], f"верное хранилище проходит: {[c['name'] for c in ok['checks'] if not c['ok']]}")

    def failed(path: Path, name: str, **kw) -> bool:
        s = es.verify(v5, path, kw.pop("scored", scored), model, encode=None, **kw)
        return not s["all_ok"] and name in [c["name"] for c in s["checks"] if not c["ok"]]

    p = d / "drop.parquet"
    rewrite_store(store, p, lambda t: t.slice(0, t.num_rows - 1))
    check(failed(p, "rows"), "отр. контроль: пропавшая строка → rows")
    p = d / "swap.parquet"
    order = list(range(len(df)))
    order[1], order[2] = order[2], order[1]
    rewrite_store(store, p, lambda t: t.take(pa.array(order)))
    check(failed(p, "doc_id_order"), "отр. контроль: переставленные строки → doc_id_order")
    p = d / "unit.parquet"
    rewrite_store(store, p, lambda t: t.set_column(1, "unit", pa.array([""] * t.num_rows, pa.string())))
    check(failed(p, "unit"), "отр. контроль: неверная единица parallel → unit")
    p_ref = expected_p(df)
    j = int(np.argmax(np.abs(p_ref - p_ref[0])))
    check(abs(p_ref[j] - p_ref[0]) > es.P_TOL, "предусловие: у документов 0 и j разные p")
    p = d / "foreign.parquet"

    def foreign(t):
        emb = es.emb_matrix(t.column("emb"), DIM).copy()
        emb[0] = emb[j]
        return t.set_column(2, "emb", es.emb_array(emb.astype(np.float32), DIM))
    rewrite_store(store, p, foreign)
    check(failed(p, "p_on_topic_reproduced") and not failed(p, "norms"),
          "отр. контроль: чужой эмбеддинг (норма та же) → p_on_topic_reproduced, нормы в порядке")
    p = d / "f32.parquet"
    rewrite_store(store, p, lambda t: t.set_column(2, "emb", pa.FixedSizeListArray.from_arrays(
        pa.array(es.emb_matrix(t.column("emb"), DIM).astype(np.float32).reshape(-1), pa.float32()), DIM)))
    check(failed(p, "schema"), "отр. контроль: emb в float32 → schema")
    p = d / "rev.parquet"
    set_meta(store, p, config={"revision": "0" * 40})
    check(failed(p, "config_vs_model"), "отр. контроль: ревизия ≠ модели → config_vs_model")
    p = d / "smoke.parquet"
    set_meta(store, p, code_clean=False, smoke=True)
    check(failed(p, "code_clean") and not failed(p, "code_clean", require_clean=False),
          "отр. контроль: хранилище смоука → code_clean (в режиме смоука — не провал)")
    sc2 = d / "scored_missing.parquet"
    write_scored(sc2, df, drop=3)
    check(failed(store, "scored_docs", scored=sc2), "отр. контроль: документа нет в скоринговом файле → scored_docs")


def e7_fresh() -> None:
    print("\n[E7] Контроль float32")
    es = _es()
    d = case_dir("e7")
    v5, store, df = build(d)
    scored = d / "scored.parquet"
    write_scored(scored, df)
    s = es.verify(v5, store, scored, fake_model(), encode=fake_encode, n_fresh=10, n_parallel=2)
    names = {c["name"]: c for c in s["checks"]}
    check(s["all_ok"] and names["fresh_vs_store"]["ok"] and names["fresh_p_vs_scored"]["ok"]
          and names["fresh_vs_store"]["detail"]["parallel"] == 2,
          f"тот же энкодер: свежие float32 = хранилищу и скоринговому файлу ({names['fresh_vs_store']['detail']})")

    def other(texts):
        return fake_encode([t + " x" for t in texts])
    s = es.verify(v5, store, scored, fake_model(), encode=other, n_fresh=10, n_parallel=2)
    bad = {c["name"] for c in s["checks"] if not c["ok"]}
    check({"fresh_vs_store", "fresh_p_vs_scored"} <= bad, f"отр. контроль: другой энкодер → оба контроля падают {bad}")


def e8_reproduce() -> None:
    print("\n[E8] p из хранилища")
    es = _es()
    d = case_dir("e8")
    v5, store, df = build(d)
    _, _, emb, _ = es.load_store(store)
    p = es.reproduce_p(emb, df, fake_model(), chunk=6)
    diff = np.abs(p - expected_p(df))
    check(diff.max() <= es.P_TOL and diff.max() > 0, f"p = формуле теста в пределах допуска, float16 сдвигает ({diff.max():.2e})")
    p32 = es.reproduce_p(fake_encode([unit_text(i) for i in range(len(df))]), df, fake_model(), chunk=6)
    check(np.abs(p32 - expected_p(df)).max() < 1e-12, "из float32 — ровно формула теста (куски по 6 строк)")
    check(raises(es.reproduce_p, emb, df, fake_model("mean")) is not None, "вариант модели 'mean' → отказ")
    check(raises(es.reproduce_p, emb[:-1], df, fake_model()) is not None, "строк эмбеддингов ≠ строк v5 → отказ")
    m2 = fake_model()
    m2.head, m2.kind = None, "m2"
    msg = raises(es.reproduce_p, emb, df, m2) or ""
    check(msg.startswith("ValueError") and "M3" in msg, f"модель без головы (M2) → ValueError с M3 ({msg[:60]})")


def e10_verify_defaults() -> None:
    print("\n[E10] verify по умолчанию — модель v0")
    es = _es()
    a = es.parse_args(["verify"])
    root = es.rv.PROJECT_ROOT
    check(a.model_dir == root / "models" / "relevance_v0" / "final", f"--model-dir = relevance_v0/final ({a.model_dir})")
    check(a.scored == root / "data" / "filtered" / "all_documents_v5_scored.parquet", f"--scored = скоринг v0 ({a.scored.name})")
    check(a.model_dir != es.rs.MODEL_DIR and a.scored != es.rs.SCORED_PATH, "не модель и не файл relevance_score (v1)")


def e9_encode_command() -> None:
    print("\n[E9] encode на незакоммиченном коде")
    es = _es()
    d = case_dir("e9")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    calls = {"encoder": 0}

    class FakeEnc:
        def get_embedding_dimension(self):
            return DIM

    def fake_loader():
        calls["encoder"] += 1
        return FakeEnc(), fake_encode
    cfg = config()
    with (mock.patch.object(es, "_encoder", fake_loader),
          mock.patch.object(es, "store_config", lambda dim=None: cfg),
          mock.patch.object(es, "labelled_kz_ids", lambda: []),
          mock.patch.object(es, "_loaded_code", lambda smoke: {})):
        with mock.patch.object(es.rv, "run_identity", lambda: DIRTY):
            err = raises(es.encode_command, v5, d / "parts", 7, None, d / "s.json", False)
        check(err is not None and "StaleArtifact" in err and calls["encoder"] == 0
              and not (d / "parts").exists(), f"без --smoke — отказ до загрузки энкодера ({err})")
        with mock.patch.object(es.rv, "run_identity", lambda: IDENT):
            err = raises(es.encode_command, v5, d / "parts", 7, None, d / "s.json", False)
        check(err is None and len(list((d / "parts").glob("part_*.parquet"))) == 4,
              f"отр. контроль: чистый код → части записаны ({err})")


def kz_setup(d: Path) -> tuple[Path, Path, pd.DataFrame]:
    """Части v5 и kz-половин, хранилище с половинами, файл оценок."""
    es = _es()
    v5 = d / "v5.parquet"
    df = synth_v5(v5)
    sha = es.rs.file_sha256(v5)
    es.encode_batches(v5, fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha, config=config())
    es.encode_kz_halves(v5, fake_encode, d / "parts", kz_ids=KZ_IDS, identity=IDENT, v5_sha=sha, config=config())
    store = d / "store.parquet"
    es.assemble(v5, d / "parts", store, identity=IDENT, config=config(), kz_ids=KZ_IDS, machine=MACHINE)
    write_scored(d / "scored.parquet", df)
    return v5, store, df


def e11_kz_encode() -> None:
    print("\n[E11] kz-половины размеченных parallel: кодирование")
    es = _es()
    d = case_dir("e11")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    sha = es.rs.file_sha256(v5)
    calls: list[list[str]] = []

    def spy(texts):
        calls.append(list(texts))
        return fake_encode(texts)
    kw = dict(identity=IDENT, v5_sha=sha, config=config())
    s = es.encode_kz_halves(v5, spy, d / "parts", kz_ids=KZ_IDS, **kw)
    check(calls == [[KZ, KZ]] and s == {"kz_halves": 2, "computed": 1, "reused": 0}, f"кодируются казахские половины (литерал) {s}")
    t = pio.read_table(d / "parts" / es.KZ_PART)
    check(t.column("doc_id").to_pylist() == KZ_IDS and t.column("unit").to_pylist() == ["kz", "kz"], "doc_id и unit = kz")
    got = es.emb_matrix(t.column("emb"), DIM).astype(np.float32)
    check(np.allclose(got, fake_encode([KZ, KZ]), atol=1e-3), "векторы = кодированию половины")
    s = es.encode_kz_halves(v5, spy, d / "parts", kz_ids=KZ_IDS, **kw)
    check(len(calls) == 1 and s["reused"] == 1, "повтор: часть из файла")
    check("ValueError" in str(raises(es.encode_kz_halves, v5, spy, d / "p2", kz_ids=["tg_000"], **kw)), "документ не parallel → отказ")
    check("ValueError" in str(raises(es.encode_kz_halves, v5, spy, d / "p3", kz_ids=["нет"], **kw)), "документа нет в v5 → отказ")
    s = es.encode_kz_halves(v5, spy, d / "p4", kz_ids=[], **kw)
    check(s["kz_halves"] == 0 and not list((d / "p4").glob("*")), "пустой список → части нет")


def e12_kz_assemble() -> None:
    print("\n[E12] kz-половины: сборка")
    es = _es()
    d = case_dir("e12")
    v5, store, df = kz_setup(d)
    ids, units, emb, md = es.load_store(store)
    check(ids[:25] == df["doc_id"].tolist() and ids[25:] == KZ_IDS and units[25:] == ["kz", "kz"], "сначала v5 в его порядке, затем половины")
    check(units[:25] == ["ru" if i in PARALLEL_AT else "" for i in range(25)], "основные строки как раньше (parallel → ru)")
    check(md["rows"] == 27 and md["v5_rows"] == 25 and md["kz_halves"]["n"] == 2 and md["machine"] == MACHINE,
          "метаданные: строки, v5, половины, машина")
    check(np.allclose(emb[25:].astype(np.float32), fake_encode([KZ, KZ]), atol=1e-3), "векторы половин в хранилище")
    kw = dict(identity=IDENT, config=config(), machine=MACHINE)
    check("StaleArtifact" in str(raises(es.assemble, v5, d / "parts", d / "x.parquet", kz_ids=KZ_IDS + ["tg_000"], **kw)),
          "другой список половин → отказ")
    (d / "parts" / es.KZ_PART).unlink()
    check("StaleArtifact" in str(raises(es.assemble, v5, d / "parts", d / "y.parquet", kz_ids=KZ_IDS, **kw))
          and not (d / "y.parquet").exists(), "нет части половин → отказ, файла нет")


def e13_kz_verify() -> None:
    print("\n[E13] kz-половины: verify")
    es = _es()
    d = case_dir("e13")
    v5, store, df = kz_setup(d)
    model = fake_model()
    r = es.verify(v5, store, d / "scored.parquet", model, encode=fake_encode, n_fresh=5, n_parallel=1, kz_ids=KZ_IDS)
    names = {c["name"]: c["ok"] for c in r["checks"]}
    check(r["all_ok"] and names.get("kz_halves") and names.get("kz_fresh_vs_store") and names.get("machine"), f"хранилище с половинами проходит {r['checks'][-1]}")

    def fails(path: Path, name: str, **kw) -> bool:
        res = es.verify(v5, path, d / "scored.parquet", model, encode=fake_encode, n_fresh=5, n_parallel=1, **kw)
        return not res["all_ok"] and not {c["name"]: c["ok"] for c in res["checks"]}.get(name, False)
    check(fails(store, "kz_halves", kz_ids=KZ_IDS[:1]), "ожидается другой список → провал kz_halves")
    plain = d / "plain.parquet"
    es.assemble(v5, d / "parts", plain, identity=IDENT, config=config(), machine=MACHINE)
    check(fails(plain, "rows", kz_ids=KZ_IDS), "хранилище без половин при ожидаемых половинах → провал")
    bad_unit = d / "bad_unit.parquet"
    rewrite_store(store, bad_unit, lambda t: t.set_column(t.schema.get_field_index("unit"), "unit",
                                                          pa.array(t.column("unit").to_pylist()[:25] + ["ru", "kz"], t.schema.field("unit").type)))
    check(fails(bad_unit, "kz_halves", kz_ids=KZ_IDS), "неверная единица половины → провал")
    swap = d / "swap.parquet"
    emb = es.emb_matrix(pio.read_table(store).column("emb"), DIM).copy()
    emb[25] = emb[0]
    rewrite_store(store, swap, lambda t: t.set_column(t.schema.get_field_index("emb"), "emb", es.emb_array(emb.astype(np.float32), DIM)))
    check(fails(swap, "kz_fresh_vs_store", kz_ids=KZ_IDS), "чужой вектор половины → провал контроля заново")
    no_machine = d / "no_machine.parquet"
    set_meta(store, no_machine, machine=None)
    check(fails(no_machine, "machine", kz_ids=KZ_IDS), "машина не записана → провал")


def e14_kz_consumer() -> None:
    print("\n[E14] kz-половины: потребитель CV (sentiment_run.e5_inputs)")
    import sentiment_run as sr
    d = case_dir("e14")
    v5, store, df = kz_setup(d)
    rows = [{"doc_id_v3": i, "half": h, "unit_id": f"{i}#{h}"} for i in KZ_IDS for h in ("kz", "ru")]
    rows.append({"doc_id_v3": "tg_000", "half": "", "unit_id": "tg_000"})
    units = pd.DataFrame(rows)
    inputs = sr.e5_inputs(units, store, MACHINE)
    x = inputs(units)
    want = fake_encode([KZ, RU, KZ, RU, unit_text(0)])
    check(x.shape == (5, DIM) and np.allclose(x, want, atol=1e-3), "обе половины и обычный документ находятся, векторы верны")
    check(raises(sr.e5_inputs, units, store, {**MACHINE, "os": "Windows"}) is not None, "другая машина → отказ")
    plain = d / "plain.parquet"
    es = _es()
    es.assemble(v5, d / "parts", plain, identity=IDENT, config=config(), machine=MACHINE)
    check("kz-половины" in str(raises(sr.e5_inputs, units, plain, MACHINE)), "отрицательный контроль: без половин e5_inputs отказывает")


def e15_kz_commands() -> None:
    print("\n[E15] kz-половины: команды и реальные метки")
    es = _es()
    d = case_dir("e15")
    v5, store, df = kz_setup(d)
    seen = {}
    cfg = config()
    real_assemble, real_verify = es.assemble, es.verify

    def spy_assemble(*a, **k):
        seen["assemble"] = k
        return real_assemble(*a, **k)

    def spy_verify(*a, **k):
        seen["verify"] = k
        return real_verify(*a, **k)
    with mock.patch.object(es, "labelled_kz_ids", lambda: KZ_IDS), mock.patch.object(es, "assemble", spy_assemble), \
            mock.patch.object(es, "verify", spy_verify), mock.patch.object(es.rv, "run_identity", lambda *a, **k: IDENT), \
            mock.patch.object(es, "store_config", lambda dim=None: cfg), mock.patch.object(es, "store_machine", lambda: MACHINE), \
            mock.patch.object(es.rs, "load_model", lambda *a, **k: fake_model()), mock.patch.object(es, "_loaded_code", lambda smoke: {}):
        es.assemble_command(v5, d / "parts", d / "c.parquet", d / "s.json", False)
        es.verify_command(v5, d / "c.parquet", d / "scored.parquet", d, 0, d / "v.json", False)
    check(seen["assemble"].get("kz_ids") == KZ_IDS and seen["assemble"].get("machine") == MACHINE, "assemble_command: половины и машина переданы")
    check(seen["verify"].get("kz_ids") == KZ_IDS, "verify_command: половины переданы")
    if ud.requires("v5", "tests/test_embed_store.py", "E15 реальные метки", check):
        ids = es.labelled_kz_ids()
        check(len(ids) == 43 and ids == sorted(ids) and len(set(ids)) == 43, f"размеченных kz-половин 43 (литерал записи G): {len(ids)}")
        lang = pio.read_table(ud.resolve(ud.UNTRACKED["v5"]), columns=["doc_id", "language"], filters=[("doc_id", "in", ids)]).to_pandas()
        check(len(lang) == 43 and set(lang["language"]) == {"parallel"}, "все 43 в v5 и все parallel")
    check(es.store_machine().keys() == {"os", "machine", "processor"}, "машина хранилища: те же ключи, что у e5_inputs")


def d1_empty() -> None:
    print("\n[D1] Пустой v5")
    es = _es()
    d = case_dir("d1")
    err = raises(build, d, 0)
    store = d / "store.parquet"
    check(err is None and store.exists() and pio.read_table(store).num_rows == 0
          and not list((d / "parts").glob("part_*")), f"0 строк, частей нет, не падение ({err})")
    if store.exists():
        write_scored(d / "scored.parquet", synth_v5(d / "v5.parquet", 0))
        s = es.verify(d / "v5.parquet", store, d / "scored.parquet", fake_model(), encode=fake_encode)
        check(s["all_ok"], f"verify пустого хранилища проходит {[c['name'] for c in s['checks'] if not c['ok']]}")


def d2_degenerate() -> None:
    print("\n[D2] Вырожденные входы")
    es = _es()
    base = {"actor_type": "mass", "language": "ru"}
    err = raises(es.doc_units, pd.DataFrame([{**base, "doc_id": "a", "text": "ок"}, {**base, "doc_id": "b", "text": None}]))
    check(err is not None and "'b'" in err, f"текст None → ValueError с doc_id ({err})")
    err = raises(es.doc_units, pd.DataFrame([{**base, "doc_id": "p", "language": "parallel", "text": KZ}]))
    check(err is not None and "p" in err, f"parallel без русской половины → ValueError ({err})")
    check(es.doc_units(pd.DataFrame(columns=["doc_id", "language", "text"])) == ([], []), "пустой батч → пусто")
    d = case_dir("d2")
    err = raises(build, d, 1)
    check(err is None and es.load_store(d / "store.parquet")[0] == ["tg_000"], f"одна строка — сквозной прогон ({err})")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="embed_store_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Хранилище эмбеддингов v5: батчи, возобновление, сборка, проверка")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _es()
        except ImportError as exc:
            check(False, f"embed_store импортируется ({exc})")
        else:
            e1_end_to_end()
            e2_resume()
            e3_assemble_guards()
            e4_reuse()
            e5_atomic()
            e6_verify()
            e7_fresh()
            e8_reproduce()
            e9_encode_command()
            e10_verify_defaults()
            e11_kz_encode()
            e12_kz_assemble()
            e13_kz_verify()
            e14_kz_consumer()
            e15_kz_commands()
            d1_empty()
            d2_degenerate()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_embed_store(tmp_path: Path) -> None:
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
