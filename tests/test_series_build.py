# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import parquet_io as pio  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "sentiment_series.py"
ALPHA = {"government": -0.0691, "blogger": -0.2978, "mass": 0.3297}   # 6649ac8
T_V1 = 0.1861023650264916
CHARITY = "благотвор|марафон|инклюзи|қайырымдылық|демеушілік|charity|samruk-kazyna trust"   # §11 п. 2
TEXTS = ("Благотворительный МАРАФОН", "бюджет и налоги", "ставка и инфляция", "Samruk-Kazyna Trust", "цены", "курс тенге")
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def load_module(src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(MODULE)
    sys.modules[name] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except Exception:  # noqa: BLE001
        return True
    return False


def corpus(per: int = 3, seed: int = 4) -> pd.DataFrame:
    """v5: каждый слой каждый день окна, per документов; комментарии под постами каналов корпуса."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-12-01", "2026-08-31", freq="D").strftime("%Y-%m-%d")
    rows = []
    for d in days:
        for layer, chans, src in (("government", ["@aqorda_resmi", "@tv24kz_rus"], "telegram_post"),
                                  ("blogger", ["@blog_a"], "telegram_post"), ("mass", ["@blog_a", "@aqorda_resmi"], "telegram_comment")):
            for k in range(per):
                rows.append({"doc_id": f"{layer[0]}{d}_{k}", "actor_type": layer, "local_day": d,
                             "language": ["ru", "kz", "parallel", "mixed"][int(rng.integers(0, 4))],
                             "channel_or_portal": chans[k % len(chans)], "source": src, "text": TEXTS[k % len(TEXTS)]})
    return pd.DataFrame(rows)


def charity_of(v5: pd.DataFrame) -> np.ndarray:
    """Маркеры §11 п. 2 (Python re, без учёта регистра), только слой government - посчитано в тесте."""
    hit = v5["text"].fillna("").str.contains(CHARITY, case=False, regex=True)
    return ((v5["actor_type"] == "government") & hit).to_numpy()


def write_inputs(d: Path, v5: pd.DataFrame, *, seed: int = 5, sent_meta: dict | None = None) -> dict:
    import relevance_score as rs
    rng = np.random.default_rng(seed)
    n = len(v5)
    pio.to_parquet(v5, d / "v5.parquet")
    rel = pa.table({"doc_id": v5["doc_id"].tolist(), "actor_type": v5["actor_type"].tolist(),
                    "p_on_topic": pa.array(rng.uniform(0.01, 0.99, n).astype(np.float32), pa.float32())})
    md = {"stage": rs.STAGE, "calibration": rs.CALIBRATION_FLAG, "usage": rs.USAGE, "threshold_p_on_topic": T_V1}
    pio.write_table(rel.replace_schema_metadata({rs.METADATA_KEY: json.dumps(md).encode()}), d / "v1.parquet")
    p = rng.dirichlet([1, 1, 1], n)
    sc = pa.table({"doc_id": v5["doc_id"].tolist(), "actor_type": v5["actor_type"].tolist(),
                   "p_neg": p[:, 0], "p_neu": p[:, 1], "p_pos": p[:, 2], "S": p[:, 2] - p[:, 0]})
    meta = sent_meta if sent_meta is not None else {"stage": "final", "model": "tfidf_lr", "oof_commit": "c" * 40}
    pio.write_table(sc.replace_schema_metadata({b"sentiment_final": json.dumps(meta).encode()}), d / "scores.parquet")
    com = v5[v5["source"] == "telegram_comment"]
    pio.to_parquet(pd.DataFrame({"doc_id": com["doc_id"].to_numpy(), "coordinated": (np.arange(len(com)) % 9 == 0)}), d / "flags.parquet")
    return dict(relevance=d / "v1.parquet", scores=d / "scores.parquet", coordinated=d / "flags.parquet", v5_path=d / "v5.parquet")


def docs_of(d: Path) -> pd.DataFrame:
    v5 = pio.read_parquet(d / "v5.parquet")
    rel = pio.read_parquet(d / "v1.parquet")
    s = pio.read_parquet(d / "scores.parquet")
    fl = pio.read_parquet(d / "flags.parquet").set_index("doc_id")["coordinated"]
    return v5.assign(p_on_topic=rel["p_on_topic"].astype(float).to_numpy(), S=s["S"].to_numpy(),
                     coordinated=v5["doc_id"].map(fl).fillna(False).astype(bool).to_numpy(),
                     charity=charity_of(v5)).drop(columns="text")


def g_build(m, chk) -> None:
    v5 = corpus()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        kw = write_inputs(d, v5)
        out = d / "series"
        s = m.build_command(out_dir=out, **kw)
        ref = m.build_all(docs_of(d), m.relevance_meta(kw["relevance"]), threshold=T_V1)
        same = True
        for name, frame in ref.items():
            got = pio.read_parquet(out / f"{name.replace(':', '_')}.parquet")
            want = frame.reset_index(names="period").assign(period=lambda f: f["period"].astype(str))
            same &= got.equals(want)
        chk(same and set(s["variants"]) == set(ref), f"файл каждого варианта = build_all на тех же документах ({len(ref)} вариантов)")
        chk({"main", "deconvolution", "no_coordinated", "hard_threshold"} <= set(s["variants"])
            and all(len(v["sha256"]) == 64 for v in s["variants"].values()), "варианты с SHA-256 файлов")
        summ = json.loads((out / "series_summary.json").read_text(encoding="utf-8"))
        chk(summ["inputs"]["relevance"]["threshold"] == T_V1 and summ["inputs"]["relevance"]["metadata_key"] == "relevance_v1"
            and summ["inputs"]["sentiment"]["model"] == "tfidf_lr" and summ["inputs"]["coordinated"]["flagged"] > 0
            and all(len(summ["inputs"][k]["sha256"]) == 64 for k in ("v5", "relevance", "sentiment", "coordinated")),
            "сводка: SHA-256 входов, ключ и порог v1, модель тональности, число флагов")
        chk(summ["sanity"]["rows_in"] == len(v5) and summ["sanity"]["null_S"] == 0 and summ["sanity"]["null_p"] == 0
            and summ["sanity"]["variants"]["main"]["periods"] == 274, "счётчики: строки, пустые, 274 суток")
        chk(0 < summ["sanity"]["charity_posts"] == int(charity_of(v5).sum()) and "no_charity" in s["variants"],
            f"посты благотворительности и CSR — маркеры §11 п. 2 в тексте, только government ({summ['sanity'].get('charity_posts')})")
        dg = summ.get("deconvolution_diagnostics", {})
        dec = {k for k in ref if k == "deconvolution" or k.startswith("deconvolution:")}
        chk(set(dg) == dec and len(dec) == 10 and {"deconvolution:floor", "deconvolution:equal_weights", "deconvolution:channel_fe"} <= dec and all(isinstance(v["degenerate"], bool) and isinstance(v["testable"], bool)
                                                     for v in dg.values()),
            f"сводка: вырожденность и определённость теста у каждого ряда деконволюции ({sorted(dg)})")


def g_refusals(m, chk) -> None:
    v5 = corpus(per=2)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for what, meta in (("без стадии final", {"stage": "cv", "model": "x"}),):
            kw = write_inputs(d, v5, sent_meta=meta)
            chk(raises(m.build_command, out_dir=d / "o1", **kw), f"оценки тональности {what} — отказ")
        kw = write_inputs(d, v5)
        t = pio.read_table(kw["scores"])
        pio.write_table(t.replace_schema_metadata({}), d / "nometa.parquet")
        chk(raises(m.build_command, out_dir=d / "o2", **{**kw, "scores": d / "nometa.parquet"}), "оценки без метаданных sentiment_final — отказ")
        rel = pio.read_table(kw["relevance"])
        pio.write_table(rel.replace_schema_metadata({b"relevance_v0": json.dumps({"calibration": "v0_single_map_platt"}).encode()}),
                       d / "v0.parquet")
        chk(raises(m.build_command, out_dir=d / "o3", **{**kw, "relevance": d / "v0.parquet"}), "релевантность v0 — отказ")
        s = pio.read_table(kw["scores"])
        meta = s.schema.metadata
        for what, tab in (("нет документа", s.slice(1)), ("лишний документ", pa.concat_tables([s, s.slice(0, 1).set_column(
                0, "doc_id", pa.array(["zz"]))])), ("дубль", pa.concat_tables([s, s.slice(0, 1)]))):
            pio.write_table(tab.replace_schema_metadata(meta), d / "bad.parquet")
            chk(raises(m.build_command, out_dir=d / "o4", **{**kw, "scores": d / "bad.parquet"}), f"оценки: {what} — отказ")
        fl = pio.read_parquet(kw["coordinated"])
        post = v5[v5["source"] == "telegram_post"]["doc_id"].iloc[0]
        for what, f in (("нет комментария", fl.iloc[1:]), ("флаг у поста", pd.concat([fl, pd.DataFrame({"doc_id": [post], "coordinated": [False]})]))):
            pio.to_parquet(f, d / "badfl.parquet")
            chk(raises(m.build_command, out_dir=d / "o5", **{**kw, "coordinated": d / "badfl.parquet"}),
                f"флаг coordinated: {what} — отказ")


def g_alpha(m, chk) -> None:
    v5 = corpus(per=2)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        kw = write_inputs(d, v5)
        meta = m.alpha_command(src=kw["relevance"], out=d / "alpha.parquet")
        chk(m.ALPHA_FIXED == ALPHA and meta["alpha"] == ALPHA and meta["calibration"] == m.ALPHA_CALIBRATION,
            "файл α: α = 6649ac8 (government −0.0691, blogger −0.2978, mass +0.3297)")
        s = m.build_command(out_dir=d / "sa", **{**kw, "relevance": d / "alpha.parquet"})
        summ = json.loads((d / "sa" / "series_summary.json").read_text(encoding="utf-8"))
        chk(summ["inputs"]["relevance"]["threshold"] == meta["threshold_p_on_topic_by_layer"]
            and summ["inputs"]["relevance"]["metadata_key"] == "relevance_v1_alpha" and "deconvolution" in s["variants"],
            "build на α: пороги по слоям из метаданных α, ключ relevance_v1_alpha")


CH_OVERRIDE: types.ModuleType | None = None   # мутант sentiment_chain.py для g_chain


def g_chain(m, chk) -> None:
    import sentiment_chain
    ch = CH_OVERRIDE or sentiment_chain
    v5 = corpus(per=6)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        kw = write_inputs(d, v5)
        m.build_command(out_dir=d / "series", **kw)
        s = ch.run(d / "series", d / "chain.json")
        chk(s["deconvolution"]["n_rows"] == 267 and s["inputs"]["deconvolution"]["file"] == "deconvolution.parquet",
            "тест цепочки читает собранный каталог: deconvolution.parquet, 267 строк")
        chk("variants" not in s, "без --variants — только решения и основной ряд (каталог α — как записано)")
        bad = d / "series" / "deconvolution_no_coordinated.parquet"
        f = pio.read_parquet(bad)
        f.loc[5, "S_mass"] = np.nan
        pio.to_parquet(f, bad)
        v = ch.run(d / "series", d / "chain_v.json", variants=True)
        summ = json.loads((d / "series" / "series_summary.json").read_text(encoding="utf-8"))
        names = {k for k in summ["variants"] if k.startswith("deconvolution:")} | {"hard_threshold"}
        vv = v.get("variants", {})
        chk(set(vv) == names, f"--variants: каждый deconvolution:<вариант> и hard_threshold ({sorted(vv)})")
        ok = vv.get("deconvolution:no_charity", {})
        want = ch.run_chain(ch.read_series(d / "series" / "deconvolution_no_charity.parquet"), boot=True)
        same_res = (json.dumps({k: ok.get(k) for k in want}, sort_keys=True, default=str)
                    == json.dumps(want, sort_keys=True, default=str))
        chk(ok.get("defined") and ok.get("series") == "deconvolution" and same_res
            and ok.get("degenerate") == summ["deconvolution_diagnostics"]["deconvolution:no_charity"]["degenerate"],
            "вариант деконволюции: те же настройки, что у решения (с CBB), флаг вырожденности из сводки")
        nc = vv.get("deconvolution:no_coordinated", {})
        chk(nc.get("defined") is False and "NaN" in str(nc.get("reason")) and "chain" not in nc,
            "ряд с пустым значением — тест не определён, причина указана, решений нет")
        ht = vv.get("hard_threshold", {})
        chk(ht.get("series") == "threshold" and ht.get("size") == ch.THRESHOLD_SIZE and "not size-controlled" in ch.THRESHOLD_SIZE,
            "hard_threshold — только описательно: сетка его не моделировала, размер не контролируется")
        (d / "series" / "series_summary.json").unlink()
        chk(raises(ch.run, d / "series", d / "chain_x.json", variants=True), "--variants без series_summary.json — отказ")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("посты помечены", "coordinated=ids.map(fl).fillna(False)", "coordinated=ids.map(fl).fillna(True)", g_build),
    ("флаг не сверяется с комментариями", "    if set(fl.index) != set(ids[comments]):\n", "    if False:\n", g_refusals),
    ("порог v1 у α", 'meta["threshold_p_on_topic_by_layer"] if is_alpha(meta)', 'meta["threshold_p_on_topic"] if is_alpha(meta)',
     g_alpha),
    ("стадия оценок не сверяется", '    if meta.get("stage") != "final":\n        raise ValueError(f"{Path(path).name}: оценки',
     '    if False:\n        raise ValueError(f"{Path(path).name}: оценки', g_refusals),
]
CHAIN_MODULE = PROJECT_ROOT / "scripts" / "sentiment_chain.py"
CHAIN_MUTANTS = [  # мутанты sentiment_chain.py (варианты), группа g_chain
    ("варианты без CBB", '"deconvolution", True, SUBSET_SIZE', '"deconvolution", False, SUBSET_SIZE'),
    ("пустые значения не проверяются", "    if any(bad.values()):\n", "    if False:\n"),
    ("вырожденность не из сводки", 'diag[name]["degenerate"]', 'not diag[name]["degenerate"]'),
]


def main() -> None:
    print("sentiment_series build: сборка рядов из файлов оценок")
    for title, g in (("S1 build", g_build), ("S2 отказы", g_refusals), ("S3 α", g_alpha), ("S4 тест цепочки", g_chain)):
        print(f"\n[{title}]")
        g(load_module(MODULE.read_text(encoding="utf-8"), "sentiment_series_under_test"), check)
    print("\n[N мутанты модуля]")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, group in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        mm = load_module(src.replace(anchor, repl), "sentiment_series_mutant")
        got: list[bool] = []
        try:
            group(mm, lambda ok, label: got.append(bool(ok)))
            caught = not all(got)
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        check(caught, f"мутант «{name}» пойман")
    global CH_OVERRIDE
    csrc = CHAIN_MODULE.read_text(encoding="utf-8")
    for name, anchor, repl in CHAIN_MUTANTS:
        if csrc.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {csrc.count(anchor)} раз, нужен 1")
            continue
        cm = types.ModuleType("sentiment_chain_mutant")
        cm.__file__ = str(CHAIN_MODULE)
        sys.modules[cm.__name__] = cm
        exec(compile(csrc.replace(anchor, repl), str(CHAIN_MODULE), "exec"), cm.__dict__)
        got = []
        try:
            CH_OVERRIDE = cm
            g_chain(load_module(src, "sentiment_series_under_test"), lambda ok, label: got.append(bool(ok)))
            caught = not all(got)
        except Exception:  # noqa: BLE001
            caught = True
        finally:
            CH_OVERRIDE = None
        check(caught, f"мутант sentiment_chain «{name}» пойман")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_series_build() -> None:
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
