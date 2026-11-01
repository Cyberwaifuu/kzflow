# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FAILURES: list[str] = []
OUT_DIR: Path | None = None
LINE = "outputs written and verified"

COMMON = textwrap.dedent("""\
    import json, os, signal, sys
    from pathlib import Path
    from unittest import mock
    root = Path(sys.argv[1]); sys.path[:0] = [str(root / "scripts"), str(root / "tests")]
    d = Path(sys.argv[2]); kill_after = int(sys.argv[3])
    import numpy as np, pandas as pd, pyarrow as pa
    import parquet_io as pio
    import relevance_v0 as rv
    IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}
    def die():
        sys.stdout.flush()
        os.kill(os.getpid(), signal.SIGKILL)
""")

CV_DRIVER = COMMON + textwrap.dedent("""\
    import sentiment_run as sr, sentiment_cv as sc
    import test_sentiment_run as t
    units, docs = sr.on_topic_units(t.synth_joined())
    docs = docs.reset_index(drop=True)
    data = (units, docs, sc.sentiment_folds(docs), None, {"labels_manifest_sha256": "L" * 64, "v5_rows": 0})
    fits = []
    make = sc.make_tfidf_lr
    def counted(*a, **k):
        fits.append(1)
        return make(*a, **k)
    sc.make_tfidf_lr = counted
    put = sr.FoldParts.put
    done = []
    def put2(self, f, ids, rec):
        put(self, f, ids, rec)
        done.append(f)
        if len(done) == kill_after:
            die()
    sr.FoldParts.put = put2
    rv.run_identity = lambda *a, **k: IDENT
    s = sr.cv_command("tfidf_lr", device="cpu", threads=1, e5_store=d / "none", out_dir=d / "oof", parts_dir=d / "parts",
                      smoke={"k": 1}, data=data)
    print(json.dumps({"reused": s["folds_reused"], "fits": len(fits), "oof": s["oof"]}), flush=True)
    if kill_after == 0:
        die()
""")

SCORE_DRIVER = COMMON + textwrap.dedent("""\
    import sentiment_final as m, sentiment_cv as sc
    import test_sentiment_final as t
    docs, units = t.synth()
    b = m.lr_builder(lambda units: (lambda u: u["text"].tolist()), sc.make_tfidf_lr)
    rv.fa.split_parallel = t.split2
    kw = t.setup_final(m, d, docs, units)
    if not (kw["final_dir"] / "tfidf_lr" / "final.json").is_file():
        m.final_command("tfidf_lr", builder=b, **kw)
    if not (d / "v5.parquet").is_file():
        pio.to_parquet(t.v5_frame(), d / "v5.parquet")
    write = m.write_part
    done = []
    def write2(path, part, key):
        write(path, part, key)
        done.append(path)
        if len(done) == kill_after:
            die()
    m.write_part = write2
    s = m.score_command("tfidf_lr", out=d / "scores.parquet", final_dir=kw["final_dir"], parts_dir=d / "parts",
                        v5_path=d / "v5.parquet", builder=b, identity=t.IDENT, env=kw["env"], changed=[], chunk=6)
    print(json.dumps(s["chunks"]), flush=True)
    if kill_after == 0:
        die()
""")

STORE_DRIVER = COMMON + textwrap.dedent("""\
    import embed_store as es
    import test_embed_store as t
    if not (d / "v5.parquet").is_file():
        t.synth_v5(d / "v5.parquet")
    write = es.write_part
    done = []
    def write2(*a, **k):
        write(*a, **k)
        done.append(1)
        if len(done) == kill_after:
            die()
    es.write_part = write2
    s = es.encode_batches(d / "v5.parquet", t.fake_encode, d / "parts", batch_docs=7, identity=t.IDENT,
                          v5_sha=es.rs.file_sha256(d / "v5.parquet"), config=t.config())
    print(json.dumps(s, default=str), flush=True)
    if kill_after == 0:
        die()
""")

SERIES_DRIVER = COMMON + textwrap.dedent("""\
    import sentiment_series as ss
    import test_sentiment_series as t
    if not (d / "v5.parquet").is_file():
        base = t.synth(n=1500)
        base["source"] = ["telegram_comment" if i % 2 else "telegram_post" for i in range(len(base))]
        base["text"] = "текст"
        pio.to_parquet(base[list(ss.V5_COLS)], d / "v5.parquet")
        rel = pa.table({"doc_id": base["doc_id"].tolist(), "p_on_topic": base["p_on_topic"].tolist()})
        meta = {**t.FINAL, "threshold_p_on_topic": 0.3}
        pio.write_table(rel.replace_schema_metadata({b"relevance_final": json.dumps(meta).encode()}), d / "rel.parquet")
        sc = pa.table({"doc_id": base["doc_id"].tolist(), "S": base["S"].tolist()})
        pio.write_table(sc.replace_schema_metadata({ss.SENTIMENT_KEY: json.dumps({"stage": "final"}).encode()}), d / "s.parquet")
        com = base[base["source"] == "telegram_comment"]
        pio.to_parquet(com[["doc_id", "coordinated"]], d / "c.parquet")
    rv.run_identity = lambda *a, **k: IDENT
    ss.news_channels = lambda: {"@media_b"}
    s = ss.build_command(relevance=d / "rel.parquet", scores=d / "s.parquet", coordinated=d / "c.parquet",
                         out_dir=d / "series", v5_path=d / "v5.parquet")
    print(json.dumps({k: v["sha256"] for k, v in s["variants"].items()}), flush=True)
    if kill_after == 0:
        die()
""")


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def drive(driver: str, d: Path, kill_after: int) -> tuple[int, str, str]:
    script = d / "driver.py"
    script.write_text(driver, encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    run = subprocess.run([sys.executable, str(script), str(PROJECT_ROOT), str(d), str(kill_after)], capture_output=True,
                         text=True, encoding="utf-8", errors="replace", env=env, cwd=PROJECT_ROOT, timeout=300)
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith(("{", "["))]
    return run.returncode, lines[-1] if lines else "", run.stderr[-400:]


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def k1_cv() -> None:
    print("\n[K1] CV: снят после двух фолдов и после всех выходов")
    ref = case_dir("k1_ref")
    code, out, err = drive(CV_DRIVER, ref, -1)
    check(code == 0 and json.loads(out)["reused"] == 0, f"контрольный прогон без снятия ({code}) {err}")
    want = json.loads(Path(json.loads(out)["oof"]).read_text(encoding="utf-8"))
    fits_full = json.loads(out)["fits"]
    d = case_dir("k1")
    code, _, err = drive(CV_DRIVER, d, 2)
    check(code == -signal.SIGKILL and len(list((d / "parts").glob("*.json"))) == 2, f"снят SIGKILL после двух фолдов: код {code}")
    (d / "parts" / "tfidf_lr_fold4.json.tmp").write_text("{обрыв", encoding="utf-8")
    code, out, err = drive(CV_DRIVER, d, 0)
    res = json.loads(out)
    check(code == -signal.SIGKILL and res["reused"] == 2 and 0 < res["fits"] < fits_full,
          f"продолжение: 2 фолда из частей, подгонок {res['fits']} < {fits_full}; мусорный .tmp не мешает ({err})")
    got = json.loads(Path(res["oof"]).read_text(encoding="utf-8"))
    check(got["p"] == want["p"] and got["p_dec"] == want["p_dec"], "OOF после продолжения = OOF без снятия (побитово)")
    code, out, err = drive(CV_DRIVER, d, -1)
    res = json.loads(out)
    again = json.loads(Path(res["oof"]).read_text(encoding="utf-8"))
    check(code == 0 and res["reused"] == 5 and res["fits"] == 0 and again["p"] == want["p"],
          f"после снятия с записанными выходами: 5 фолдов из частей, подгонок {res['fits']}, те же p")
    part = d / "parts" / "tfidf_lr_fold0.json"
    part.unlink()
    code, out, _ = drive(CV_DRIVER, d, -1)
    check(json.loads(out)["reused"] == 4, "отрицательный контроль: без части фолд считается заново")


def k2_score() -> None:
    print("\n[K2] Скоринг: снят в середине и после всех выходов")
    ref = case_dir("k2_ref")
    code, out, err = drive(SCORE_DRIVER, ref, -1)
    check(code == 0 and json.loads(out)["computed"] == json.loads(out)["total"], f"контрольный прогон ({code}) {err}")
    total = json.loads(out)["total"]
    d = case_dir("k2")
    code, _, err = drive(SCORE_DRIVER, d, 3)
    check(code == -signal.SIGKILL and len(list((d / "parts").glob("*.parquet"))) == 3 and not (d / "scores.parquet").exists(),
          f"снят после трёх частей: код {code}, файла оценок нет {err}")
    (d / "parts" / "x.parquet.tmp").write_bytes(b"half")
    code, out, err = drive(SCORE_DRIVER, d, 0)
    check(code == -signal.SIGKILL and json.loads(out) == {"total": total, "reused": 3, "computed": total - 3},
          f"продолжение: 3 части из файлов ({out}) {err}")
    first = sha(d / "scores.parquet")
    check(first == sha(ref / "scores.parquet") or _same_scores(d, ref), "оценки после продолжения = оценки без снятия")
    code, out, err = drive(SCORE_DRIVER, d, -1)
    check(code == 0 and json.loads(out) == {"total": total, "reused": total, "computed": 0} and sha(d / "scores.parquet") == first,
          "после снятия с записанными выходами: все части из файлов, файл оценок побайтно тот же")


def _same_scores(a: Path, b: Path) -> bool:
    import parquet_io as pio
    return pio.read_parquet(a / "scores.parquet").equals(pio.read_parquet(b / "scores.parquet"))


def k3_store() -> None:
    print("\n[K3] Хранилище e5: снято после части")
    d = case_dir("k3")
    code, _, err = drive(STORE_DRIVER, d, 2)
    check(code == -signal.SIGKILL, f"снято после двух частей: код {code} {err}")
    code, out, err = drive(STORE_DRIVER, d, 0)
    res = json.loads(out)
    check(code == -signal.SIGKILL and res["reused"] == 2 and res["computed"] > 0, f"продолжение: 2 части из файлов ({out}) {err}")
    before = {p.name: sha(p) for p in (d / "parts").glob("*.parquet")}
    code, out, _ = drive(STORE_DRIVER, d, -1)
    check(code == 0 and json.loads(out)["computed"] == 0 and before == {p.name: sha(p) for p in (d / "parts").glob("*.parquet")},
          "после снятия с записанными выходами: ничего не считается, части побайтно те же")


def k4_series() -> None:
    print("\n[K4] Ряды: частей нет, пересборка заново, выходы те же")
    d = case_dir("k4")
    code, out, err = drive(SERIES_DRIVER, d, 0)
    check(code == -signal.SIGKILL and bool(out), f"снят после записи: код {code} {err}")
    first = json.loads(out)
    files = {p.name: sha(p) for p in (d / "series").glob("*.parquet")}
    check(len(files) == len(first) and set(files.values()) == set(first.values()), "записанные файлы целы: SHA-256 = записанным в сводке")
    check(not list((d / "series").glob("*.tmp")), "нет временных файлов")
    code, out, err = drive(SERIES_DRIVER, d, -1)
    check(code == 0 and json.loads(out) == first and files == {p.name: sha(p) for p in (d / "series").glob("*.parquet")},
          f"пересборка заново: побайтно те же файлы {err}")


def l1_lines() -> None:
    print("\n[L1, L2] Финальная строка этапа")
    import stage_done as sd
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sd.verified("cv x", [])
    check(buf.getvalue() == f"cv x {LINE}\n", f"строка: {buf.getvalue()!r}")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        raised = False
        try:
            sd.verified("cv x", ["нет файла"])
        except RuntimeError as exc:
            raised = "нет файла" in str(exc)
    check(raised and LINE not in buf.getvalue(), "есть проблема → отказ с причиной, строки нет")
    d = case_dir("l1")
    import sentiment_run as sr
    oof = d / "oof.json"
    oof.write_text(json.dumps({"p": [[0.5, 0.25, 0.25]], "p_dec": [[0.5, 0.25, 0.25]], "doc_ids": ["a"]}), encoding="utf-8")
    good = {"model": "tfidf_lr", "oof": str(oof), "folds": 5, "folds_reused": 0, "oof_nan": 0, "oof_rows": 1}

    def run_main(fn) -> tuple[str, str | None]:
        from loguru import logger
        before = set(logger._core.handlers)    # приватный API loguru 0.7.x, как в conftest: main() команды ставит свой sink
        out = io.StringIO()
        err = None
        with contextlib.redirect_stdout(out):
            try:
                fn()
            except (RuntimeError, ValueError) as exc:
                err = str(exc)
            finally:
                for hid in set(logger._core.handlers) - before:
                    logger.remove(hid)
        return out.getvalue(), err
    argv = ["cv", "--model", "tfidf_lr", "--device", "cpu"]
    with mock.patch.object(sr.im, "require", lambda *_: None):
        with mock.patch.object(sr, "cv_command", lambda *a, **k: good):
            out, err = run_main(lambda: sr.main(argv))
        check(out.rstrip().endswith(f"cv tfidf_lr {LINE}") and err is None, f"sentiment_run cv: строка последней ({out!r})")
        with mock.patch.object(sr, "cv_command", lambda *a, **k: {**good, "oof_nan": 3}):
            out, err = run_main(lambda: sr.main(argv))
        check(LINE not in out and err is not None, "cv: NaN в OOF → строки нет")
        with mock.patch.object(sr, "cv_command", lambda *a, **k: {**good, "oof": str(d / "нет.json")}):
            out, err = run_main(lambda: sr.main(argv))
        check(LINE not in out and err is not None, "cv: нет файла OOF → строки нет")
        with mock.patch.object(sr, "cv_command", lambda *a, **k: {**good, "oof_rows": 2}):
            out, err = run_main(lambda: sr.main(argv))
        check(LINE not in out and err is not None, "cv: строк в OOF ≠ сводке → строки нет")
    import sentiment_final as m
    import parquet_io as pio
    import pandas as pd
    fd = d / "final"
    fd.mkdir()
    (fd / "w.bin").write_bytes(b"w")
    rec = {"files": {"w.bin": hashlib.sha256(b"w").hexdigest()}}
    (fd / "final.json").write_text(json.dumps(rec), encoding="utf-8")
    good_f = {"model": "tfidf_lr", "final": str(fd / "final.json"), "docs": 1, "temperature": 1.0, "seconds": 1}
    with mock.patch.object(m.im, "require", lambda *_: None), mock.patch.object(m, "final_command", lambda *a, **k: good_f):
        out, err = run_main(lambda: m.main(["final", "--model", "tfidf_lr"]))
        check(out.rstrip().endswith(f"final tfidf_lr {LINE}"), f"sentiment_final final: строка ({err})")
        (fd / "w.bin").write_bytes(b"x")
        out, err = run_main(lambda: m.main(["final", "--model", "tfidf_lr"]))
        check(LINE not in out and err is not None, "final: файл модели изменён → строки нет")
    sf = d / "scores.parquet"
    pio.to_parquet(pd.DataFrame({"doc_id": ["a"], "S": [0.5]}), sf)
    (d / "scores_summary.json").write_text("{}", encoding="utf-8")
    good_s = {"out": str(sf), "chunks": {"total": 1}, "sanity": {"rows_in": 1, "rows_out": 1, "null_S": 0}}
    with mock.patch.object(m.im, "require", lambda *_: None):
        with mock.patch.object(m, "score_command", lambda *a, **k: good_s):
            out, err = run_main(lambda: m.main(["score", "--model", "tfidf_lr"]))
        check(out.rstrip().endswith(f"score tfidf_lr {LINE}"), f"sentiment_final score: строка ({err})")
        with mock.patch.object(m, "score_command", lambda *a, **k: {**good_s, "sanity": {"rows_in": 2, "rows_out": 1, "null_S": 0}}):
            out, err = run_main(lambda: m.main(["score", "--model", "tfidf_lr"]))
        check(LINE not in out and err is not None, "score: строк меньше, чем в v5 → строки нет")
    import sentiment_series as ss
    sdir = d / "series"
    sdir.mkdir()
    (sdir / "a.parquet").write_bytes(b"a")
    good_b = {"variants": {"a": {"file": "a.parquet", "sha256": hashlib.sha256(b"a").hexdigest()}}, "sanity": {"rows_in": 1}}
    with mock.patch.object(ss.im, "require", lambda *_: None):
        with mock.patch.object(ss, "build_command", lambda **k: good_b):
            out, err = run_main(lambda: ss.main(["build", "--out-dir", str(sdir)]))
        check(out.rstrip().endswith(f"series build {LINE}"), f"sentiment_series build: строка ({err})")
        (sdir / "a.parquet").write_bytes(b"b")
        with mock.patch.object(ss, "build_command", lambda **k: good_b):
            out, err = run_main(lambda: ss.main(["build", "--out-dir", str(sdir)]))
        check(LINE not in out and err is not None, "series: файл ряда изменён → строки нет")
    import sentiment_chain as ch
    cout = d / "chain.json"
    res = {ch.DECISION: {"chain": True, "p_chain": 0.1, "P1": 1, "P2": 1, "D": 1, "n_rows": 1}}
    def fake_run(series_dir, out, **k):
        out.write_text(json.dumps(res), encoding="utf-8")
        return res
    with mock.patch.object(ch.im, "require", lambda *_: None), mock.patch.object(ch, "run", fake_run):
        out, err = run_main(lambda: ch.main(["--series-dir", str(sdir), "--out", str(cout)]))
    check(out.rstrip().endswith(f"chain {LINE}"), f"sentiment_chain: строка ({err})")
    with mock.patch.object(ch.im, "require", lambda *_: None), mock.patch.object(ch, "run", lambda series_dir, out, **k: res):
        cout.unlink()
        out, err = run_main(lambda: ch.main(["--series-dir", str(sdir), "--out", str(cout)]))
    check(LINE not in out and err is not None, "chain: нет сводки → строки нет")
    import embed_store as es
    summ = d / "s.json"
    summ.write_text("{}", encoding="utf-8")
    enc_ok = {"stats": {"parts": 2, "computed": 2, "reused": 0, "docs": 3}, "input_rows": 3}
    with mock.patch.object(es, "encode_command", lambda *a, **k: enc_ok):
        out, err = run_main(lambda: es.main(["encode", "--summary", str(summ)]))
        check(out.rstrip().endswith(f"e5 encode {LINE}"), f"embed_store encode: строка ({err})")
    with mock.patch.object(es, "encode_command", lambda *a, **k: {**enc_ok, "input_rows": 4}):
        out, err = run_main(lambda: es.main(["encode", "--summary", str(summ)]))
    check(LINE not in out and err is not None, "encode: документов меньше, чем в v5 → строки нет")
    store = d / "store.parquet"
    pio.to_parquet(pd.DataFrame({"doc_id": ["a"]}), store)
    asm = {"out": str(store), "rows": 1, "size_mb": 0}
    with mock.patch.object(es, "assemble_command", lambda *a, **k: asm):
        out, err = run_main(lambda: es.main(["assemble", "--summary", str(summ)]))
    check(out.rstrip().endswith(f"e5 assemble {LINE}"), f"embed_store assemble: строка ({err})")
    with mock.patch.object(es, "assemble_command", lambda *a, **k: {**asm, "rows": 2}):
        out, err = run_main(lambda: es.main(["assemble", "--summary", str(summ)]))
    check(LINE not in out and err is not None, "assemble: строк в файле ≠ сводке → строки нет")
    with mock.patch.object(es, "verify_command", lambda *a, **k: {"all_ok": True, "checks": []}):
        out, err = run_main(lambda: es.main(["verify", "--summary", str(summ)]))
    check(out.rstrip().endswith(f"e5 verify {LINE}"), f"embed_store verify: строка ({err})")
    with mock.patch.object(es, "verify_command", lambda *a, **k: {"all_ok": False, "checks": []}):
        out, err = run_main(lambda: es.main(["verify", "--summary", str(summ)]))
    check(LINE not in out, "verify: есть провалы → строки нет")
    for name in ("relevance_score", "relevance_cv", "relevance_encoders", "relevance_bilstm", "relevance_v0"):
        src = (PROJECT_ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        check("stage_done" not in src and LINE not in src, f"{name}: скрипты relevance v1 без строки этапа")


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="stage_done_"))
        FAILURES.clear()
        print("=" * 78)
        print("Снятие процесса после записи выходов: продолжение и финальная строка")
        print("=" * 78)
        k1_cv()
        k2_score()
        k3_store()
        k4_series()
        try:
            import stage_done  # noqa: F401
        except ImportError as exc:
            check(False, f"stage_done импортируется ({exc})")
        else:
            l1_lines()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev


def test_stage_done(tmp_path: Path) -> None:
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
