# -*- coding: utf-8 -*-
from __future__ import annotations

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

import relevance_cv as rcv  # noqa: E402
from _relevance_synth import synth_units  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
HEAD_A = {"git_commit": "a" * 40, "git_dirty": False, "code_clean": True}
HEAD_B = {**HEAD_A, "git_commit": "b" * 40}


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


def _rs():
    import relevance_select as rs
    return rs


def synth_docs(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Документы: метка, группа, источник, вес Frame R (у recall), уверенность."""
    rng = np.random.default_rng(seed)
    src = np.where(np.arange(n) % 4 == 0, "recall", "gold")
    y = rng.random(n) < np.where(src == "recall", 0.3, 0.5)
    return pd.DataFrame({"doc_id_v3": [f"d{i:03d}" for i in range(n)], "on_topic": y, "label_source": src,
                         "group": [f"g{i}" for i in range(n)], "label_confidence": np.where(y, 3, 2),
                         "w_R": np.where(src == "recall", 10.0, np.nan)})


def cand(rs, label, pred, *, cost=1.0, kw="self", variant="mean", model="M1"):
    return rs.Candidate(label=label, model=model, encoder=None, long=None, kw=kw, variant=variant,
                        cost_hours=cost, pred=np.asarray(pred, dtype=bool), score=np.asarray(pred, dtype=float))


def with_fp(docs: pd.DataFrame, base: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Те же прогнозы плюс k ложных срабатываний на случайных off-topic."""
    rng = np.random.default_rng(seed)
    pred = base.copy()
    off = np.flatnonzero(~docs["on_topic"].to_numpy() & ~pred)
    pred[rng.choice(off, k, replace=False)] = True
    return pred


def s1_s2_rule() -> None:
    print("\n[S1–S2] Победитель по precision, выбор — самый дешёвый из неотличимых")
    rs = _rs()
    docs = synth_docs()
    y = docs["on_topic"].to_numpy()
    rng = np.random.default_rng(1)
    base = y & (rng.random(len(y)) < 0.92)  # полнота ~ 0.92, без ложных
    best = with_fp(docs, base, 10, 2)
    close = with_fp(docs, best, 2, 3)        # на 2 ложных больше - в пределах CI
    bad = with_fp(docs, best, 60, 4)         # явно хуже
    cands = [cand(rs, "best", best, cost=5.0), cand(rs, "close_cheap", close, cost=1.0),
             cand(rs, "bad_cheapest", bad, cost=0.1)]
    out = rs.select(cands, docs, B=300, seed=0)
    check(out["winner_by_precision"] == "best", f"победитель по precision: {out['winner_by_precision']}")
    check(set(out["indistinguishable"]) == {"close_cheap"}, f"неотличимые: {sorted(out['indistinguishable'])}")
    check(out["selected"] == "close_cheap", f"выбран самый дешёвый из пула: {out['selected']}")
    same = [cand(rs, "mean_2kw", best, cost=1.0, kw="self+parent", variant="mean"),
            cand(rs, "mean_0kw", best, cost=1.0, kw="none", variant="mean"),
            cand(rs, "ru_0kw", best, cost=1.0, kw="none", variant="ru")]
    check(rs.select(same, docs, B=100, seed=0)["selected"] == "ru_0kw",
          "равная стоимость → меньше ключевых признаков → ru раньше mean")


def s3_paired() -> None:
    print("\n[S3] Парный бутстрэп видит малую, но устойчивую разницу")
    rs = _rs()
    docs = synth_docs(n=600, seed=5)
    y = docs["on_topic"].to_numpy()
    base = y.copy()
    a = with_fp(docs, base, 30, 6)
    b = with_fp(docs, a, 12, 7)
    lo, hi = rs.paired_precision_diff(a, b, docs, B=400, seed=0)
    check(lo > 0, f"парный: CI разности precision [{lo:.4f}, {hi:.4f}] выше 0")

    def unpaired(pa, pb, d, *, B, seed):
        sa = rcv.bootstrap_stats(d, lambda idx: rcv.binary_metrics(y[idx], pa[idx])["precision_on"], B=B, seed=seed)
        sb = rcv.bootstrap_stats(d, lambda idx: rcv.binary_metrics(y[idx], pb[idx])["precision_on"], B=B,
                                 seed=seed + 1)
        diff = sa - sb
        return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))

    ulo, _ = unpaired(a, b, docs, B=400, seed=0)
    check(ulo <= 0, f"непарный бутстрэп разницы не видит (нижняя граница {ulo:.4f})")
    pair = [cand(rs, "a", a, cost=5.0), cand(rs, "b", b, cost=1.0)]
    check(rs.select(pair, docs, B=400, seed=0)["selected"] == "a", "парный: худшая дешёвая b не в пуле → a")
    with mock.patch.object(rs, "paired_precision_diff", unpaired):
        mutated = rs.select(pair, docs, B=400, seed=0)["selected"]
    check(mutated == "b", "отрицательный контроль: с непарным бутстрэпом отбор взял бы b — разница ловится")


def s4_guards() -> None:
    print("\n[S4] Стражи: k/K и доля ложных Frame R у близкого конкурента")
    rs = _rs()
    docs = synth_docs(n=400, seed=8)
    y = docs["on_topic"].to_numpy()
    rec = (docs["label_source"] == "recall").to_numpy()
    rng = np.random.default_rng(9)
    base = y & (rng.random(len(y)) < 0.95)
    sel = base & ~(rec & y)                   # дешёвая: не ловит ни одного on-topic из recall
    runner = base | (rec & y)                 # дороже, ловит все
    out = rs.select([cand(rs, "cheap", sel, cost=1.0), cand(rs, "runner", runner, cost=3.0)], docs, B=300, seed=0)
    flags = {(g["runner_up"], g["metric"]) for g in out["guard_flags"]}
    check(out["selected"] == "cheap" and ("runner", "k_of_K") in flags,
          f"выбор не меняется, флаг k/K поднят: выбрана {out['selected']}, флаги {sorted(flags)}")
    # Одинаковое число ложных, но у дешёвой они среди keyword-отвергнутых (recall),
    # у конкурента - среди gold: precision равна, доля ложных Frame R - нет.
    off_rec = np.flatnonzero(rec & ~y & ~base)[:15]
    off_gold = np.flatnonzero(~rec & ~y & ~base)[:15]
    fp_sel, fp_runner = base.copy(), base.copy()
    fp_sel[off_rec] = True
    fp_runner[off_gold] = True
    out2 = rs.select([cand(rs, "cheap", fp_sel, cost=1.0), cand(rs, "runner", fp_runner, cost=3.0)], docs,
                     B=300, seed=0)
    flags2 = {(g["runner_up"], g["metric"]) for g in out2["guard_flags"]}
    check(out2["selected"] == "cheap" and flags2 == {("runner", "frame_R_fp_share")},
          f"равная precision, у выбранной ложные среди recall → флаг доли ложных Frame R {sorted(flags2)}")
    calm = rs.select([cand(rs, "x", runner, cost=1.0), cand(rs, "y", runner.copy(), cost=2.0)], docs, B=200, seed=0)
    check(calm["guard_flags"] == [], "одинаковые конфигурации → флагов нет")


def s5_load(units: pd.DataFrame) -> None:
    print("\n[S5] Кандидаты из файлов сводок и OOF")
    rs = _rs()
    d = case_dir("s5")
    sample = units.iloc[:20].assign(unit_id="s" + units["unit_id"].iloc[:20])
    res = rcv.run_cv(units, rcv.m1_inputs(units, "self"), lambda: rcv.make_m1("self"),
                     sample_X=rcv.m1_inputs(sample, "self"))
    ident = HEAD_A
    m1_cfg = {f"m1|kw={kw}": {"v5_hours_estimate": 0.1} for kw in ("self", "none")}
    rcv.write_oof(d / "oof_m1.json", ident, units, sample, {k: rcv.oof_record(res, None) for k in m1_cfg})
    (d / "cv_m1.json").write_text(json.dumps({"run_identity": ident, "configs": m1_cfg}), encoding="utf-8")
    m3_cfg = {f"m3|e5-small|long={v}|kw=self": {"v5_hours_estimate": h} for v, h in (("a", 1.0), ("b", 2.0))}
    rcv.write_oof(d / "oof_m3_e5-small.json", ident, units, sample, {k: rcv.oof_record(res, None) for k in m3_cfg})
    (d / "cv_m3_e5-small.json").write_text(json.dumps({"run_identity": ident, "configs": m3_cfg,
                                                       "long_texts": {"rule": {"choice": "b"}}}), encoding="utf-8")
    cands = rs.load_candidates(d, units, current=HEAD_A)
    labels = sorted(c.label for c in cands)
    expected = sorted([f"m1|kw={kw}|par={v}" for kw in ("self", "none") for v in ("mean", "ru")]
                      + [f"m3|e5-small|long=b|kw=self|par={v}" for v in ("mean", "ru")])
    check(labels == expected, f"M1 — все, M3 — только long=b по правилу: {labels}")
    c = next(c for c in cands if c.label == "m3|e5-small|long=b|kw=self|par=mean")
    check(c.cost_hours == 2.0 and c.encoder == "e5-small" and c.long == "b" and c.kw == "self",
          "поля кандидата M3 из сводки")
    check(raises(rs.load_candidates, d, units.iloc[::-1].reset_index(drop=True), current=HEAD_A) is not None,
          "OOF с другим порядком единиц → ошибка")

    def stale_accepted() -> bool:
        """Примет ли отбор сводки и OOF коммита A, когда HEAD - коммит B."""
        err = raises(rs.load_candidates, d, units, current=HEAD_B)
        return err is None or "StaleArtifact" not in err

    check(not stale_accepted(), "сводки и OOF другого коммита → StaleArtifact, отбор не идёт")
    with mock.patch.object(rs.rv, "artifact_is_current", lambda recorded, current: True):
        check(stale_accepted(), "отрицательный контроль: без сверки коммита чужие сводки принимаются — ловится")


def s6_analysis(units: pd.DataFrame) -> None:
    print("\n[S6] Низкие баллы on-topic (п. 5) и списки пропущенного (п. 8)")
    rs = _rs()
    sample = units.assign(unit_id="s" + units["unit_id"], doc_id_v3="s" + units["doc_id_v3"],
                          cell=np.where(np.arange(len(units)) % 2 == 0, "mass|nokw", "mass|kw"),
                          doc_type="telegram_comment", word_count_v5=units["text"].str.split().str.len())
    units = units.assign(word_count_v5=units["text"].str.split().str.len(), doc_type="telegram_post")
    res = rcv.run_cv(units, rcv.m1_inputs(units, "self"), lambda: rcv.make_m1("self"),
                     sample_X=rcv.m1_inputs(sample, "self"))
    an = rs.low_score_positives(units, res, "mean")
    max_thr = max(t["mean"] for t in res.thresholds.values())
    dp = rcv.doc_predictions(units, res, "mean")
    below = dp[dp["on_topic"] & (dp["score"] < max_thr)]
    check(an["cutoff"] == round(max_thr, 4) and an["n_below"] == len(below)
          and [r["doc_id"] for r in an["below"]] == below.sort_values("score", kind="stable").index.tolist(),
          f"отсечка = максимум порогов фолдов {an['cutoff']}, ниже неё {an['n_below']} on-topic")
    fields = {"doc_id", "layer", "source", "lang_v5", "word_count", "fold", "score", "score_platt", "fold_threshold"}
    check(all(set(r) == fields for r in an["below"]), "поля строки списка")
    check(set(an["by_fold"]) == set(res.thresholds) and "quantiles" in an and "histogram" in an,
          "по фолдам, квантили, гистограмма")
    lists = rs.passed_lists(units, sample, res, "mean", n=20, seed=0)
    fp = dp[~dp["on_topic"] & dp["pred"]]
    check(len(lists["offtopic_flagged"]) == min(20, len(fp))
          and {r["doc_id"] for r in lists["offtopic_flagged"]} <= set(fp.index),
          f"off-topic с флагом: {len(lists['offtopic_flagged'])} из {len(fp)}")
    flags = pd.DataFrame({f: s.astype(float) for f, s in rcv.sample_flags(sample, res, "mean").items()}).mean(axis=1)
    cells = sample.drop_duplicates("doc_id_v3").set_index("doc_id_v3")["cell"]
    allowed = set(flags[(flags >= 0.5) & (cells.reindex(flags.index) == "mass|nokw")].index)
    got = {r["doc_id"] for r in lists["v5_nokw_flagged"]}
    check(got <= allowed and len(got) == min(20, len(allowed)),
          f"v5 вне фильтра, флаг большинства фолдов: {len(got)} из {len(allowed)}")
    check(all(len(r["text_150"]) <= 150 for r in lists["offtopic_flagged"] + lists["v5_nokw_flagged"]),
          "текст обрезан до 150 символов")
    again = rs.passed_lists(units, sample, res, "mean", n=20, seed=0)
    check(again == lists, "списки детерминированы (seed)")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    rs = _rs()
    docs = synth_docs(n=60)
    one = rs.select([cand(rs, "only", docs["on_topic"].to_numpy())], docs, B=50, seed=0)
    check(one["selected"] == "only" and one["indistinguishable"] == [] and one["guard_flags"] == [],
          "один кандидат → он")
    check(raises(rs.select, [], docs, B=10, seed=0) is not None, "нет кандидатов → ошибка")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="relevance_select_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Отбор конфигурации: правило п. 9, стражи, анализ п. 5, списки п. 8")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _rs()
        except ImportError as exc:
            check(False, f"relevance_select импортируется ({exc})")
        else:
            units = synth_units()
            s1_s2_rule()
            s3_paired()
            s4_guards()
            s5_load(units)
            s6_analysis(units)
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


def test_relevance_select(tmp_path: Path) -> None:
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
