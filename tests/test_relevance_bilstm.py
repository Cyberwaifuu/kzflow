# -*- coding: utf-8 -*-
from __future__ import annotations

import inspect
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

import _untracked_data as ud  # noqa: E402
import relevance_v0 as rv  # noqa: E402
from _relevance_synth import synth_units  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
OWNER = "tests/test_relevance_bilstm.py"
XLMR_ROWS, XLMR_DIM = 250002, 768  # config.json xlm-roberta-base: vocab_size, hidden_size
HEAD_A = {"git_commit": "a" * 40, "git_dirty": False, "code_clean": True}
HEAD_B = {**HEAD_A, "git_commit": "b" * 40}
TINY = {"hidden": 8, "max_epochs": 3, "patience": 2, "batch_size": 16, "identity": HEAD_A}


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


def _rb():
    import relevance_bilstm as rb
    return rb


def synth_inputs(units: pd.DataFrame):
    """id «токенов»: <s>=0, слова - с 3, </s>=2; эмбеддинги float16 8-мерные."""
    import torch

    words = sorted({w for t in units["text"] for w in t.split()})
    ids = {w: i + 3 for i, w in enumerate(words)}
    seqs = [[0] + [ids[w] for w in t.split()] + [2] for t in units["text"]]
    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(len(words) + 3, 8, generator=gen).half()
    import relevance_cv as rcv
    return seqs, rcv.keyword_columns(units, "self"), emb


def b1_full_matrix() -> None:
    print("\n[B1] Полная матрица входных эмбеддингов XLM-R, float16")
    rb = _rb()
    renc_mem = rb.renc
    with renc_mem.MemorySampler(interval_s=0.01) as mem:
        base = renc_mem.process_memory_mb()["private_mb"]
        emb = rb.load_full_embeddings(local_files_only=True)
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    check(tuple(emb.shape) == (XLMR_ROWS, XLMR_DIM) and emb.dtype == torch.float16,
          f"форма {tuple(emb.shape)}, тип {emb.dtype}")
    ids = [0, 1, 2, 3, 6, 1000, 123456, XLMR_ROWS - 1]
    path = hf_hub_download(rv.TOKENIZER_REPO, "model.safetensors", revision=rv.TOKENIZER_REVISION,
                           local_files_only=True)
    with safe_open(path, framework="pt") as f:
        sl = f.get_slice(rb.EMB_TENSOR)
        ref = torch.stack([sl[i:i + 1][0] for i in ids]).half()

    def row_defects(matrix) -> list[int]:
        return [i for k, i in enumerate(ids) if not torch.equal(matrix[i], ref[k])]

    check(not row_defects(emb), f"строки {ids} = safetensors (float16)")
    check(bool(row_defects(torch.roll(emb, 1, dims=0))), "отрицательный контроль: сдвиг строк на одну ловится")
    if sys.platform == "win32":
        rise = mem.peak_private_mb - base
        check(rise < 700, f"пик private bytes загрузки +{rise:.0f} МБ < 700 (матрица float16 = "
                          f"{XLMR_ROWS * XLMR_DIM * 2 / 2**20:.0f} МБ)")
    else:
        check(mem.peak_private_mb is None and base is None, "вне Windows память не измеряется: None")
        print("  [NOT RUN] tests/test_relevance_bilstm.py B1 пик памяти: needs Windows memory API; rebuild: none")
    del emb


def b2_model() -> None:
    print("\n[B2] Модель: float16-эмбеддинг заморожен, паддинг не виден")
    import torch

    rb = _rb()
    gen = torch.Generator().manual_seed(1)
    emb = torch.randn(40, 8, generator=gen).half()
    model = rb.BiLSTMRelevance(emb, n_extra=1, hidden=4)
    before = model.emb.weight.detach().clone()
    check(model.emb.weight.dtype == torch.float16 and not model.emb.weight.requires_grad,
          "эмбеддинг float16, requires_grad = False")
    ids = torch.tensor([[0, 5, 6, 7, 2]])
    out = model(ids, torch.tensor([5]), torch.zeros(1, 1))
    check(out.dtype == torch.float32, f"выход {out.dtype}")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.1)
    torch.nn.functional.binary_cross_entropy_with_logits(out, torch.ones(1)).backward()
    opt.step()
    check(torch.equal(model.emb.weight, before), "после шага обучения эмбеддинг тот же")
    model.eval()
    short = [0, 5, 6, 2]
    long = [0, 9, 10, 11, 12, 13, 14, 2]

    def alone_vs_batched(m) -> float:
        a = rb.predict_logits(m, [short], np.zeros((1, 1)))
        b = rb.predict_logits(m, [short, long], np.zeros((2, 1)))
        return float(abs(a[0] - b[0]))

    check(alone_vs_batched(model) < 1e-6, f"одна = в батче с длинной соседкой ({alone_vs_batched(model):.1e})")
    model.pad_id = -1  # маска «всё - токены»: паддинг входит в среднее и максимум
    check(alone_vs_batched(model) > 1e-4, "отрицательный контроль: маска без паддинга ловится")


def b3_oov() -> None:
    print("\n[B3] Доля OOV")
    rb = _rb()
    seqs = [[0, 5, 6, 2], [0, 7, 2]]
    check(rb.oov_share(seqs, {0, 2, 5}) == 2 / 7, "токены 6 и 7 вне словаря → 2/7")
    check(rb.oov_share(seqs, None) == 0.0, "полная матрица (словарь None) → 0")


def run_bilstm(units, seqs, extra, emb, **kw):
    rb = _rb()
    res, _ = rb.cross_validate(units, seqs, extra, emb, **{**TINY, **kw})
    return res


def b4_threshold() -> None:
    print("\n[B4] Порог по валидационной части обучающего фолда")
    import relevance_cv as rcv

    units = synth_units()
    seqs, extra, emb = synth_inputs(units)
    f0 = (units["fold"] == 0).to_numpy()
    flipped = units.assign(on_topic=np.where(f0, ~units["on_topic"], units["on_topic"]))
    a = run_bilstm(units, seqs, extra, emb)
    b = run_bilstm(flipped, seqs, extra, emb)
    check(set(a.thresholds[0]) == {"mean", "ru", "unit"}, f"пороги фолда: {sorted(a.thresholds[0])}")
    check(a.thresholds[0] == b.thresholds[0] and np.array_equal(a.unit_oof[f0], b.unit_oof[f0]),
          "метки фолда 0 перевёрнуты → порог и прогнозы фолда 0 те же")
    with mock.patch.object(rcv, "train_mask", lambda u, f: np.ones(len(u), dtype=bool)):
        c = run_bilstm(units, seqs, extra, emb)
        d = run_bilstm(flipped, seqs, extra, emb)
    check(c.thresholds[0] != d.thresholds[0], "отрицательный контроль: фолд 0 в обучении → порог меняется")


def b5_validation_split() -> None:
    print("\n[B5] Валидационная часть: внутри обучающего фолда, группы целы")
    rb = _rb()
    units = synth_units()
    train = units[units["fold"] != 0].reset_index(drop=True)
    tr, va = rb.validation_split(train)

    def split_violations(tr_idx, va_idx) -> list[str]:
        side = np.full(len(train), -1)
        side[tr_idx], side[va_idx] = 0, 1
        return rv.group_violations(train.assign(fold=side))

    check(len(set(tr) & set(va)) == 0 and len(tr) + len(va) == len(train), "части не пересекаются и покрывают фолд")
    check(0.08 < len(va) / len(train) < 0.25, f"валидация {len(va)} из {len(train)} ({len(va) / len(train):.0%})")
    check(not split_violations(tr, va), "половины parallel и near-dup — по одну сторону")
    from sklearn.model_selection import StratifiedKFold

    class NoGroups(StratifiedKFold):
        def __init__(self, n_splits, shuffle, random_state):
            super().__init__(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

        def split(self, X, y, groups=None):
            return super().split(X, y)

    with mock.patch.object(rb, "StratifiedGroupKFold", NoGroups):
        tr2, va2 = rb.validation_split(train)
    check(bool(split_violations(tr2, va2)), "отрицательный контроль: сплит без групп ловится")


def b6_no_weights() -> None:
    print("\n[B6] Веса оценки не попадают в обучение")
    rb = _rb()
    for fn in (rb.fit, rb.cross_validate):
        params = list(inspect.signature(fn).parameters)
        check(not [p for p in params if "weight" in p.lower()], f"{fn.__name__}: нет параметра весов {params}")
    seen: list[set] = []
    real = rb.nn.BCEWithLogitsLoss

    def spy(*args, **kwargs):
        seen.append(set(kwargs))
        return real(*args, **kwargs)

    units = synth_units()
    seqs, extra, emb = synth_inputs(units)
    with mock.patch.object(rb.nn, "BCEWithLogitsLoss", spy):
        run_bilstm(units, seqs, extra, emb, max_epochs=1)
    check(len(seen) == 5 and all(s == {"pos_weight"} for s in seen),
          f"5 обучений, у функции потерь только pos_weight: {seen[:1]}")
    seen.clear()
    original = rb.make_loss

    def with_weight(y):
        return rb.nn.BCEWithLogitsLoss(pos_weight=original(y).pos_weight, weight=None)

    with mock.patch.object(rb.nn, "BCEWithLogitsLoss", spy), mock.patch.object(rb, "make_loss", with_weight):
        run_bilstm(units, seqs, extra, emb, max_epochs=1)
    check(any("weight" in s for s in seen), "отрицательный контроль: потери с weight ловятся")


def b7_resume() -> None:
    print("\n[B7] Продолжение после прерывания")
    rb = _rb()
    units = synth_units()
    seqs, extra, emb = synth_inputs(units)
    parts = case_dir("b7")
    first = run_bilstm(units, seqs, extra, emb, parts_dir=parts, label="t")
    files = sorted(p.name for p in parts.glob("*.json"))
    check(len(files) == 5, f"частей по фолдам: {files}")

    def boom(*args, **kwargs):
        raise RuntimeError("обучение при продолжении")

    with mock.patch.object(rb, "fit", boom):
        err = raises(run_bilstm, units, seqs, extra, emb, parts_dir=parts, label="t")
        again = None if err else run_bilstm(units, seqs, extra, emb, parts_dir=parts, label="t")
    check(err is None and again is not None and np.array_equal(first.unit_oof, again.unit_oof)
          and first.thresholds == again.thresholds, f"готовые фолды не переобучаются, результат тот же ({err})")
    saved = json.loads((parts / files[0]).read_text(encoding="utf-8"))
    check(saved.get("run_identity") == HEAD_A, "часть записывает коммит своего прогона")

    def stale_reused() -> bool:
        """Прочитаны ли части коммита A прогоном на коммите B (обучение запрещено)."""
        with mock.patch.object(rb, "fit", boom):
            return raises(run_bilstm, units, seqs, extra, emb, parts_dir=parts, label="t", identity=HEAD_B) is None

    check(not stale_reused(), "части другого коммита не читаются — фолд обучается заново")
    with mock.patch.object(rb.rv, "artifact_is_current", lambda recorded, current: True):
        check(stale_reused(), "отрицательный контроль: без сверки коммита чужие части читаются — ловится")
    (parts / files[0]).unlink()
    with mock.patch.object(rb, "fit", boom):
        err = raises(run_bilstm, units, seqs, extra, emb, parts_dir=parts, label="t")
    check(err is not None and "обучение при продолжении" in err, "удалённая часть → этот фолд обучается заново")
    other = units.assign(unit_id=units["unit_id"] + "x")
    check(raises(run_bilstm, other, seqs, extra, emb, parts_dir=parts, label="t") is not None,
          "часть с другими единицами → ошибка")


def b8_evaluate() -> None:
    print("\n[B8] Оценка результата M2")
    import relevance_cv as rcv

    units = synth_units()
    seqs, extra, emb = synth_inputs(units)
    res = run_bilstm(units, seqs, extra, emb)
    docs = units.drop_duplicates("doc_id_v3")
    frames = {"G": pd.Series(1.0, index=docs.loc[docs["label_source"] == "gold", "doc_id_v3"].to_numpy())}
    out = {v: rcv.evaluate(units, res, v, frames, B=50) for v in rcv.PARALLEL_VARIANTS}
    check(all(o["n_docs"] == len(docs) and o["frame_G"]["n"] == int((docs["label_source"] == "gold").sum())
              for o in out.values()), f"оба варианта: {len(docs)} документов, рамка G")


def b9_sample() -> None:
    print("\n[B9] Выборка v5: финальная модель каждого фолда скорит её; части хранят баллы")
    rb = _rb()
    units = synth_units()
    seqs, extra, emb = synth_inputs(units)
    sample = units.iloc[:25].assign(unit_id="s" + units["unit_id"].iloc[:25])
    s_seqs, s_extra = seqs[:25], extra[:25]
    parts = case_dir("b9")
    res = run_bilstm(units, seqs, extra, emb, sample_seqs=s_seqs, sample_extra=s_extra,
                     sample_ids=sample["unit_id"].tolist(), parts_dir=parts, label="s")
    folds = sorted(units["fold"].unique())
    check(sorted(res.sample_scores) == folds and all(len(res.sample_scores[f]) == 25 for f in folds)
          and all(0 <= x <= 1 for f in folds for x in res.sample_scores[f]),
          "5 фолдов × 25 единиц выборки, вероятности в [0, 1]")
    check(all(res.sample_seconds[f] >= 0 for f in folds), "время скоринга выборки по фолдам")

    def boom(*args, **kwargs):
        raise RuntimeError("обучение при продолжении")

    with mock.patch.object(rb, "fit", boom):
        again = run_bilstm(units, seqs, extra, emb, sample_seqs=s_seqs, sample_extra=s_extra,
                           sample_ids=sample["unit_id"].tolist(), parts_dir=parts, label="s")
    check(all(np.array_equal(res.sample_scores[f], again.sample_scores[f]) for f in folds),
          "продолжение: баллы выборки из частей те же")
    err = raises(run_bilstm, units, seqs, extra, emb, sample_seqs=s_seqs, sample_extra=s_extra,
                 sample_ids=[i + "x" for i in sample["unit_id"]], parts_dir=parts, label="s")
    check(err is not None, f"часть с другой выборкой → ошибка ({err})")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    rb = _rb()
    check(rb.oov_share([], {1, 2}) == 0.0, "OOV пустого списка → 0")
    if ud.requires("hf:xlmr-tokenizer", OWNER, "D1 (токенизатор)", check):
        tok = rb.load_tokenizer(local_files_only=True)
        check(rb.tokenize(tok, []) == [], "токенизация пустого списка → []")
        check(tok.pad_token_id == rb.PAD, f"PAD = <pad> токенизатора ({tok.pad_token_id})")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="relevance_bilstm_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("M2: BiLSTM на полной матрице XLM-R, CV с порогом по валидации")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _rb()
        except ImportError as exc:
            check(False, f"relevance_bilstm импортируется ({exc})")
        else:
            print("\n[HF] веса XLM-R не из git")
            if ud.requires("hf:xlmr-weights", OWNER, "B1", check):
                b1_full_matrix()
            b2_model()
            b3_oov()
            b4_threshold()
            b5_validation_split()
            b6_no_weights()
            b7_resume()
            b8_evaluate()
            b9_sample()
            d1_degenerate()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ЗАПУЩЕННЫЕ ПРОВЕРКИ ПРОЙДЕНЫ (строки [NOT RUN] — выше, если есть)")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_relevance_bilstm(tmp_path: Path) -> None:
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
