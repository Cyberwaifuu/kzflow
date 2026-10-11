# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

OUT_DIR: Path | None = None
FAILURES: list[str] = []
VOCAB = 40
PAD = 0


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


def _sf():
    import sentiment_finetune as sf
    return sf


def tiny(seed: int = 0):
    """Случайная BERT: 8 слоёв (нужно >= 6 для "emb+6"), без dropout, 3 класса."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=VOCAB, hidden_size=16, num_hidden_layers=8, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64, num_labels=3, hidden_dropout_prob=0.0,
                     attention_probs_dropout_prob=0.0, pad_token_id=PAD)
    return BertForSequenceClassification(cfg)


def seqs(n: int, seed: int = 1) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [[1] + rng.integers(2, VOCAB, rng.integers(3, 12)).tolist() + [1] for _ in range(n)]


def frozen_names(model) -> set[str]:
    return {n for n, p in model.named_parameters() if not p.requires_grad}


def f1_freeze() -> None:
    print("\n[F1] Заморозка")
    sf = _sf()
    names = [n for n, _ in tiny().named_parameters()]
    emb = {n for n in names if n.startswith("bert.embeddings.")}
    low = {n for n in names if any(n.startswith(f"bert.encoder.layer.{i}.") for i in range(6))}
    m = tiny()
    sf.apply_freeze(m, "none")
    check(frozen_names(m) == set(), "none: всё обучается")
    m = tiny()
    sf.apply_freeze(m, "emb")
    check(frozen_names(m) == emb and emb, f"emb: заморожены ровно эмбеддинги ({len(emb)})")
    m = tiny()
    sf.apply_freeze(m, "emb+6")
    check(frozen_names(m) == emb | low and not any(n.startswith("classifier.") for n in frozen_names(m))
          and any(n.startswith("bert.encoder.layer.7.") for n in names if n not in frozen_names(m)),
          "emb+6: эмбеддинги и слои 0–5; слои 6–7 и голова обучаются")
    check(raises(sf.apply_freeze, tiny(), "все") is not None, "неизвестный режим → отказ")


def f2_class_weights() -> None:
    print("\n[F2] Веса классов")
    sf = _sf()
    y = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2])
    want = np.array([12 / (3 * 4), 12 / (3 * 2), 12 / (3 * 6)])
    check(np.allclose(sf.class_weights(y), want), f"balanced = n/(k·n_c) {sf.class_weights(y)}")
    y2 = np.array([0, 0, 2])
    check(np.allclose(sf.class_weights(y2), [3 / 4, 0.0, 3 / 2]), "отсутствующий класс → 0, k = число присутствующих")


def _manual_step(model, batch_ids, y, w, lr):
    """Один шаг SGD по всем документам сразу: взвешенная CE (среднее с весами)."""
    import torch

    feats = _sf().collate(batch_ids, PAD)
    logits = model(**feats).logits
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y), weight=torch.tensor(w, dtype=torch.float32))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= lr * p.grad


def f3_accumulation() -> None:
    print("\n[F3] Накопление градиента")
    import torch

    sf = _sf()
    ids = seqs(4)
    y = np.array([0, 2, 2, 1])
    w = np.array([1.0, 2.5, 0.5])
    lr = 0.1
    order = np.random.default_rng(sf.SEED).permutation(4)
    ref = tiny()
    _manual_step(ref, [ids[i] for i in order], y[order], w, lr)
    m = tiny()
    sf.train_epoch(m, ids, y, PAD, torch.optim.SGD(m.parameters(), lr=lr), weights=w, micro_batch=2, accum=2)
    diff = max(float((a - b).abs().max()) for a, b in zip(ref.parameters(), m.parameters()))
    check(diff < 1e-5, f"2 × 2 = один шаг по 4 ({diff:.2e})")
    m2 = tiny()
    real = sf.train_epoch

    def no_group_norm(model, ids_, y_, pad, opt, *, weights, micro_batch, accum, **k):
        # мутация: делить на вес микробатча вместо веса группы
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        order_ = np.random.default_rng(sf.SEED).permutation(len(ids_))
        opt.zero_grad()
        for s in range(0, len(order_), micro_batch):
            b = order_[s:s + micro_batch]
            loss_fn(model(**sf.collate([ids_[j] for j in b], pad)).logits, torch.tensor(y_[b])).backward()
        opt.step()
    no_group_norm(m2, ids, y, PAD, torch.optim.SGD(m2.parameters(), lr=lr), weights=w, micro_batch=2, accum=2)
    diff2 = max(float((a - b).abs().max()) for a, b in zip(ref.parameters(), m2.parameters()))
    check(diff2 > 1e-4 and real is sf.train_epoch, f"отр. контроль: без нормировки на группу — расходится ({diff2:.2e})")


def f4_frozen_unchanged() -> None:
    print("\n[F4] Замороженные параметры не меняются")
    sf = _sf()
    m = tiny()
    sf.apply_freeze(m, "emb+6")
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    sf.train_epoch(m, seqs(6), np.array([0, 1, 2, 0, 1, 2]), PAD, sf.make_optimizer(m, lr=1e-2),
                   weights=np.ones(3), micro_batch=2, accum=2)
    fz = frozen_names(m)
    same = all(bool((p == before[n]).all()) for n, p in m.named_parameters() if n in fz)
    moved = all(not bool((p == before[n]).all()) for n, p in m.named_parameters()
                if n not in fz and n.startswith(("classifier.weight", "bert.encoder.layer.7.output.dense.weight")))
    check(same and moved, "замороженные — те же, обучаемые (голова, слой 7) — изменились")


def f5_predict_order() -> None:
    print("\n[F5] Порядок предсказаний")
    import torch

    sf = _sf()
    m = tiny()
    ids = seqs(7)
    got = sf.predict_logits(m, ids, PAD, batch=3)
    m.eval()
    with torch.inference_mode():
        one = np.stack([m(**sf.collate([s], PAD)).logits[0].numpy() for s in ids])
    check(got.shape == (7, 3) and np.abs(got - one).max() < 1e-5, f"порядок входа сохранён ({np.abs(got - one).max():.1e})")


def f6_collate() -> None:
    print("\n[F6] collate")
    sf = _sf()
    f = sf.collate([[5, 6, 7], [8]], PAD)
    check(f["input_ids"].tolist() == [[5, 6, 7], [8, PAD, PAD]] and f["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]],
          "паддинг до самого длинного и маска")


def f7_checkpointing() -> None:
    print("\n[F7] Gradient checkpointing с заморозкой")
    import torch

    sf = _sf()
    m = tiny()
    sf.apply_freeze(m, "emb")
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    out = m(**sf.collate(seqs(3), PAD)).logits
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 2])).backward()
    g = m.bert.encoder.layer[0].attention.self.query.weight.grad
    check(g is not None and float(g.abs().sum()) > 0 and m.bert.embeddings.word_embeddings.weight.grad is None,
          "градиент дошёл до слоя 0, у замороженных эмбеддингов его нет")


def f8_grid_and_memory() -> None:
    print("\n[F8] Сетка и оценка памяти")
    sf = _sf()
    names = [sf.config_name(*c) for c in sf.GRID]
    check(len(names) == len(set(names)) and all(sf.parse_config_name(n) == c for n, c in zip(names, sf.GRID)),
          f"{len(names)} имён уникальны и обратимы")
    check(abs(sf.static_memory_mb({"total": 2 ** 20, "trainable": 2 ** 19}) - (4 + 6)) < 1e-9,
          "4 байта на параметр + 12 на обучаемый")
    check(raises(sf.parse_config_name, "mbert-1024-none") is not None, "неизвестное имя → отказ")


def f9_feasibility_guard() -> None:
    print("\n[F9] Замер: защита памяти")
    sf = _sf()
    d = case_dir("f9")
    name = sf.config_name(*sf.GRID[0])
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(json.dumps({"train_seconds_per_doc": 1.0, "infer_seconds_per_doc": 0.1}), encoding="utf-8")
        return mock.Mock(returncode=0, stderr="")

    import relevance_encoders as renc
    with (mock.patch.object(sf, "meta_classifier", lambda name: tiny()),
          mock.patch.object(sf.subprocess, "run", fake_run),
          mock.patch.object(sf.rv, "run_identity", lambda: {"git_commit": "x", "code_clean": True}),
          mock.patch.object(renc, "system_memory_mb", lambda: {"total_mb": 8000, "free_mb": 100})):
        s = sf.feasibility([name], 4, d / "f.json", force=False)
    check(s["configs"][0]["status"].startswith("skipped") and not calls, "оценка > свободной памяти → не запускается")
    with (mock.patch.object(sf, "meta_classifier", lambda name: tiny()),
          mock.patch.object(sf.subprocess, "run", fake_run),
          mock.patch.object(sf.rv, "run_identity", lambda: {"git_commit": "x", "code_clean": True}),
          mock.patch.object(renc, "system_memory_mb", lambda: {"total_mb": 8000, "free_mb": 7000})):
        s = sf.feasibility([name], 4, d / "f.json", force=False)
    rec = s["configs"][0]
    check(rec["status"] == "measured" and len(calls) == 1 and rec["projections"]["dry_run_233"]["epoch_hours"] == round(186 / 3600, 2),
          f"отр. контроль: памяти хватает → процесс запущен, проекция по времени на документ ({rec['status']})")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденные входы")
    sf = _sf()
    m = tiny()
    err = raises(sf.train_epoch, m, seqs(1), np.array([2]), PAD, sf.make_optimizer(m), weights=sf.class_weights([2]))
    check(err is None, f"один документ — эпоха проходит ({err})")
    check(sf.predict_logits(tiny(), [], PAD).shape == (0, 3), "пустой вход → (0, 3)")
    check(np.array_equal(sf.class_weights(np.array([], dtype=int)), np.zeros(3)), "веса пустого y → нули")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="sentiment_finetune_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Дообучение трансформеров: примитивы и замер осуществимости")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _sf()
        except ImportError as exc:
            check(False, f"sentiment_finetune импортируется ({exc})")
        else:
            f1_freeze()
            f2_class_weights()
            f3_accumulation()
            f4_frozen_unchanged()
            f5_predict_order()
            f6_collate()
            f7_checkpointing()
            f8_grid_and_memory()
            f9_feasibility_guard()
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


def test_sentiment_finetune(tmp_path: Path) -> None:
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
