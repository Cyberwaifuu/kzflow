from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

import relevance_bilstm as rb
import relevance_v0 as rv

LABELS: tuple[int, ...] = (-1, 0, 1)
INNER_SPLITS: int = 5
N_FOLDS, FOLD_SEED, MIN_CELL = rv.N_FOLDS, rv.FOLD_SEED, rv.MIN_CELL
# Малая ячейка: та же метка другого источника того же слоя (в этом порядке), иначе нейтральная метка (§2).
MERGE_ORDER: dict[str, tuple[str, ...]] = {"gold": ("recall", "wave2"), "recall": ("gold", "wave2"),
                                           "wave2": ("gold", "recall")}
T_BOUNDS: tuple[float, float] = (0.05, 20.0)


def label_index(y) -> np.ndarray:
    """-1, 0, +1 -> 0, 1, 2 (порядок столбцов вероятностей)."""
    return np.searchsorted(np.asarray(LABELS), np.asarray(y, dtype=int))


def sentiment_strata(docs: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    """Ключ «метка|источник|слой» со слиянием ячеек < MIN_CELL (наименьшая первой). / Страталар."""
    key = (docs["y"].astype(int).astype(str).astype(object) + "|" + docs["label_source"].astype(object) + "|"
           + docs["actor_type"].astype(object))
    merges: dict[str, str] = {}
    while True:
        sizes = key.value_counts()
        small = sizes[sizes < MIN_CELL].sort_index().sort_values(kind="stable")
        if small.empty:
            return key, merges
        cell = small.index[0]
        y, source, layer = cell.split("|")
        targets = [f"{y}|{s}|{layer}" for s in MERGE_ORDER[source]] + [f"0|{source}|{layer}"]
        target = next((t for t in targets if t in sizes.index and t != cell), None)
        if target is None:
            raise ValueError(f"ячейке {cell} не с кем слиться в слое {layer}")
        merges[cell] = target
        key = key.where(key != cell, target)


def sentiment_folds(docs: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = FOLD_SEED) -> pd.Series:
    """Внешние фолды документов: StratifiedGroupKFold по sentiment_strata и группам. / Сыртқы фолдтар."""
    key, _ = sentiment_strata(docs)
    fold = np.full(len(docs), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(docs)), key, docs["group"].astype(str))):
        fold[test] = i
    return pd.Series(fold, index=docs.index, name="fold")


def uncorrect(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Снятие весов классов: p_c ∝ q_c / w_c, нормировка (§4, шаг 1). / Класс салмақтарын алу."""
    q, w = np.asarray(q, dtype=float), np.asarray(w, dtype=float)
    p = q / w
    return p / p.sum(axis=1, keepdims=True)


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    """softmax(log p / T) (§4, шаг 2). / Температура."""
    z = np.log(np.clip(np.asarray(p, dtype=float), 1e-12, 1.0)) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(p: np.ndarray, y_idx: np.ndarray) -> float:
    """T по минимуму log-loss на внутреннем OOF или валидационной части. / Температураны бағалау."""
    y_idx = np.asarray(y_idx, dtype=int)

    def nll(t: float) -> float:
        return float(-np.log(apply_temperature(p, t)[np.arange(len(y_idx)), y_idx] + 1e-12).mean())
    return float(minimize_scalar(nll, bounds=T_BOUNDS, method="bounded").x)


def doc_level(units: pd.DataFrame, unit_p: np.ndarray, doc_ids) -> np.ndarray:
    """Вероятности документа: у parallel - ru-половина, иначе своя единица; в порядке doc_ids (§2)."""
    units = units.reset_index(drop=True)
    pick = units[units["half"] != "kz"]
    pos = pd.Series(pick.index, index=pick["doc_id_v3"].astype(str))
    if pos.index.duplicated().any():
        raise ValueError("у документа больше одной единицы для S")
    return np.asarray(unit_p)[pos.reindex([str(d) for d in doc_ids]).to_numpy()]


def select_docs(docs: pd.DataFrame, folds: pd.Series, frames: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Таблица для sentiment_select: y, fold, group, stratum (метка x источник), layer, frame (источник), w -
    вес рамки G у gold, вес дизайна у wave2, пусто у recall (в G2 не входит), language. / Ереже кестесі.
    """
    src = docs["label_source"].astype(str)
    w = pd.Series(np.nan, index=docs.index)
    g = src == "gold"
    w[g] = docs.loc[g, "doc_id_v3"].map(frames["G"]).to_numpy(dtype=float)
    wv = src == "wave2"
    w[wv] = docs.loc[wv, "design_weight"].to_numpy(dtype=float)
    return pd.DataFrame({"doc_id_v3": docs["doc_id_v3"].to_numpy(), "y": docs["y"].astype(int).to_numpy(),
                         "fold": np.asarray(folds), "group": docs["group"].astype(str).to_numpy(),
                         "stratum": (docs["y"].astype(int).astype(str) + "|" + src).to_numpy(),
                         "layer": docs["actor_type"].to_numpy(), "frame": src.to_numpy(), "w": w.to_numpy(),
                         "language": docs["lang_v5"].to_numpy() if "lang_v5" in docs else None})


# Модели LR (§3): tfidf_lr, e5_lr
@dataclass
class CVOut:
    """OOF документов в порядке docs: p - для S (§4, шаги 1-2), p_dec - для решений (§4, шаг 3)."""
    p: np.ndarray
    p_dec: np.ndarray
    temperatures: dict
    seconds: float
    folds: dict = field(default_factory=dict)  # фолд -> seconds, infer_s (вывод внешнего фолда), test_units, reused


@dataclass
class Trained:
    """
    Обученная модель (§3): prepare(единицы) -> вход, predict_prepared(вход) -> вероятности модели с весами классов
    (подготовка входа - вне замера времени вывода); weights - веса классов обучающей части.
    """
    prepare: Callable
    predict_prepared: Callable
    weights: np.ndarray
    model: object = None

    def predict(self, units: pd.DataFrame) -> np.ndarray:
        return self.predict_prepared(self.prepare(units))


@dataclass
class Fitted:
    """Модель обучающей части и её температура (§4) - общая для внешнего фолда CV и финального обучения."""
    trained: Trained
    temperature: float


def probabilities(fitted: Fitted, units: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Единицы -> (p со снятыми весами классов и температурой, q модели, секунды вывода). / Ықтималдықтар."""
    x = fitted.trained.prepare(units)
    ti = time.time()
    q = fitted.trained.predict_prepared(x)
    infer_s = time.time() - ti
    return apply_temperature(uncorrect(q, fitted.trained.weights), fitted.temperature), q, infer_s


def _fold_rows(docs: pd.DataFrame, folds: np.ndarray, f) -> tuple[np.ndarray, list[str]]:
    rows = np.flatnonzero(folds == f)
    return rows, docs.loc[rows, "doc_id_v3"].astype(str).tolist()


def _reuse(parts, f, ids, rows, p_out, q_out, temps, info) -> bool:
    """Готовая часть фолда (parts.get) -> строки OOF, температура, сведения; нет части - False."""
    saved = parts.get(int(f), ids) if parts is not None else None
    if saved is None:
        return False
    p_out[rows], q_out[rows] = np.asarray(saved["p"], dtype=float), np.asarray(saved["p_dec"], dtype=float)
    temps[int(f)] = float(saved["temperature"])
    info[int(f)] = {**saved["info"], "reused": True}
    return True


def _store(parts, f, ids, rows, p_out, q_out, t, info_f) -> None:
    if parts is not None:
        parts.put(int(f), ids, {"p": p_out[rows].tolist(), "p_dec": q_out[rows].tolist(), "temperature": t,
                                "info": {k: v for k, v in info_f.items() if k != "reused"}})


def class_weights(yi: np.ndarray) -> np.ndarray:
    """«balanced» n / (k * n_c), как class_weight="balanced"; нет класса - ValueError."""
    counts = np.bincount(np.asarray(yi, dtype=int), minlength=len(LABELS)).astype(float)
    if (counts == 0).any():
        raise ValueError("в обучающей части нет всех трёх классов")
    return len(yi) / (len(LABELS) * counts)


def make_tfidf_lr() -> Pipeline:
    """TF-IDF word 1-2 + char_wb 3-5 (min_df 2, sublinear) -> LR C = 1, lbfgs, balanced (§3)."""
    feats = FeatureUnion([("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                          ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))])
    return Pipeline([("tfidf", feats), ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))])


def make_e5_lr() -> Pipeline:
    """StandardScaler -> LR C = 1, balanced на эмбеддингах e5-small (вариант b, хранилище) (§3)."""
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))])


def fit(model, X, yi):
    """Единственное место обучения LR: fit(X, y), без весов документов."""
    return model.fit(X, yi)


def proba(model, X) -> np.ndarray:
    """predict_proba в столбцах LABELS (отсутствующий в обучении класс - 0)."""
    q = np.asarray(model.predict_proba(X), dtype=float)
    out = np.zeros((len(q), len(LABELS)))
    out[:, np.asarray(model.classes_, dtype=int)] = q
    return out


def fit_lr(u_tr: pd.DataFrame, d_tr: pd.DataFrame, inputs, make_model, *, inner_splits: int = INNER_SPLITS,
           seed: int = FOLD_SEED) -> Fitted:
    """
    Обучающая часть LR (единицы u_tr, документы d_tr): внутренняя group-aware CV -> вероятности со снятыми весами
    классов -> температура по документам (ru-половина); модель на всей части. Одна функция для фолда CV и
    """
    u_tr, d_tr = u_tr.reset_index(drop=True), d_tr.reset_index(drop=True)
    y_tr = label_index(u_tr["y"])
    iu = u_tr["doc_id_v3"].map(dict(zip(d_tr["doc_id_v3"], sentiment_folds(d_tr, inner_splits, seed)))).to_numpy()
    p_inner = np.full((len(u_tr), 3), np.nan)
    for j in range(inner_splits):
        a, b = iu != j, iu == j
        m = fit(make_model(), inputs(u_tr[a]), y_tr[a])
        p_inner[b] = uncorrect(proba(m, inputs(u_tr[b])), class_weights(y_tr[a]))
    t = fit_temperature(doc_level(u_tr, p_inner, d_tr["doc_id_v3"]), label_index(d_tr["y"]))
    final = fit(make_model(), inputs(u_tr), y_tr)
    return Fitted(lr_trained(final, inputs, class_weights(y_tr)), t)


def lr_trained(model, inputs, w: np.ndarray) -> Trained:
    """Обученная LR (или загруженная для скоринга) -> Trained: вероятности proba на inputs(единицы)."""
    return Trained(lambda u: u, lambda u: proba(model, inputs(u)), w, model)


def run_lr(units: pd.DataFrame, docs: pd.DataFrame, folds, inputs, make_model, *, inner_splits: int = INNER_SPLITS,
           seed: int = FOLD_SEED, parts=None) -> CVOut:
    """Внешняя CV модели LR: в каждом фолде fit_lr на обучающей части -> внешний фолд. inputs(units) -> X; единицы"""
    t0 = time.time()
    docs = docs.reset_index(drop=True)
    folds = np.asarray(folds)
    u = units.reset_index(drop=True)
    uf = u["doc_id_v3"].map(dict(zip(docs["doc_id_v3"], folds))).to_numpy()
    p_out, q_out, temps, info = np.full((len(docs), 3), np.nan), np.full((len(docs), 3), np.nan), {}, {}
    for f in sorted(set(folds.tolist())):
        rows, ids = _fold_rows(docs, folds, f)
        if _reuse(parts, f, ids, rows, p_out, q_out, temps, info):
            continue
        tf = time.time()
        fitted = fit_lr(u[uf != f], docs[folds != f], inputs, make_model, inner_splits=inner_splits, seed=seed)
        u_te = u[uf == f].reset_index(drop=True)
        p_te, q_te, infer_s = probabilities(fitted, u_te)
        p_out[rows], q_out[rows] = doc_level(u_te, p_te, ids), doc_level(u_te, q_te, ids)
        t = fitted.temperature
        temps[int(f)] = t
        info[int(f)] = {"seconds": round(time.time() - tf, 3), "infer_s": round(infer_s, 4), "test_units": int(len(u_te)),
                        "reused": False}
        _store(parts, f, ids, rows, p_out, q_out, t, info[int(f)])
    if np.isnan(p_out).any():
        raise ValueError("OOF: не у всех документов есть прогноз")
    return CVOut(p_out, q_out, temps, round(time.time() - t0, 1), info)


# Нейросети (§2-§4): валидационная часть, BiLSTM
def validation_docs(d_tr: pd.DataFrame, seed: int = FOLD_SEED) -> set[str]:
    """
    Валидационная часть обучающего фолда (§2; решение 2026-10-22): rb.validation_split - первое из 7
    разбиений StratifiedGroupKFold, страты по метке, группы - те же, что у внешних фолдов (parallel - один документ).
    """
    d_tr = d_tr.reset_index(drop=True)
    _, val = rb.validation_split(d_tr.assign(on_topic=d_tr["y"].astype(int)), seed)  # on_topic := метка тональности
    return set(d_tr["doc_id_v3"].iloc[val].astype(str))


def neural_split(u_tr: pd.DataFrame, d_tr: pd.DataFrame, seed: int = FOLD_SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Обучающая часть нейросети -> (единицы обучения, валидационные единицы, валидационные документы) (§2)."""
    d_tr = d_tr.reset_index(drop=True)
    val_ids = validation_docs(d_tr, seed)
    u_fit = u_tr[~u_tr["doc_id_v3"].isin(val_ids)]
    u_val = u_tr[u_tr["doc_id_v3"].isin(val_ids)].reset_index(drop=True)
    return u_fit.reset_index(drop=True), u_val, d_tr[d_tr["doc_id_v3"].isin(val_ids)]


def neural_temperature(q_val: np.ndarray, w: np.ndarray, u_val: pd.DataFrame, d_val: pd.DataFrame) -> float:
    """Температура по валидационным документам (ru-половина) после снятия весов классов (§4)."""
    return fit_temperature(doc_level(u_val, uncorrect(q_val, w), d_val["doc_id_v3"]), label_index(d_val["y"]))


def fit_neural(u_tr: pd.DataFrame, d_tr: pd.DataFrame, train, *, seed: int = FOLD_SEED) -> Fitted:
    """
    Финальное обучение нейросети на части (u_tr, d_tr): те же разбиение, обучение train (make_*_trainer) и
    температура, что во внешнем фолде run_neural. / Нейрондық желіні оқыту.
    """
    u_fit, u_val, d_val = neural_split(u_tr, d_tr, seed)
    tr = train(u_fit, u_val)
    return Fitted(tr, neural_temperature(tr.predict(u_val), tr.weights, u_val, d_val))


def as_train_predict(train):
    """train(u_fit, u_val) -> Trained как train_predict для run_neural: q_val, q_te, веса, секунды вывода фолда."""
    def tp(u_fit, u_val, u_te):
        tr = train(u_fit, u_val)
        x_te = tr.prepare(u_te)
        q_val = tr.predict(u_val)
        ti = time.time()
        q_te = tr.predict_prepared(x_te)
        return q_val, q_te, tr.weights, time.time() - ti
    return tp


def run_neural(units: pd.DataFrame, docs: pd.DataFrame, folds, train_predict, *, seed: int = FOLD_SEED,
               parts=None) -> CVOut:
    """Внешняя CV нейросети. В каждом фолде: валидационная часть обучающих документов; train_predict(u_fit,"""
    t0 = time.time()
    docs = docs.reset_index(drop=True)
    folds = np.asarray(folds)
    u = units.reset_index(drop=True)
    uf = u["doc_id_v3"].map(dict(zip(docs["doc_id_v3"], folds))).to_numpy()
    p_out, q_out, temps, info = np.full((len(docs), 3), np.nan), np.full((len(docs), 3), np.nan), {}, {}
    for f in sorted(set(folds.tolist())):
        rows, ids = _fold_rows(docs, folds, f)
        if _reuse(parts, f, ids, rows, p_out, q_out, temps, info):
            continue
        tf = time.time()
        u_fit, u_val, d_val = neural_split(u[uf != f], docs[folds != f], seed)
        u_te = u[uf == f].reset_index(drop=True)
        out = train_predict(u_fit, u_val, u_te)
        q_val, q_te, w = out[:3]
        t = neural_temperature(q_val, w, u_val, d_val)
        p_te = apply_temperature(uncorrect(q_te, w), t)
        p_out[rows], q_out[rows] = doc_level(u_te, p_te, ids), doc_level(u_te, q_te, ids)
        temps[int(f)] = t
        info[int(f)] = {"seconds": round(time.time() - tf, 3), "infer_s": round(out[3], 4) if len(out) > 3 else None,
                        "test_units": int(len(u_te)), "reused": False}
        _store(parts, f, ids, rows, p_out, q_out, t, info[int(f)])
    if np.isnan(p_out).any():
        raise ValueError("OOF: не у всех документов есть прогноз")
    return CVOut(p_out, q_out, temps, round(time.time() - t0, 1), info)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class BiLSTMSentiment(rb.BiLSTMRelevance):
    """BiLSTM как M2 релевантности (§3), голова - 3 логита, без признаков ключевых слов."""

    def __init__(self, embeddings, n_extra: int = 0, hidden: int = rb.HIDDEN, dropout: float = rb.DROPOUT):
        super().__init__(embeddings, n_extra, hidden, dropout)
        self.head = torch.nn.Linear(4 * hidden + n_extra, len(LABELS))


def bilstm_logits(model: BiLSTMSentiment, seqs: list[list[int]]) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for ids, lengths, ex, _ in rb.batches(seqs, np.zeros((len(seqs), 0)), None, 128, None):
            out.append(model(ids, lengths, ex).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


def fit_bilstm(embeddings, seqs, yi, val_seqs, val_yi, w, *, max_epochs: int = rb.MAX_EPOCHS, patience: int = rb.PATIENCE,
               seed: int = FOLD_SEED, hidden: int = rb.HIDDEN, batch_size: int = rb.BATCH_SIZE):
    """Adam 1e-3, CE с весами классов, ранняя остановка по валидационной потере (§3); лучшая эпоха."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BiLSTMSentiment(embeddings, 0, hidden)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=rb.LR)
    best, best_loss, bad, history = None, float("inf"), 0, []
    for epoch in range(max_epochs):
        model.train()
        for ids, lengths, ex, yb in rb.batches(seqs, np.zeros((len(seqs), 0)), np.asarray(yi), batch_size, rng):
            opt.zero_grad()
            loss_fn(model(ids, lengths, ex), yb.long()).backward()
            opt.step()
        val_loss = float(loss_fn(torch.tensor(bilstm_logits(model, val_seqs)), torch.tensor(np.asarray(val_yi), dtype=torch.long)))
        history.append({"epoch": epoch, "val_loss": round(val_loss, 4)})
        if val_loss < best_loss - 1e-4:
            best_loss, bad, best = val_loss, 0, rb.trainable_state(model)
        else:
            bad += 1
            if bad >= patience:
                break
    final = BiLSTMSentiment(embeddings, 0, hidden)
    missing, unexpected = final.load_state_dict(best, strict=False)
    if set(missing) != {"emb.weight"} or unexpected:
        raise ValueError(f"состояние BiLSTM: нет {missing}, лишние {unexpected}")
    return final, history


def make_bilstm_trainer(embeddings, seqs_of: dict, *, max_epochs: int = rb.MAX_EPOCHS, patience: int = rb.PATIENCE,
                        seed: int = FOLD_SEED, hidden: int = rb.HIDDEN):
    """Обучение BiLSTM на последовательностях токенов единиц (seqs_of[unit_id]) -> Trained (фолд CV и финал)."""
    def train(u_fit, u_val):
        y_fit, y_val = label_index(u_fit["y"]), label_index(u_val["y"])
        w = class_weights(y_fit)
        model, _ = fit_bilstm(embeddings, [seqs_of[i] for i in u_fit["unit_id"]], y_fit,
                              [seqs_of[i] for i in u_val["unit_id"]], y_val, w,
                              max_epochs=max_epochs, patience=patience, seed=seed, hidden=hidden)
        return bilstm_trained(model, seqs_of, w)
    return train


def bilstm_trained(model: BiLSTMSentiment, seqs_of: dict, w: np.ndarray) -> Trained:
    """Обученная BiLSTM (или загруженная для скоринга) -> Trained: softmax логитов по seqs_of[unit_id]."""
    return Trained(lambda u: u, lambda u: _softmax(bilstm_logits(model, [seqs_of[i] for i in u["unit_id"]])), w, model)


def make_bilstm_tp(embeddings, seqs_of: dict, *, max_epochs: int = rb.MAX_EPOCHS, patience: int = rb.PATIENCE,
                   seed: int = FOLD_SEED, hidden: int = rb.HIDDEN):
    """train_predict для run_neural: BiLSTM на последовательностях токенов единиц (seqs_of[unit_id])."""
    return as_train_predict(make_bilstm_trainer(embeddings, seqs_of, max_epochs=max_epochs, patience=patience,
                                                seed=seed, hidden=hidden))


# Дообучение трансформеров (§3): mbert_ft, xlmr_ft
FT_EPOCHS: int = 4
FT_MAX_LEN: int = 512
FT_WARMUP: float = 0.1
FT_FREEZE: str = "emb"


def linear_schedule(opt, warmup: int, total: int):
    """Линейный план с разогревом (transformers). / Сызықтық жоспар."""
    import transformers

    return transformers.get_linear_schedule_with_warmup(opt, warmup, total)


def make_ft_trainer(name: str, *, epochs: int = FT_EPOCHS, max_len: int = FT_MAX_LEN, device: str = "cpu",
                    seed: int = FOLD_SEED, load_model=None, load_tokenizer=None):
    import sentiment_finetune as sf

    load_model = load_model or sf.load_classifier
    load_tokenizer = load_tokenizer or sf.load_tokenizer

    def train(u_fit, u_val):
        tok = load_tokenizer(name)

        def enc(df):
            return [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in df["text"]]
        ids_fit = enc(u_fit)
        y_fit = label_index(u_fit["y"])
        w = class_weights(y_fit)
        torch.manual_seed(seed)
        model = load_model(name).to(device)
        sf.apply_freeze(model, FT_FREEZE)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt = sf.make_optimizer(model)
        steps = epochs * math.ceil(math.ceil(len(ids_fit) / sf.MICRO_BATCH) / sf.ACCUM)
        sched = linear_schedule(opt, int(FT_WARMUP * steps), steps)
        for e in range(epochs):
            sf.train_epoch(model, ids_fit, y_fit, tok.pad_token_id, opt, weights=w, scheduler=sched, seed=seed + e, device=device)
        return ft_trained(model, tok, w, max_len=max_len, device=device)
    return train


def ft_trained(model, tok, w: np.ndarray, *, max_len: int = FT_MAX_LEN, device: str = "cpu") -> Trained:
    """Дообученный трансформер (или загруженный для скоринга) -> Trained: токенизация, softmax логитов на device."""
    import sentiment_finetune as sf

    def enc(df):
        return [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in df["text"]]
    return Trained(enc, lambda ids: _softmax(sf.predict_logits(model, ids, tok.pad_token_id, device=device)), w, model)


def make_ft_tp(name: str, *, epochs: int = FT_EPOCHS, max_len: int = FT_MAX_LEN, device: str = "cpu",
               seed: int = FOLD_SEED, load_model=None, load_tokenizer=None):
    """train_predict для run_neural: make_ft_trainer + вывод валидационной части и внешнего фолда."""
    return as_train_predict(make_ft_trainer(name, epochs=epochs, max_len=max_len, device=device, seed=seed,
                                            load_model=load_model, load_tokenizer=load_tokenizer))
