"""
Расчёт каппы волны 2 (протокол - docs/WAVE2_DECISIONS_2026-10-05.md, «Kappa computation»
и «Kappa statistics», предрегистрация 2026-10-17). Толқын 2 каппасын есептеу.
  venv\\Scripts\\python scripts\\wave2_kappa.py verify-map      только счётчики, без id
  venv\\Scripts\\python scripts\\wave2_kappa.py preflight
  venv\\Scripts\\python scripts\\wave2_kappa.py import
  venv\\Scripts\\python scripts\\wave2_kappa.py compute
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import annotation_helpers as H
import build_wave2_sample as bws
import coder2_package as cp
import wave2_labelling as wl

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SEALED_DIR: Path = bws.WAVE2_DIR / bws.SEALED_DIRNAME
RETURNS_DIR: Path = bws.WAVE2_DIR / "coder2_returns"
IMPORT_NAME = "kappa_coder2.parquet"
IMPORT_REPORT_NAME = "kappa_coder2_import.json"
# Карта после пересборки пакета каппы 2026-10-18 (WAVE2_DECISIONS, шаг 4).
K2_MAP_SHA256 = "d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e"
# Золото, из которого взят список дрейфа (WAVE2_DECISIONS, шаг 3): blob этого коммита.
GOLD_COMMIT = "8edec17"
GOLD_GIT_PATH = "data/annotation/sample_for_labeling.parquet"
# Хеши, записанные до импорта: WAVE2_DECISIONS - шаг 1 (снимок), шаг 3 (золото), шаг 4 (пакет после
# замены), «Coder-2 export»; дрейф - wave2_preregistration.json.
RECORDED: dict[str, str] = {
    "k2_map": K2_MAP_SHA256,
    "final_list": "f93e211dd857a0a4de52fd5c9a34898c287012e20ee2249e4ad74813323e339f",
    "package_block": "26858805418f066d9b426f2ee04748dc5d5f2a64f11f34f567ca66ba15794481",
    "page": "bd9e98c62ce37591e14dfa6f959024ad334accd923e9e2d5cfc04725c6d5fdb6",
    "frozen_labels": "37ddfe6572a01cc1ae7fcf6e740087e95432c4bfc5a584f28be863db9f2ac922",
    "frozen_events": "5d018a059938e25823b8612a6fcd09d61a3b9ccfad8a67dc486f2a1cf05625a6",
    "drift_list": "c89b3f2fc5eb5b19b9809448ab0ce195af55faf0b02e20d61e0648cf4c152160",
    "gold": "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86",
    "export": "ac5820f5bf38d9ca73b891b5c5a2efe3191b3bba2b51299da8935cb7c7196b30",
}
MAP_COLUMNS: tuple[str, ...] = ("pass2_id", "item_id", "source_id")
N_KAPPA = 100
# Протокол каппы (2026-10-17) и ответы (2026-10-19), WAVE2_DECISIONS.
CUTOFF_COMMIT = "9ea514f7dea7fd79c2ed66125473d9aae15649bd"
SECONDARY_CUTOFF = 1792185732                 # git show -s --format=%ct CUTOFF_COMMIT, UTC
BOOT_SEED, BOOT_B = 20261019, 2000
TOPIC_MIN_POSITIVE = 10
SENT_CATS: tuple[int, ...] = (-1, 0, 1)
REL_CATS: tuple[str, ...] = ("on_topic", "off_topic")
CS_CATS: tuple[str, ...] = ("yes", "no")
FOUR_CATS: tuple[str, ...] = ("-1", "0", "1", "off_topic")
TOPICS: tuple[str, ...] = tuple(t for t in H.TOPICS if t != "off_topic")
RESULTS_PATH: Path = PROJECT_ROOT / "logs" / "wave2" / "kappa_drift.json"


class KappaComputeError(ValueError):
    """Входы расчёта каппы или дрейфа не сходятся. / Есептеу кірістері сәйкес емес."""


class KappaMapError(ValueError):
    """Карта K2 не та или не читается: каппа не считается. / K2 картасы жарамсыз."""


class PreflightError(ValueError):
    """Проверка перед импортом не прошла; сообщение начинается с названия проверки."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_k2_map(sealed_dir: Path = SEALED_DIR, expected_sha256: str = K2_MAP_SHA256) -> pd.DataFrame:
    manifest_path = sealed_dir / cp.KAPPA_MANIFEST_NAME
    if not manifest_path.is_file():
        raise KappaMapError(f"нет манифеста пакета каппы ({manifest_path.name})")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KappaMapError(f"манифест пакета каппы не читается ({type(exc).__name__})") from exc
    name = manifest.get("pass2_map") if isinstance(manifest, dict) else None
    if name is None:
        raise KappaMapError("в манифесте нет pass2_map")
    expected_name = wl.PASS2_MAP_NAME.format(coder=cp.PASS2_CODER)
    if name != expected_name:
        raise KappaMapError(f"манифест называет карту {name!r}, ожидается {expected_name} в sealed/ "
                            f"(не backups/ и не другой каталог)")
    path = sealed_dir / name
    if not path.is_file():
        raise KappaMapError(f"нет файла карты {name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise KappaMapError(f"SHA-256 карты {digest[:16]}… ≠ записанному {expected_sha256[:16]}…: "
                            f"другая карта для каппы не используется")
    mapping = pd.read_parquet(io.BytesIO(raw))
    problems = []
    if tuple(mapping.columns) != MAP_COLUMNS:
        problems.append(f"колонки {list(mapping.columns)} ≠ {list(MAP_COLUMNS)}")
    elif (len(mapping) != N_KAPPA
          or mapping["pass2_id"].tolist() != [wl.PASS2_FORMAT.format(i) for i in range(1, N_KAPPA + 1)]
          or mapping["item_id"].duplicated().any() or mapping["source_id"].duplicated().any()):
        problems.append(f"нужно {N_KAPPA} строк K2-001…K2-{N_KAPPA:03d} без повторов item_id и source_id")
    if problems:
        raise KappaMapError("структура карты: " + "; ".join(problems))
    return mapping


def gold_at_commit(commit: str = GOLD_COMMIT, path: str = GOLD_GIT_PATH, expected: str = RECORDED["gold"],
                   repo: Path = PROJECT_ROOT) -> pd.DataFrame:
    """
    Золото дрейфа из git (blob коммита, не рабочий файл): SHA-256 прочитанных байтов = expected,
    иначе PreflightError. Таблица читается из тех же байтов.
    """
    proc = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{path}"], capture_output=True)
    if proc.returncode != 0:
        raise PreflightError(f"gold: git не отдал {commit}:{path}")
    digest = _sha(proc.stdout)
    if digest != expected:
        raise PreflightError(f"gold: SHA-256 {digest[:16]}… ≠ записанному {expected[:16]}…")
    return pd.read_parquet(io.BytesIO(proc.stdout))


def export_path(returns_dir: Path = RETURNS_DIR) -> Path:
    """Единственный файл экспорта в coder2_returns/ (отчёт импорта не считается). Имя не печатается."""
    files = [p for p in returns_dir.glob("*.json") if p.is_file() and p.name != IMPORT_REPORT_NAME] \
        if returns_dir.is_dir() else []
    if len(files) != 1:
        raise PreflightError(f"export: в {returns_dir.name}/ файлов экспорта {len(files)}, нужен ровно один")
    return files[0]


def preflight(sealed_dir: Path = SEALED_DIR, frozen_dir: Path = wl.LABELLING_DIR / wl.FROZEN_DIRNAME,
              record_path: Path = wl.FROZEN_RECORD_PATH, returns_dir: Path = RETURNS_DIR,
              recorded: dict[str, str] = RECORDED, repo: Path = PROJECT_ROOT) -> dict:
    """Все проверки перед импортом, по порядку; первая не прошедшая - PreflightError «<проверка>: причина»."""
    def require(ok: bool, check: str, why: str) -> None:
        if not ok:
            raise PreflightError(f"{check}: {why}")
        done.append(check)

    done: list[str] = []
    try:
        try:
            mapping = load_k2_map(sealed_dir, recorded["k2_map"])
        except KappaMapError as exc:
            raise PreflightError(f"k2_map: {exc}") from exc
        done.append("k2_map")
        kappa = json.loads((sealed_dir / bws.KAPPA_SEALED_NAME).read_text(encoding="utf-8"))
        require(bws.commitment(kappa["nonce"], sorted(mapping["source_id"])) == recorded["final_list"],
                "final_list", "итоговый список каппы (карта и соль) ≠ записанному хешу")
        manifest = json.loads((sealed_dir / cp.KAPPA_MANIFEST_NAME).read_text(encoding="utf-8"))
        require(manifest.get("package_sha256") == recorded["package_block"],
                "package_block", "хеш блока документов в манифесте ≠ записанному")
        page = sealed_dir / cp.PACKAGE_DIRNAME / cp.KAPPA_HTML_NAME
        raw_page = page.read_bytes()
        require(_sha(raw_page) == recorded["page"], "page", "SHA-256 страницы пакета ≠ записанному")
        require(cp.block_sha256(cp.extract_block(raw_page.decode("utf-8"), "items")) == recorded["package_block"],
                "page_block", "блок документов страницы ≠ записанному хешу пакета")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        require(wl.verify_frozen(frozen_dir, record_path), "frozen", "копии снимка не совпадают с записью снимка")
        require((record.get("labels_sha256"), record.get("events_sha256")) == (recorded["frozen_labels"],
                                                                               recorded["frozen_events"]),
                "frozen_record", "запись снимка ≠ хешам шага 1")
        drift = json.loads((sealed_dir / wl.DRIFT_SEALED_NAME).read_text(encoding="utf-8"))
        require(bws.commitment(drift["nonce"], drift["lines"]) == recorded["drift_list"],
                "drift_list", "запечатанный список дрейфа ≠ хешу pre-registration")
        gold_at_commit(expected=recorded["gold"], repo=repo)
        done.append("gold")
        export = export_path(returns_dir)
        require(_sha(export.read_bytes()) == recorded["export"], "export", "SHA-256 экспорта ≠ записанному")
    except PreflightError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        step = done[-1] if done else "начало"
        raise PreflightError(f"файл не читается после проверки {step}: {type(exc).__name__}") from exc
    return {"checks": done, "n_kappa": len(mapping), "n_drift": len(drift["lines"])}


# Статистики согласия
def _props(x: list, categories: tuple) -> dict:
    n = len(x)
    return {c: sum(v == c for v in x) / n for c in categories}


def agreement(a, b) -> float | None:
    """Доля документов с одинаковой категорией; пусто - None."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("разная длина")
    return None if not a else sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a, b, categories: tuple, weights: str | None = None) -> float | None:
    """κ Коэна по категориям categories (линейные веса - на их порядке, шкала -1/0/+1). Не определена (None):"""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("разная длина")
    if not a:
        return None
    pa, pb = _props(a, categories), _props(b, categories)
    if weights == "linear":
        idx = {c: i for i, c in enumerate(categories)}
        q = len(categories) - 1
        obs = sum(abs(idx[x] - idx[y]) / q for x, y in zip(a, b)) / len(a)
        exp = sum(pa[c] * pb[d] * abs(idx[c] - idx[d]) / q for c in categories for d in categories)
        return None if exp <= 1e-15 else 1 - obs / exp
    po = agreement(a, b)
    pe = sum(pa[c] * pb[c] for c in categories)
    return None if 1 - pe <= 1e-15 else (po - pe) / (1 - pe)


def gwet_ac1(a, b, categories: tuple) -> float | None:
    """AC1 Гвета (2008): p_e = Σ π_k(1 - π_k)/(q - 1), π_k - средняя доля категории у двоих. Пусто - None."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("разная длина")
    if not a:
        return None
    pa, pb = _props(a, categories), _props(b, categories)
    pis = [(pa[c] + pb[c]) / 2 for c in categories]
    pe = sum(pi * (1 - pi) for pi in pis) / (len(categories) - 1)
    po = agreement(a, b)
    return None if 1 - pe <= 1e-15 else (po - pe) / (1 - pe)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Точный интервал Клоппера-Пирсона для k из n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"k = {k}, n = {n}")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def _on_masks(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """on-topic у автора, у второго разметчика и у обоих (off_topic среди тем - off_topic)."""
    o_on = np.array(["off_topic" not in t for t in f["o_topics"]], dtype=bool)
    c_on = np.array(["off_topic" not in t for t in f["c_topics"]], dtype=bool)
    both = o_on & c_on
    return o_on, c_on, both


def eligible_topics(f: pd.DataFrame) -> list[str]:
    """Темы для κ: на документах, где оба on-topic, у одного из двоих >= TOPIC_MIN_POSITIVE положительных."""
    _, _, both = _on_masks(f)
    out = []
    for t in TOPICS:
        n_o = sum(t in x for x, m in zip(f["o_topics"], both) if m)
        n_c = sum(t in x for x, m in zip(f["c_topics"], both) if m)
        if max(n_o, n_c) >= TOPIC_MIN_POSITIVE:
            out.append(t)
    return out


def _pairs(f: pd.DataFrame, topics: list[str]) -> dict[str, tuple[list, list, tuple, str]]:
    """Для каждой статистики: значения автора, второго разметчика, категории и вид (kappa, linear, ac1)."""
    o_on, c_on, both = _on_masks(f)
    com = f["is_comment"].to_numpy(dtype=bool)
    rel_o = ["on_topic" if v else "off_topic" for v in o_on]
    rel_c = ["on_topic" if v else "off_topic" for v in c_on]
    so, sc = [int(v) for v in f["o_sent"]], [int(v) for v in f["c_sent"]]
    s_o = [v for v, m in zip(so, both) if m]
    s_c = [v for v, m in zip(sc, both) if m]
    cs_o = [v for v, m in zip(f["o_cs"], com) if m]
    cs_c = [v for v, m in zip(f["c_cs"], com) if m]
    four_o = [str(s) if on else "off_topic" for s, on in zip(so, o_on)]
    four_c = [str(s) if on else "off_topic" for s, on in zip(sc, c_on)]
    out = {"relevance": (rel_o, rel_c, REL_CATS, "kappa"), "relevance_ac1": (rel_o, rel_c, REL_CATS, "ac1"),
           "sentiment": (s_o, s_c, SENT_CATS, "kappa"), "sentiment_linear": (s_o, s_c, SENT_CATS, "linear"),
           "codeswitching": (cs_o, cs_c, CS_CATS, "kappa"), "codeswitching_ac1": (cs_o, cs_c, CS_CATS, "ac1"),
           "four_class": (four_o, four_c, FOUR_CATS, "kappa")}
    for t in topics:
        out[f"topic:{t}"] = ([t in x for x, m in zip(f["o_topics"], both) if m],
                             [t in x for x, m in zip(f["c_topics"], both) if m], (True, False), "kappa")
    return out


def _estimate(a: list, b: list, cats: tuple, kind: str) -> float | None:
    if kind == "ac1":
        return gwet_ac1(a, b, cats)
    return cohen_kappa(a, b, cats, weights="linear" if kind == "linear" else None)


def point_estimates(f: pd.DataFrame, topics: list[str]) -> dict[str, float | None]:
    """Только оценки всех статистик (для бутстрэпа): каждая - на своём подмножестве этого кадра."""
    return {name: _estimate(a, b, cats, kind) for name, (a, b, cats, kind) in _pairs(f, topics).items()}


def kappa_table(f: pd.DataFrame, topics: list[str]) -> dict[str, dict]:
    """Оценка, n, % согласия и доли категорий у каждого разметчика по каждой статистике популяции f."""
    out = {}
    for name, (a, b, cats, kind) in _pairs(f, topics).items():
        out[name] = {"kind": kind, "estimate": _estimate(a, b, cats, kind), "n": len(a), "agreement": agreement(a, b),
                     "prevalence": {"owner": {str(c): v for c, v in _props(a, cats).items()} if a else {},
                                    "coder2": {str(c): v for c, v in _props(b, cats).items()} if b else {}}}
    return out


def bootstrap(f: pd.DataFrame, topics: list[str], B: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, dict]:
    """
    Перцентильный бутстрэп: B повторов, документы популяции f с возвращением (rng.integers(0, n, n)), каждая
    статистика пересчитывается на своём подмножестве повтора. Неопределённые повторы считаются и исключаются.
    """
    rng = np.random.default_rng(seed)
    n = len(f)
    draws: dict[str, list[float]] = {}
    undefined: dict[str, int] = {}
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        est = point_estimates(f.iloc[ix], topics)
        for name, v in est.items():
            draws.setdefault(name, [])
            undefined.setdefault(name, 0)
            if v is None:
                undefined[name] += 1
                continue
            draws[name].append(v)
    out = {}
    for name, vals in draws.items():
        lo, hi = (np.quantile(vals, [0.025, 0.975]) if vals else (None, None))
        out[name] = {"lo": None if lo is None else float(lo), "hi": None if hi is None else float(hi),
                     "undefined": undefined[name], "defined": len(vals)}
    return out


def secondary_mask(first_save_t, cutoff: int = SECONDARY_CUTOFF) -> tuple[np.ndarray, int]:
    """Вторичная популяция: первое сохранение строго позже отсечки; без сохранения (NaN) - не входит, считается."""
    t = np.asarray(first_save_t, dtype=float)
    ok = np.isfinite(t)
    sec = ok & (t > cutoff)
    return sec, int((~ok).sum())


def cutoff_from_git(commit: str = CUTOFF_COMMIT, repo: Path = PROJECT_ROOT) -> int:
    """Время коммитера коммита-отсечки (Unix-секунды), как в протоколе: git show -s --format=%ct."""
    proc = subprocess.run(["git", "-C", str(repo), "show", "-s", "--format=%ct", commit], capture_output=True, text=True)
    if proc.returncode != 0:
        raise KappaComputeError(f"git не отдал время коммита {commit[:7]}")
    return int(proc.stdout.strip())


def kappa_report(f: pd.DataFrame, B: int = BOOT_B, seed: int = BOOT_SEED, cutoff: int = SECONDARY_CUTOFF) -> dict:
    """Первичная (все документы f) и вторичная (после отсечки) популяции: таблицы, интервалы, состав слоёв."""
    sec, missing = secondary_mask(f["first_save_t"], cutoff)
    topics = eligible_topics(f)
    out: dict = {"topics_kappa": topics, "missing_first_save": missing, "layers": {}}
    for pop, g in (("primary", f), ("secondary", f[sec])):
        g = g.reset_index(drop=True)
        tab = kappa_table(g, topics)
        boot = bootstrap(g, topics, B, seed) if len(g) else {}
        for name, row in tab.items():
            b = boot.get(name, {})
            row["ci"] = [b.get("lo"), b.get("hi")]
            row["undefined_resamples"] = b.get("undefined")
        _, _, both = _on_masks(g)
        descriptive = {t: {"owner": int(sum(t in x for x, m in zip(g["o_topics"], both) if m)),
                           "coder2": int(sum(t in x for x, m in zip(g["c_topics"], both) if m))}
                       for t in TOPICS if t not in topics}
        out[pop] = {"n_population": len(g), "statistics": tab, "topics_descriptive": descriptive,
                    "bootstrap": {"B": B, "seed": seed}}
        out["layers"][pop] = {str(k): int(v) for k, v in g["layer"].value_counts().sort_index().items()}
    return out


def first_save_times(event_lines) -> dict[str, float]:
    """Время первой разметки элемента: самое раннее событие save журнала (Unix-секунды, UTC)."""
    first: dict[str, float] = {}
    for line in event_lines:
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("event") == "save":
            t = float(e["t"])
            first[e["item"]] = min(first.get(e["item"], t), t)
    return first


def build_kappa_frame(mapping: pd.DataFrame, frozen: pd.DataFrame, coder2: pd.DataFrame, layers: dict,
                      first_save: dict) -> pd.DataFrame:
    """
    Кадр каппы в порядке карты: метки основного разметчика - строка снимка элемента W2 карты, метки второго - строка
    импорта с id K2 карты; слой - по документу карты; время - первое save элемента (нет - NaN).
    """
    fz = frozen.set_index(frozen["doc_id"].astype(str))
    ids = coder2["doc_id"].astype(str)
    if set(ids) != set(mapping["pass2_id"]) or ids.duplicated().any():
        raise KappaComputeError("id импорта ≠ id K2 карты")
    if not set(mapping["item_id"]) <= set(fz.index) or not set(mapping["source_id"]) <= set(layers):
        raise KappaComputeError("нет строки снимка или слоя для части документов карты")
    cz = coder2.set_index(coder2["doc_id"].astype(str)).loc[mapping["pass2_id"]]
    fz = fz.loc[mapping["item_id"]]
    return pd.DataFrame({
        "layer": [layers[s] for s in mapping["source_id"]],
        "is_comment": fz["is_comment"].astype(bool).to_numpy(),
        "first_save_t": [float(first_save.get(i, np.nan)) for i in mapping["item_id"]],
        "o_sent": [int(v) for v in fz["label_sentiment"]], "o_topics": [H.parse_topics(v) for v in fz["label_topic"]],
        "o_cs": [None if H.is_missing(v) else str(v) for v in fz["label_codeswitching"]],
        "c_sent": [int(v) for v in cz["label_sentiment"]], "c_topics": [H.parse_topics(v) for v in cz["label_topic"]],
        "c_cs": [None if H.is_missing(v) else str(v) for v in cz["label_codeswitching"]]})


# Дрейф / Дрейф
def drift_frame(frozen: pd.DataFrame, items: pd.DataFrame, gold: pd.DataFrame, sealed_lines) -> pd.DataFrame:
    """Пары «снимок волны 2 - золото» для документов дрейфа. Элементы дрейфа (kind = drift, по позиции) должны"""
    drift = items[items["kind"] == "drift"].sort_values("position")
    lines = [f"{s}\t{p}" for s, p in zip(drift["source_id"], drift["position"])]
    if lines != list(sealed_lines):
        raise KappaComputeError("элементы дрейфа не совпадают с запечатанным списком")
    fr = frozen.set_index(frozen["doc_id"].astype(str))
    gd = gold.set_index(gold["doc_id"].astype(str))
    missing = [i for i in drift["item_id"] if i not in fr.index] + [s for s in drift["source_id"] if s not in gd.index]
    if missing:
        raise KappaComputeError(f"нет {len(missing)} документов дрейфа в снимке или золоте")
    return pd.DataFrame({
        "o_sent": [H.to_int_or_none(fr.at[i, "label_sentiment"]) for i in drift["item_id"]],
        "o_topics": [H.parse_topics(fr.at[i, "label_topic"]) for i in drift["item_id"]],
        "g_sent": [H.to_int_or_none(gd.at[s, "label_sentiment"]) for s in drift["source_id"]],
        "g_topics": [H.parse_topics(gd.at[s, "label_topic"]) for s in drift["source_id"]]})


def drift_measures(d: pd.DataFrame) -> dict[str, dict]:
    """Четыре меры доли согласия с точным 95 % интервалом Клоппера-Пирсона; каппы нет."""
    o_on = np.array(["off_topic" not in t for t in d["o_topics"]], dtype=bool)
    g_on = np.array(["off_topic" not in t for t in d["g_topics"]], dtype=bool)
    both = o_on & g_on
    four_o = [str(s) if on else "off_topic" for s, on in zip(d["o_sent"], o_on)]
    four_g = [str(s) if on else "off_topic" for s, on in zip(d["g_sent"], g_on)]
    hits = {"relevance": list(o_on == g_on),
            "sentiment": [a == b for a, b, m in zip(d["o_sent"], d["g_sent"], both) if m],
            "four_class": [a == b for a, b in zip(four_o, four_g)],
            "topic_set": [set(a) == set(b) for a, b, m in zip(d["o_topics"], d["g_topics"], both) if m]}
    out = {}
    for name, h in hits.items():
        k, n = int(sum(h)), len(h)
        lo, hi = clopper_pearson(k, n) if n else (None, None)
        out[name] = {"k": k, "n": n, "share": k / n if n else None, "lo": lo, "hi": hi}
    return out


def run_import() -> dict:
    """preflight, затем импорт экспорта в coder2_returns/ (coder2_import). Возвращает только счётчики."""
    import coder2_import as ci
    preflight()
    report = ci.run_import(export_path(), SEALED_DIR / cp.PACKAGE_DIRNAME / cp.KAPPA_HTML_NAME, RETURNS_DIR / IMPORT_NAME)
    return {k: report[k] for k in ("rows_in", "rows_out", "comments", "posts", "nulls")}


def compute(B: int = BOOT_B, out_path: Path = RESULTS_PATH) -> dict:
    """
    Каппа и дрейф на настоящих данных: preflight; отсечка из git = записанной; импорт уже сделан; кадр каппы
    по карте; отчёт каппы; дрейф по снимку и золоту из git. Пишет out_path (только агрегаты; не перезаписывает).
    """
    import pyarrow.parquet as pq
    import relevance_v0 as rv
    from utils import atomic_write_json
    if out_path.exists():
        raise KappaComputeError(f"{out_path.name} уже есть — не перезаписывается")
    pf = preflight()
    cutoff = cutoff_from_git()
    if cutoff != SECONDARY_CUTOFF:
        raise KappaComputeError(f"отсечка из git {cutoff} ≠ записанной {SECONDARY_CUTOFF}")
    imported = RETURNS_DIR / IMPORT_NAME
    if not imported.is_file():
        raise KappaComputeError("импорт не сделан: сначала wave2_kappa.py import")
    mapping = load_k2_map()
    frozen_dir = wl.LABELLING_DIR / wl.FROZEN_DIRNAME
    frozen = pd.read_parquet(frozen_dir / wl.FROZEN_NAME)
    events = (frozen_dir / wl.FROZEN_EVENTS_NAME).read_text(encoding="utf-8").splitlines()
    coder2 = pd.read_parquet(imported)
    v5 = pq.read_table(wl.V5_PATH, columns=["doc_id", "actor_type"],
                       filters=[("doc_id", "in", mapping["source_id"].tolist())]).to_pandas()
    f = build_kappa_frame(mapping, frozen, coder2, dict(zip(v5["doc_id"], v5["actor_type"])), first_save_times(events))
    kap = kappa_report(f, B=B, cutoff=cutoff)
    items = pd.read_parquet(SEALED_DIR / wl.ITEMS_SEALED_NAME)
    sealed = json.loads((SEALED_DIR / wl.DRIFT_SEALED_NAME).read_text(encoding="utf-8"))
    drift = drift_measures(drift_frame(frozen, items, gold_at_commit(), sealed["lines"]))
    out = {"run_identity": rv.run_identity(), "rule": "docs/WAVE2_DECISIONS_2026-10-05.md (протокол каппы 2026-10-17, "
                                                         "ответы владельца 2026-10-19)",
           "preflight_checks": len(pf["checks"]), "secondary_cutoff": cutoff,
           "inputs": {"n_kappa": len(f), "comments": int(f["is_comment"].sum()), "posts": int((~f["is_comment"]).sum()),
                      "missing_first_save": kap["missing_first_save"], "n_drift": len(sealed["lines"]),
                      "nulls": {c: int(f[c].isna().sum()) for c in ("layer", "o_sent", "c_sent", "first_save_t")}},
           "kappa": kap, "drift": drift}
    atomic_write_json(out, out_path)
    return out


def format_totals(out: dict) -> str:
    """Итоговые таблицы для глаз: только агрегаты (без id, текстов и меток документов)."""
    def num(v, d=3):
        return "—" if v is None else f"{v:.{d}f}"
    lines = [f"Каппа (невзвешенная, на выборке каппы как она вытянута; не корпусная надёжность). "
             f"Документов {out['inputs']['n_kappa']} (комментариев {out['inputs']['comments']}, постов {out['inputs']['posts']}); "
             f"без события save: {out['inputs']['missing_first_save']}; темы с κ: {', '.join(out['kappa']['topics_kappa']) or 'нет'}"]
    for pop in ("primary", "secondary"):
        p = out["kappa"][pop]
        lines.append(f"\n{pop}: популяция {p['n_population']}; слои {out['kappa']['layers'][pop]}")
        lines.append("  статистика | оценка | 95 % CI | % согласия | n | неопр. повторов | доли: владелец / второй")
        for name, s in p["statistics"].items():
            prev = "; ".join(f"{c} {num(s['prevalence']['owner'].get(c), 2)}/{num(s['prevalence']['coder2'].get(c), 2)}"
                             for c in s["prevalence"]["owner"])
            lines.append(f"  {name} | {num(s['estimate'])} | [{num(s['ci'][0])}, {num(s['ci'][1])}] | "
                         f"{num(None if s['agreement'] is None else 100 * s['agreement'], 1)} | {s['n']} | "
                         f"{s['undefined_resamples']} | {prev}")
        if p["topics_descriptive"]:
            lines.append("  темы описательно (положительных: владелец / второй): "
                         + "; ".join(f"{t} {v['owner']}/{v['coder2']}" for t, v in p["topics_descriptive"].items()))
    lines.append(f"\nДрейф ({out['inputs']['n_drift']} документов; доля согласия, точный 95 % Клоппера–Пирсона):")
    for name, d in out["drift"].items():
        lines.append(f"  {name}: {d['k']} из {d['n']} = {num(d['share'])} [{num(d['lo'])}, {num(d['hi'])}]")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("command", choices=["verify-map", "preflight", "import", "compute"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "verify-map":
            mapping = load_k2_map()
            out = {"k2_map": "verified", "rows": len(mapping), "sha256": K2_MAP_SHA256[:16] + "…"}
        elif args.command == "preflight":
            res = preflight()
            out = {"preflight": "passed", "checks": len(res["checks"]), "n_kappa": res["n_kappa"], "n_drift": res["n_drift"]}
        elif args.command == "import":
            out = {"import": "done", **run_import()}
        else:
            print(format_totals(compute()))
            print(f"\nсводка: {RESULTS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
            return 0
    except (KappaMapError, PreflightError, KappaComputeError) as exc:
        print(f"остановлено: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
