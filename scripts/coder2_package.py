"""
Пакет второго разметчика для каппы (волна 2): офлайн-HTML K2-001...K2-100, калибровочный
HTML T-01...T-10 и HTML кодбука для PDF.
Екінші белгілеушінің пакеті: каппа, калибрлеу, кодбук.
  venv\\Scripts\\python scripts\\coder2_package.py guidelines --out <файл.html>
  venv\\Scripts\\python scripts\\coder2_package.py kappa --guidelines-pdf <файл.pdf>
  venv\\Scripts\\python scripts\\coder2_package.py calibration --guidelines-pdf <файл.pdf>
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import annotation_helpers as H
import build_wave2_sample as bws
import relevance_v0 as rv
import wave2_labelling as wl
from utils import atomic_write_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH: Path = Path(__file__).resolve().parent / "coder2_tool.html"
GUIDELINES_MD: Path = PROJECT_ROOT / "docs" / "annotation_guidelines.md"
TOOL_VERSION = "coder2-tool 1.0"
EXPORT_FORMAT = "sp-coder-labels"
EXPORT_FORMAT_VERSION = 1
KINDS: tuple[str, ...] = ("kappa", "calibration")
PACKAGE_IDS: dict[str, str] = {"kappa": "wave2-kappa-K2", "calibration": "wave2-calibration-T"}
TITLES: dict[str, str] = {"kappa": "Разметка K2 — второй разметчик", "calibration": "Калибровка T — совместное обучение"}
ITEM_KEYS: tuple[str, ...] = ("id", "text", "date", "word_count", "is_comment")
CALIB_ITEM_KEYS: tuple[str, ...] = (*ITEM_KEYS, "kind", "context")
PACKAGE_DIRNAME = "coder2_package"
KAPPA_HTML_NAME = "K2_labelling_tool.html"
KAPPA_MANIFEST_NAME = "coder2_package_manifest.json"
PASS2_CODER = "coder2"
CALIB_DIRNAME = "coder2_calibration"
CALIB_HTML_NAME = "T_calibration_tool.html"
CALIB_MANIFEST_NAME = "coder2_calibration_manifest.json"
GUIDELINES_PDF_NAME = "annotation_guidelines_v1.2.pdf"
CALIB_FORMAT = "T-{:02d}"
CALIB_SEED = 20261011
CALIB_N_ON = 5
CALIB_N_OFF = 5
SMI_RECORDED = 5            # пять «СМИ»-текстов золота
MAP_SCHEMA = pa.schema([("pass2_id", pa.string()), ("item_id", pa.string()), ("source_id", pa.string())])

# Копии констант annotation_ui.py: модуль при импорте запускает Streamlit. Равенство
# исходнику проверяет tests/test_coder2_package.py (P4).
SENT_LABELS = {1: "⊕ Позитив (+1)", 0: "○ Нейтрал (0)", -1: "⊖ Негатив (−1)"}
CONF_LABELS = {1: "1 — low", 2: "2 — med", 3: "3 — high"}
CS_LABELS = {"yes": "Да — есть code-switching", "no": "Нет code-switching"}
SAVE_LABEL = "Сохранить и далее →"

# R2 проверки v1.1 (scratch r1.py сессии 2026-09-29): жалоба на ошибку СМИ, не gov.
# «СМИ»-пятёрка - тексты, где из R2 срабатывает только сми\b: под RE2 их не было.
R2_PATTERN = re.compile(r"опечат|ошиб|исправьте|неправильн|неверн|перепута|қате|журналист|редакц|админ|сми\b|"
                        r"typo|mistake|error", re.I)
R2_WITHOUT_SMI = re.compile(r"опечат|ошиб|исправьте|неправильн|неверн|перепута|қате|журналист|редакц|админ|"
                            r"typo|mistake|error", re.I)

# Примеры кодбука для калибровки: текст дословно из docs/annotation_guidelines.md (v1.2).
# В пуле калибровки нет +1 и нет on-topic документов government, поэтому они даны здесь.
CODEBOOK_EXAMPLES: tuple[dict, ...] = (
    {"id": "EX-1", "text": 'Министр: "Новый закон даст 2000 рабочих мест"',
     "context": "Пример кодбука (не документ корпуса). Пост в канале госоргана; в кавычках — прямая речь "
                "должностного лица этого органа.",
     "sentiment": 1, "topics": None, "topic_note": "Тема для этого примера в кодбуке не задана.",
     "section": "§3.3 (v1.2), §2.1",
     "explanation": "В канале госоргана прямая речь его должностного лица — позиция самого канала; она "
                    "размечается по оценке, выраженной в речи. Названа польза для людей («даст 2000 рабочих "
                    "мест») → +1. Речь экспертов, депутатов, бизнеса и иностранных должностных лиц в таком "
                    "канале — по общему правилу: без оценки автора поста → 0."},
    {"id": "EX-2", "text": "Правительство поручило построить завод",
     "context": "Пример кодбука (не документ корпуса). Пост в канале госоргана: поручение.",
     "sentiment": 0, "topics": None, "topic_note": "Тема для этого примера в кодбуке не задана.",
     "section": "§2.1, §3.6",
     "explanation": "Голое поручение или план, о котором просто сообщается, → 0. Если в тексте названа польза "
                    "(«…это даст 2000 рабочих мест») → +1."},
    {"id": "EX-3", "text": "Базалық мөлшерлемені төмендету дұрыс шешім",
     "context": "Пример кодбука (не документ корпуса). Текст на казахском.",
     "sentiment": 1, "topics": ["policy_rate"],
     "topic_note": "Тема — по таблице §4 (policy_rate — базовая ставка Нацбанка); в самом примере кодбука "
                   "тема не указана.",
     "section": "§2.1, §4",
     "explanation": "«Дұрыс шешім» (правильное решение) — одобрение меры → +1."},
)


# Конфигурация и блоки данных
def hotkey_actions(mapping: dict[str, str]) -> dict[str, list]:
    """BLIND_HOTKEYS (клавиша -> ключ кнопки) -> клавиша -> [поле, значение]."""
    fields = {"sentiment": "sentiment", "confidence": "confidence", "cs": "codeswitching"}
    out: dict[str, list] = {}
    for key, button in mapping.items():
        if button == "nav_save":
            out[key] = ["save", None]
            continue
        m = re.fullmatch(r"btn_w_(sentiment|confidence|cs)_(.+)", button)
        if not m:
            raise ValueError(f"клавиша {key!r}: неизвестная кнопка {button!r}")
        field = fields[m.group(1)]
        out[key] = [field, m.group(2) if field == "codeswitching" else int(m.group(2))]
    return out


def tool_config(kind: str) -> dict:
    """Конфигурация инструмента, встроенная в HTML. / HTML-ге енгізілген баптау."""
    if kind not in KINDS:
        raise ValueError(f"вид пакета {kind!r}: допустимо {KINDS}")
    return {"kind": kind, "tool_version": TOOL_VERSION, "package_id": PACKAGE_IDS[kind], "title": TITLES[kind],
            "export_format": EXPORT_FORMAT, "export_format_version": EXPORT_FORMAT_VERSION,
            "topics": list(H.TOPICS), "topic_labels": dict(H.TOPIC_LABELS_RU),
            "sentiment_order": list(SENT_LABELS), "sentiment_labels": {str(k): v for k, v in SENT_LABELS.items()},
            "confidence_order": list(CONF_LABELS), "confidence_labels": {str(k): v for k, v in CONF_LABELS.items()},
            "cs_labels": dict(CS_LABELS), "save_label": SAVE_LABEL, "hotkeys": hotkey_actions(H.BLIND_HOTKEYS)}


def data_block(obj) -> str:
    """
    JSON для <script type="application/json">: компактный, «<» -> \\u003c (никакой
    «</script>» или «<!--» в тексте не закроет блок); CR и NUL json экранирует сам.
    """
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def block_sha256(block: str) -> str:
    """Хэш пакета: SHA-256 UTF-8 байтов блока документов (так же считает HTML)."""
    return hashlib.sha256(block.encode("utf-8")).hexdigest()


def extract_block(page: str, name: str) -> str:
    """Текст блока <script type="application/json" id=name>; ровно один, иначе ValueError."""
    found = re.findall(r'<script type="application/json" id="' + re.escape(name) + r'">(.*?)</script>', page,
                       flags=re.DOTALL)
    if len(found) != 1:
        raise ValueError(f"блок {name!r}: найдено {len(found)}, нужен ровно один")
    return found[0]


def package_items(rows: pd.DataFrame) -> list[dict]:
    """Строки второго прохода (doc_id = K2-NNN) -> документы пакета: только ITEM_KEYS."""
    out = []
    for row in rows.to_dict("records"):
        if H.is_missing(row.get("text")) or not str(row["text"]).strip():
            raise ValueError(f"{row.get('doc_id')}: нет текста")
        full = {**row, "id": str(row["doc_id"]), "text": str(row["text"]),
                "date": "" if H.is_missing(row.get("date")) else str(row["date"]),
                "word_count": int(row["word_count"]), "is_comment": bool(row["is_comment"])}
        out.append({k: full[k] for k in ITEM_KEYS})
    return out


def render_html(kind: str, items: list[dict], answers: dict | None = None) -> str:
    """Самодостаточный HTML инструмента: шаблон + конфигурация + документы (+ ответы)."""
    if kind not in KINDS:
        raise ValueError(f"вид пакета {kind!r}: допустимо {KINDS}")
    if not items:
        raise ValueError("пустой пакет")
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("повтор id в пакете")
    if kind == "kappa" and answers is not None:
        raise ValueError("у пакета каппы ответов нет")
    if kind == "calibration" and (answers is None or set(answers) != set(ids)):
        raise ValueError("калибровка: ответ нужен для каждого документа")
    template = TEMPLATE_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    values = {"TITLE": html_lib.escape(TITLES[kind]), "CONFIG": data_block(tool_config(kind)),
              "ITEMS": data_block(items), "ANSWERS": data_block(answers)}
    for name in values:
        if template.count(f"__{name}__") != 1:
            raise ValueError(f"шаблон: метка __{name}__ должна встречаться ровно один раз")
    # Одна подстановка за проход: текст документа с «__ANSWERS__» не подменяется.
    return re.sub(r"__(TITLE|CONFIG|ITEMS|ANSWERS)__", lambda m: values[m.group(1)], template)


def write_once(content: str | bytes, path: Path) -> str:
    """Записать файл пакета. Тот же контент - «unchanged», другой - отказ: пересланный"""
    data = content.encode("utf-8") if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise SystemExit(f"{path}: уже есть другой файл — пакет не перезаписывается")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return "written"


def verify_commitment(sealed: dict, key: str, registered: str) -> bool:
    """Запечатанный список (с солью) сходится с SHA-256 из pre-registration."""
    return bws.commitment(sealed["nonce"], list(sealed[key])) == registered


# Каппа / Каппа
def kappa_rows(labelling: pd.DataFrame, items: pd.DataFrame, kappa_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Строки K2-NNN и соответствие K2 -> W2 -> документ (wave2_labelling.kappa_pass2)."""
    return wl.kappa_pass2(labelling, items, kappa_ids)


# Калибровка / Калибрлеу
def smi_only(frame: pd.DataFrame) -> np.ndarray:
    """«СМИ»-тексты аудита RE2: не gov, из шаблона R2 срабатывает только сми\\b (модуль re)."""
    text = frame["text"].fillna("").astype(str).tolist()
    nongov = (frame["actor_type"] != "government").to_numpy(dtype=bool)
    return nongov & wl.matches(text, R2_PATTERN) & ~wl.matches(text, R2_WITHOUT_SMI)


def calibration_flags(gold: pd.DataFrame, drift_ids: set[str], listed: set[str]) -> pd.DataFrame:
    """Признаки исключения из пула калибровки (True - исключён). / Шығару белгілері."""
    flags = pd.DataFrame({"drift": gold["doc_id"].isin(set(drift_ids)).to_numpy(), "smi_only": smi_only(gold)},
                         index=gold.index)
    return pd.concat([flags, wl.drift_touched(gold, set(listed))], axis=1)


def select_calibration(gold: pd.DataFrame, flags: pd.DataFrame, seed: int = CALIB_SEED,
                       n_on: int = CALIB_N_ON, n_off: int = CALIB_N_OFF) -> list[str]:
    """
    n_on on-topic и n_off off-topic из пула простой случайной выборкой по uuid; порядок
    показа - перестановка тем же генератором. Пул бос емес болса - таңдау.
    """
    pool = gold[~flags.any(axis=1).to_numpy()]
    on = (pool["label_topic"].map(wl.gold_topic) != "off_topic").to_numpy()
    pool_on, pool_off = pool[on].sort_values("doc_id"), pool[~on].sort_values("doc_id")
    if len(pool_on) < n_on or len(pool_off) < n_off:
        raise ValueError(f"пул мал: on-topic {len(pool_on)} < {n_on} или off-topic {len(pool_off)} < {n_off}")
    rng = np.random.default_rng(seed)
    chosen = (pool_on["doc_id"].iloc[sorted(rng.choice(len(pool_on), n_on, replace=False))].tolist()
              + pool_off["doc_id"].iloc[sorted(rng.choice(len(pool_off), n_off, replace=False))].tolist())
    return [chosen[i] for i in rng.permutation(len(chosen))]


def checked_calibration(gold: pd.DataFrame, drift_ids: set[str], listed: set[str], kappa_ids: set[str],
                        seed: int = CALIB_SEED, n_on: int = CALIB_N_ON, n_off: int = CALIB_N_OFF) -> list[str]:
    """Отбор и проверка после него - не по флагам отбора, а заново по каждому списку."""
    selected = select_calibration(gold, calibration_flags(gold, drift_ids, listed), seed, n_on, n_off)
    sel = gold.set_index("doc_id").loc[selected].reset_index()
    rereview = {d for d, _ in bws.REREVIEW}
    touched = wl.drift_touched(sel, set(listed)).drop(columns=["T1_list", "T2_rereview"])
    counts = {"дрейф": int(sel["doc_id"].isin(set(drift_ids)).sum()),
              "списки v1.1": int(sel["doc_id"].isin(set(listed)).sum()),
              "re-review": int(sel["doc_id_v3"].isin(rereview).sum()),
              "«СМИ»": int(smi_only(sel).sum()), "(a)–(e)": int(touched.any(axis=1).sum()),
              "каппа": int(sel["doc_id_v3"].isin(set(kappa_ids)).sum()),
              "повторы": len(selected) - len(set(selected))}
    bad = {k: v for k, v in counts.items() if v}
    if bad:
        raise RuntimeError(f"калибровка задевает исключённые документы: {bad}")
    return selected


def calibration_payload(gold: pd.DataFrame, selected: list[str]) -> tuple[list[dict], dict]:
    """Документы калибровки (примеры кодбука, затем T-01...) и ответы к ним."""
    items: list[dict] = []
    answers: dict[str, dict] = {}
    for e in CODEBOOK_EXAMPLES:
        items.append({"id": e["id"], "text": e["text"], "date": "", "word_count": len(e["text"].split()),
                      "is_comment": False, "kind": "example", "context": e["context"]})
        answers[e["id"]] = {"source": "codebook", "sentiment": e["sentiment"], "topics": e["topics"],
                            "topic_note": e["topic_note"], "section": e["section"], "explanation": e["explanation"]}
    g = gold.set_index("doc_id")
    for i, uuid in enumerate(selected):
        r = g.loc[uuid]
        if H.is_missing(r["text"]):
            raise ValueError(f"{CALIB_FORMAT.format(i + 1)}: нет текста")
        tid = CALIB_FORMAT.format(i + 1)
        items.append({"id": tid, "text": str(r["text"]), "date": wl.display_date(r["date"], "full"),
                      "word_count": int(r["word_count"]), "is_comment": str(r["doc_id_v3"]).startswith("tgcomment_"),
                      "kind": "gold", "context": ""})
        answers[tid] = {"source": "gold", "sentiment": int(r["label_sentiment"]),
                        "topics": H.parse_topics(r["label_topic"]), "topic_note": "", "section": "",
                        "explanation": ""}
    return items, answers


# Кодбук для PDF
GUIDELINES_CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111;
       max-width: 180mm; margin: 0 auto; }
h1 { font-size: 17pt; } h2 { font-size: 13.5pt; margin-top: 1.4em; } h3 { font-size: 11.5pt; }
h1, h2, h3 { page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 0.6em 0; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 3px 6px; vertical-align: top; text-align: left; }
th { background: #eee; }
blockquote { margin: 0.6em 0; padding: 0.2em 0.9em; border-left: 3px solid #999; color: #333; }
code { font-family: Consolas, monospace; font-size: 9.5pt; background: #f2f2f2; padding: 0 2px; }
hr { border: 0; border-top: 1px solid #bbb; }
"""


def guidelines_html(md_text: str) -> str:
    """docs/annotation_guidelines.md -> HTML для печати в PDF (markdown-it-py, таблицы)."""
    from markdown_it import MarkdownIt
    body = MarkdownIt("commonmark").enable("table").render(md_text)
    return ("<!doctype html>\n<html lang=\"ru\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<title>Annotation Guidelines v1.2</title>\n<style>" + GUIDELINES_CSS + "</style>\n</head>\n<body>\n"
            + body + "</body>\n</html>\n")


# Команды / Командалар
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sealed(out_dir: Path, name: str, key: str, registered_key: str) -> dict:
    """Запечатанный список, сверенный с pre-registration; не сходится - отказ."""
    prereg = json.loads((out_dir / bws.PREREG_PATH.name).read_text(encoding="utf-8"))
    sealed = json.loads((out_dir / bws.SEALED_DIRNAME / name).read_text(encoding="utf-8"))
    if not verify_commitment(sealed, key, prereg[registered_key]["sha256"]):
        raise SystemExit(f"{name}: хэш не сходится с {bws.PREREG_PATH.name} — список не тот, что зарегистрирован")
    return sealed


def copy_pdf(pdf: Path | None, target_dir: Path) -> str | None:
    """PDF кодбука в каталог пакета (запись один раз); его SHA-256 - в манифест."""
    if pdf is None:
        return None
    if not pdf.is_file():
        raise SystemExit(f"{pdf}: нет файла PDF")
    write_once(pdf.read_bytes(), target_dir / GUIDELINES_PDF_NAME)
    return file_sha256(target_dir / GUIDELINES_PDF_NAME)


def write_map(mapping: pd.DataFrame, path: Path) -> None:
    """Соответствие K2 -> W2 -> документ в sealed/: один раз; повтор - только тот же."""
    if path.exists():
        if not pd.read_parquet(path).equals(mapping.reset_index(drop=True)):
            raise SystemExit(f"{path.name}: уже есть другое соответствие K2")
        return
    bws.write_parquet_checked(mapping.reset_index(drop=True), path, MAP_SCHEMA)


def report_checks(checks: dict[str, bool]) -> None:
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    failed = [n for n, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"проверки сборки не пройдены: {failed}")


def run_kappa(out_dir: Path, pdf: Path | None) -> int:
    """Пакет каппы в sealed/coder2_package/. Печатает только счётчики."""
    sealed_dir = out_dir / bws.SEALED_DIRNAME
    prereg = json.loads((out_dir / bws.PREREG_PATH.name).read_text(encoding="utf-8"))
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    labelling = pd.read_parquet(out_dir / "labelling" / wl.LABELLING_NAME)
    items = pd.read_parquet(sealed_dir / wl.ITEMS_SEALED_NAME)
    rows, mapping = kappa_rows(labelling, items, kappa["doc_ids"])
    pkg = package_items(rows)
    page = render_html("kappa", pkg)
    block = extract_block(page, "items")
    pos = items.set_index("item_id").loc[mapping["item_id"], "position"].to_numpy()
    first = labelling.set_index("doc_id").loc[mapping["item_id"]]
    lang = pq.read_table(wl.V5_PATH, columns=["doc_id", "language", "source"],
                         filters=[("doc_id", "in", mapping["source_id"].tolist())]).to_pandas().set_index("doc_id")
    lang = lang.loc[mapping["source_id"]]
    is_comment = np.array([it["is_comment"] for it in pkg])
    checks = {
        f"список каппы = зарегистрированному, n = {prereg['kappa']['n']}": len(pkg) == prereg["kappa"]["n"] == 100,
        "id K2-001…K2-100 подряд": [it["id"] for it in pkg] == [wl.PASS2_FORMAT.format(i) for i in range(1, 101)],
        "порядок = относительному порядку разметки волны 2": bool((np.diff(pos) > 0).all()),
        "текст, дата, длина = файлу разметки": (
            [it["text"] for it in pkg] == first["text"].tolist() and [it["date"] for it in pkg] == first["date"].tolist()
            and [it["word_count"] for it in pkg] == first["word_count"].astype(int).tolist()),
        "в документах только ключи ITEM_KEYS": all(tuple(it) == ITEM_KEYS for it in pkg),
        "в HTML нет W2-id": re.search(r"W2-\d{4}", page) is None,
        "в HTML нет корпусных doc_id каппы": not any(s in page for s in mapping["source_id"]),
        "блок документов извлекается без потерь": json.loads(block) == pkg,
        "комментарий по файлу разметки = по v5": bool((is_comment == (lang["source"] == "telegram_comment")
                                                        .to_numpy()).all()),
    }
    report_checks(checks)
    package_dir = sealed_dir / PACKAGE_DIRNAME
    html_path = package_dir / KAPPA_HTML_NAME
    status = write_once(page, html_path)
    pdf_sha = copy_pdf(pdf, package_dir)
    write_map(mapping, sealed_dir / wl.PASS2_MAP_NAME.format(coder=PASS2_CODER))
    counts = {"language": {str(k): int(v) for k, v in lang["language"].value_counts().items()},
              "comments": int(is_comment.sum()), "posts": int((~is_comment).sum())}
    atomic_write_json({"tool_version": TOOL_VERSION, "package_id": PACKAGE_IDS["kappa"],
                       "package_sha256": block_sha256(block), "html_file": html_path.name,
                       "html_sha256": file_sha256(html_path), "n": len(pkg),
                       "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "run_identity": rv.run_identity(), "kappa_registration_sha256": prereg["kappa"]["sha256"],
                       "pass2_map": wl.PASS2_MAP_NAME.format(coder=PASS2_CODER),
                       "guidelines_md_sha256": file_sha256(GUIDELINES_MD), "guidelines_pdf_sha256": pdf_sha,
                       "counts": counts, "checks": checks}, sealed_dir / KAPPA_MANIFEST_NAME)
    print(json.dumps({"html": f"{html_path.relative_to(PROJECT_ROOT).as_posix()} ({status})",
                      "pdf": pdf_sha and (package_dir / GUIDELINES_PDF_NAME).relative_to(PROJECT_ROOT).as_posix(),
                      "package_sha256": block_sha256(block)[:16] + "…", **counts}, ensure_ascii=False, indent=2))
    return 0


def run_calibration(out_dir: Path, pdf: Path | None) -> int:
    """Калибровочный HTML в wave2/coder2_calibration/; манифест рядом с каталогом."""
    drift = read_sealed(out_dir, wl.DRIFT_SEALED_NAME, "lines", "drift")
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    drift_ids = {line.split("\t")[0] for line in drift["lines"]}
    gold = wl.load_gold()
    listed = wl.listed_gold_ids()
    flags = calibration_flags(gold, drift_ids, listed)
    selected = checked_calibration(gold, drift_ids, listed, set(kappa["doc_ids"]))
    items, answers = calibration_payload(gold, selected)
    page = render_html("calibration", items, answers)
    sel = gold.set_index("doc_id").loc[selected]
    on = (sel["label_topic"].map(wl.gold_topic) != "off_topic").to_numpy()
    checks = {f"«СМИ»-текстов в золоте = {SMI_RECORDED} (RE2_AUDIT)": int(flags["smi_only"].sum()) == SMI_RECORDED,
              f"документов дрейфа найдено в золоте = {len(drift_ids)}": int(flags["drift"].sum()) == len(drift_ids),
              "5 on-topic + 5 off-topic": int(on.sum()) == CALIB_N_ON and int((~on).sum()) == CALIB_N_OFF,
              "в HTML нет uuid и doc_id_v3 золота": not any(s in page for s in [*selected, *sel["doc_id_v3"]])}
    report_checks(checks)
    calib_dir = out_dir / CALIB_DIRNAME
    html_path = calib_dir / CALIB_HTML_NAME
    status = write_once(page, html_path)
    pdf_sha = copy_pdf(pdf, calib_dir)
    pool = ~flags.any(axis=1).to_numpy()
    pool_on = (gold["label_topic"].map(wl.gold_topic) != "off_topic").to_numpy() & pool

    def counts(series) -> dict:
        return {str(k): int(v) for k, v in series.value_counts().items()}
    summary = {"pool": int(pool.sum()), "pool_on_topic": int(pool_on.sum()), "selected": len(selected),
               "on_topic": int(on.sum()), "layer": counts(sel["actor_type"]), "language": counts(sel["language"]),
               "sentiment": counts(sel["label_sentiment"]), "comments": int(sel["doc_id_v3"].str.startswith(
                   "tgcomment_").sum()), "codebook_examples": len(CODEBOOK_EXAMPLES)}
    atomic_write_json({"tool_version": TOOL_VERSION, "package_id": PACKAGE_IDS["calibration"],
                       "package_sha256": block_sha256(extract_block(page, "items")), "html_file": html_path.name,
                       "html_sha256": file_sha256(html_path), "seed": CALIB_SEED,
                       "rule": "docs/WAVE2_DECISIONS_2026-10-05.md (калибровка второго разметчика)",
                       "excluded": {c: int(flags[c].sum()) for c in flags.columns},
                       "selected_gold_uuid_in_T_order": selected,
                       "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "run_identity": rv.run_identity(), "guidelines_pdf_sha256": pdf_sha, "summary": summary,
                       "checks": checks}, out_dir / CALIB_MANIFEST_NAME)
    print(json.dumps({"html": f"{html_path.relative_to(PROJECT_ROOT).as_posix()} ({status})", **summary},
                     ensure_ascii=False, indent=2))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("guidelines", help="HTML кодбука для печати в PDF")
    g.add_argument("--out", type=Path, required=True)
    for name, help_text in (("kappa", "пакет каппы в sealed/coder2_package/"),
                            ("calibration", "калибровочный HTML в wave2/coder2_calibration/")):
        c = sub.add_parser(name, help=help_text)
        c.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
        c.add_argument("--guidelines-pdf", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "guidelines":
        write_once(guidelines_html(GUIDELINES_MD.read_text(encoding="utf-8")), args.out)
        print(args.out)
        return 0
    if args.command == "kappa":
        return run_kappa(args.out_dir, args.guidelines_pdf)
    return run_calibration(args.out_dir, args.guidelines_pdf)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
