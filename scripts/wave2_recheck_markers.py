"""
Кандидаты для перепроверки после волны 2 (решения 2026-10-16): тег #ирония,
тег OFFICIAL_QUOTE и тема fuel (возврат к объёму v1.1). Печатает только id - без
слоя, каппы и дрейфа. Списки маркеров зафиксированы здесь до первого запуска.
Толқын 2-ден кейінгі тексеру: тек id басып шығарады.
  venv\\Scripts\\python scripts\\wave2_recheck_markers.py irony [--all] [--out <csv>]
  venv\\Scripts\\python scripts\\wave2_recheck_markers.py official [--out <csv>]
  venv\\Scripts\\python scripts\\wave2_recheck_markers.py fuel [--out <csv>]
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import annotation_helpers as H
import wave2_labelling as wl
import parquet_io as pio

IRONY_BOUNDARY = "W2-0718"     # первый неразмеченный документ 2026-10-16 20:29 (Астана)
FLAGS = re.IGNORECASE

# Ирония: смех-скобки, эмодзи, устойчивые обороты RU/KZ, оценочное слово в кавычках.
IRONY_MARKERS: dict[str, re.Pattern] = {
    "скобки": re.compile(r"\){3,}"),
    "эмодзи": re.compile("[\U0001F923\U0001F602\U0001F606\U0001F605\U0001F643\U0001F60F\U0001F921\U0001F44F]"),
    "обороты_ru": re.compile(r"\b(ну\s+конечно|ну\s+да|конечно\s+же|ага|как\s+же|браво|гениальн\w*|молодцы|"
                             r"вот\s+это\s+да|спасибо\s+(родному|нашему|любимому|дорогому))\b", FLAGS),
    "обороты_kz": re.compile(r"\b(әрине|иә\s*,?\s*иә|керемет|жарайсыңдар|"
                             r"рахмет\s+(үкіметке|әкімге|министрге|депутаттарға))\b", FLAGS),
    "оценка_в_кавычках": re.compile(r"[«\"„“]\s*(успешн|стабильн|рекордн|эффективн|забот|реформ|честн|прозрачн|"
                                    r"справедлив|развит|улучшен|доступн|социальн|модернизац|оптимизац|народн|"
                                    r"тұрақты|табысты|тиімді|әділ)\w*[^«»\"„“”\n]{0,40}[»\"“”]", FLAGS),
}

# Приписанная речь: глаголы речи RU/KZ (список критерия (e) правила дрейфа и дополнения),
# «по словам / по мнению», должность с двоеточием или тире перед кавычкой.
OFFICIAL_MARKERS: dict[str, re.Pattern] = {
    "глаголы_ru": re.compile(r"\b(заявил[аи]?|отметил[аи]?|подчеркнул[аи]?|сообщил[аи]?|сказал[аи]?|"
                             r"пояснил[аи]?|добавил[аи]?|указал[аи]?|напомнил[аи]?|акцентировал[аи]?|"
                             r"считает|считают|уверен[аы]?)\b", FLAGS),
    "по_словам": re.compile(r"\bпо\s+(его\s+|её\s+|ее\s+|их\s+)?(словам|мнению)\b", FLAGS),
    "глаголы_kz": re.compile(r"\b(мәлімдеді|атап\s+өтті|атап\s+көрсетті|баса\s+айтты|деді|дейді|айтты|айтады|"
                             r"сөзінше|пікірінше|жеткізді|түсіндірді|мәлім\s+етті|хабарлады)\b", FLAGS),
    "должность_цитата": re.compile(r"\b(министр\w*|вице-министр\w*|аким\w*|әкім\w*|премьер\w*|президент\w*|"
                                   r"председател\w*|төраға\w*)[^.\n]{0,60}[:—–]\s*[«\"„]", FLAGS),
    # Выбор автора 2026-10-17: любые кавычки (в золоте - все 41 документ критерия (e) дрейфа).
    "кавычки": re.compile("[«»\"„“”]"),
}

# fuel (объём v1.1): термин топлива И термин цены или скидки в одном документе.
FUEL_TERMS = re.compile(r"\b(дизтоплив\w*|дизельн\w*\s+топлив\w*|гсм|бензин\w*|соляр\w*|жанармай\w*|отын\w*)\b",
                        FLAGS)
PRICE_TERMS = re.compile(r"\b(цен(а|ы|е|у|ой|ою|ам|ами|ах)?|стоимост\w*|льготн\w*|удешевл\w*|баға\w*|арзан\w*|"
                         r"жеңілдік\w*)\b|тенге\s+за\s+литр", FLAGS)
KNOWN_GOLD_FUEL: tuple[str, ...] = ("4130947f", "d6835092", "05bd6ed8")   # кандидаты перепроверки v1.1


def texts_of(frame: pd.DataFrame) -> list[str]:
    return ["" if H.is_missing(t) else str(t) for t in frame["text"]]


def any_marker(texts: list[str], markers: dict[str, re.Pattern]) -> np.ndarray:
    """Документ - кандидат, если сработал хотя бы один маркер (модуль re)."""
    out = np.zeros(len(texts), dtype=bool)
    for pattern in markers.values():
        out |= wl.matches(texts, pattern)
    return out


def labelled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["label_sentiment"].notna()]


def require_complete(labelling: pd.DataFrame) -> None:
    """Волна 2 закончена: размечен каждый документ файла разметки. Иначе - отказ."""
    left = int(labelling["label_sentiment"].isna().sum())
    if left or labelling.empty:
        raise SystemExit(f"волна 2 не закончена (не размечено {left}): списки строятся только после неё")


def irony_ids(labelling: pd.DataFrame, before: str | None = IRONY_BOUNDARY) -> list[str]:
    """Размеченные документы волны 2 с маркером иронии; before - только id раньше границы."""
    frame = labelled(labelling)
    if before is not None:
        frame = frame[frame["doc_id"].astype(str) < before]
    return frame.loc[any_marker(texts_of(frame), IRONY_MARKERS), "doc_id"].astype(str).tolist()


def on_topic(frame: pd.DataFrame) -> np.ndarray:
    """Метка автора on-topic: off_topic нет среди тем."""
    return np.array(["off_topic" not in H.parse_topics(v) for v in frame["label_topic"]], dtype=bool)


def official_ids(labelling: pd.DataFrame) -> list[str]:
    """
    Размеченные on-topic документы с маркером приписанной речи (решение
    2026-10-17: у off_topic тональность не оценивается, тег там не нужен).
    """
    frame = labelled(labelling)
    frame = frame[on_topic(frame)]
    return frame.loc[any_marker(texts_of(frame), OFFICIAL_MARKERS), "doc_id"].astype(str).tolist()


def fuel_mask(frame: pd.DataFrame) -> np.ndarray:
    """Тема other, и в тексте есть термин топлива и термин цены (модуль re)."""
    texts = texts_of(frame)
    other = np.array(["other" in H.parse_topics(v) for v in frame["label_topic"]], dtype=bool)
    return other & wl.matches(texts, FUEL_TERMS) & wl.matches(texts, PRICE_TERMS)


def fuel_ids(frame: pd.DataFrame) -> list[str]:
    frame = labelled(frame)
    return frame.loc[fuel_mask(frame), "doc_id"].astype(str).tolist()


def write_ids(ids: list[str], out: Path | None) -> None:
    for i in ids:
        print(i)
    if out is not None:
        if out.exists():
            raise SystemExit(f"{out}: уже есть — не перезаписывается")
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id"])
            writer.writerows([[i] for i in ids])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("command", choices=["irony", "official", "fuel"])
    p.add_argument("--all", action="store_true", help="irony: все размеченные, без границы")
    p.add_argument("--out", type=Path, default=None, help="CSV с колонкой id (новый файл)")
    p.add_argument("--labelling", type=Path, default=wl.LABELLING_DIR / wl.LABELLING_NAME)
    p.add_argument("--gold", type=Path, default=wl.GOLD_PATH)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labelling = pio.read_parquet(args.labelling, columns=["doc_id", "text", "label_sentiment", "label_topic"])
    require_complete(labelling)
    if args.command == "irony":
        ids = irony_ids(labelling, None if args.all else IRONY_BOUNDARY)
    elif args.command == "official":
        gold = pio.read_parquet(args.gold, columns=["doc_id", "text", "label_sentiment", "label_topic"])
        ids = official_ids(labelling) + official_ids(gold)
    else:
        gold = pio.read_parquet(args.gold, columns=["doc_id", "text", "label_sentiment", "label_topic"])
        ids = fuel_ids(labelling) + fuel_ids(gold)
        found = sum(any(i.startswith(k) for i in ids) for k in KNOWN_GOLD_FUEL)
        print(f"# известные кандидаты v1.1 {', '.join(KNOWN_GOLD_FUEL)}: найдено {found} из {len(KNOWN_GOLD_FUEL)}",
              file=sys.stderr)
    write_ids(ids, args.out)
    print(f"# {args.command}: {len(ids)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
