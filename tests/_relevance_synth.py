# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd

import relevance_v0 as rv

SYNTH_SEED = 7
POS_WORDS = ("налог", "тенге", "инфляция", "бюджет", "ставка", "цены", "экспорт", "банк")
NEG_WORDS = ("футбол", "погода", "концерт", "кино", "семья", "отпуск", "музыка", "праздник")
COMMON_WORDS = ("сегодня", "люди", "город", "вопрос", "новости", "время", "очень", "сказал")
NEAR_DUP = ("doc020", "doc021", "doc022")


def synth_units(n_docs: int = 150, n_parallel: int = 10, seed: int = SYNTH_SEED) -> pd.DataFrame:
    """Единицы: ~40 % on-topic (слова POS_WORDS), каждая 5-я - recall, слои по кругу;"""
    rng = np.random.default_rng(seed)
    layers = ("government", "blogger", "mass")
    docs = []
    for i in range(n_docs):
        on = bool(rng.random() < 0.4)
        words = list(rng.choice(COMMON_WORDS, 6)) + list(rng.choice(POS_WORDS if on else NEG_WORDS, 3))
        if rng.random() < 0.15:  # шум: слово другого класса
            words += list(rng.choice(NEG_WORDS if on else POS_WORDS, 2))
        docs.append({
            "doc_id_v3": f"doc{i:03d}", "on_topic": on,
            "label_source": "recall" if i % 5 == 0 else "gold",
            "actor_type": layers[i % 3], "label_confidence": 3 if i % 2 else 2,
            "lang_v5": "parallel" if i < n_parallel else ("kz" if i % 4 == 0 else "ru"),
            "text": " ".join(rng.permutation(words)),
            "n_keywords_self": int(rng.integers(0, 4)) if on else int(rng.integers(0, 2)),
            "parent_keyword_pass": None if i % 2 else bool(rng.random() < 0.5),
        })
    docs = pd.DataFrame(docs)
    docs["fold"] = rv.make_folds(docs).values
    docs["group"] = docs["doc_id_v3"]
    dup = docs["doc_id_v3"].isin(NEAR_DUP)
    docs.loc[dup, "group"] = f"neardup:{NEAR_DUP[0]}"
    docs.loc[dup, "fold"] = int(docs.loc[docs["doc_id_v3"] == NEAR_DUP[0], "fold"].iloc[0])
    rows = []
    for _, r in docs.iterrows():
        if r["lang_v5"] == "parallel":
            for half in ("kz", "ru"):
                rows.append({**r.to_dict(), "unit_id": f"{r['doc_id_v3']}#{half}", "half": half,
                             "text": f"{r['text']} {half}сөз"})
        else:
            rows.append({**r.to_dict(), "unit_id": r["doc_id_v3"], "half": ""})
    units = pd.DataFrame(rows).reset_index(drop=True)
    units["text"] = units["text"] + " foldmark" + units["fold"].astype(str)
    return units
