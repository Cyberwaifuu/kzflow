from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config as cfg

V5_PATH: Path = cfg.DATA_DIR / "filtered" / "all_documents_v5.parquet"
OUT_PATH: Path = cfg.DATA_DIR / "filtered" / "coordinated_v5.parquet"
MIN_CHARS: int = 30
THRESHOLD: float = 0.8
WINDOW_HOURS: int = 24
MIN_ACCOUNTS: int = 3
N_PERM, BANDS, ROWS, SEED = 64, 16, 4, 20260929
BUCKET_MAX: int = 200
PRIME: int = (1 << 31) - 1
_URL = re.compile(r"(?:https?://|www\.)\S+|\bt\.me/\S+", re.IGNORECASE)
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")
_VARIATION = {"︎", "️"}


def normalise(text) -> str:
    if not isinstance(text, str):
        return ""
    s = _MENTION.sub(" ", _URL.sub(" ", text.lower()))
    s = "".join(ch if ch.isspace() or (unicodedata.category(ch)[0] in "LM" and ch not in _VARIATION) else " " for ch in s)
    return _SPACE.sub(" ", s).strip()


def eligible(comments: pd.DataFrame) -> pd.Series:
    """Участвуют комментарии не короче MIN_CHARS нормализованных символов."""
    return comments["text"].map(normalise).str.len() >= MIN_CHARS


def grams(s: str) -> set[str]:
    return {s[i:i + 5] for i in range(len(s) - 4)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def linked(j: float) -> bool:
    return j >= THRESHOLD


def perm_params() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return rng.integers(1, PRIME, N_PERM).astype(np.uint64), rng.integers(0, PRIME, N_PERM).astype(np.uint64)


def signatures(gram_sets: list[set[str]]) -> np.ndarray:
    """Подписи MinHash: минимум (a*x + b) mod p по 5-граммам, x = crc32(UTF-8) mod p."""
    a, b = perm_params()
    p = np.uint64(PRIME)
    out = np.empty((len(gram_sets), N_PERM), dtype=np.uint64)
    for i, g in enumerate(gram_sets):
        x = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in g), dtype=np.uint64, count=len(g)) % p
        out[i] = ((a[:, None] * x[None, :] + b[:, None]) % p).min(axis=1)
    return out


def candidate_pairs(sig: np.ndarray) -> list[tuple[int, int]]:
    """Пары из общих корзин полос; в корзине больше BUCKET_MAX - каждый только с первым."""
    pairs: set[tuple[int, int]] = set()
    for band in range(BANDS):
        cols = np.ascontiguousarray(sig[:, band * ROWS:(band + 1) * ROWS])
        buckets: dict[bytes, list[int]] = {}
        for i in range(len(cols)):
            buckets.setdefault(cols[i].tobytes(), []).append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > BUCKET_MAX:
                pairs.update((members[0], j) for j in members[1:])
            else:
                pairs.update(combinations(members, 2))
    return sorted(pairs)


def components(n: int, pairs) -> np.ndarray:
    """Компоненты связности (метка - наименьший индекс компоненты)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def window_flags(times: pd.Series, accounts: pd.Series) -> np.ndarray:
    """Комментарии кластера в замкнутых окнах WINDOW_HOURS (от каждого комментария), где >= MIN_ACCOUNTS аккаунтов."""
    sec = (pd.to_datetime(times, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    acc = np.asarray(accounts)
    order = np.argsort(sec, kind="stable")
    t, a = sec[order], acc[order]
    n, span, j = len(t), WINDOW_HOURS * 3600.0, 0
    hit = np.zeros(n, dtype=bool)
    for i in range(n):
        j = max(j, i)
        while j + 1 < n and t[j + 1] - t[i] <= span:
            j += 1
        if len(set(a[i:j + 1])) >= MIN_ACCOUNTS:
            hit[i:j + 1] = True
    out = np.zeros(n, dtype=bool)
    out[order] = hit
    return out


def flag_comments(comments: pd.DataFrame, stats: dict | None = None) -> pd.DataFrame:
    """Комментарии (doc_id, text, user_hash, date) -> doc_id, coordinated в том же порядке; stats - счётчики."""
    comments = comments.reset_index(drop=True)
    norm = comments["text"].map(normalise)
    idx = np.flatnonzero((norm.str.len() >= MIN_CHARS).to_numpy())
    gs = [grams(norm.iloc[i]) for i in idx]
    cand = candidate_pairs(signatures(gs)) if len(gs) else []
    links = [(a, b) for a, b in cand if linked(jaccard(gs[a], gs[b]))]
    labels = components(len(idx), links)
    flags = np.zeros(len(comments), dtype=bool)
    sizes = pd.Series(labels).value_counts()
    for lab in sizes[sizes >= MIN_ACCOUNTS].index:
        rows = idx[labels == lab]
        if comments.loc[rows, "user_hash"].nunique() >= MIN_ACCOUNTS:
            flags[rows[window_flags(comments.loc[rows, "date"], comments.loc[rows, "user_hash"])]] = True
    if stats is not None:
        stats.update({"comments": int(len(comments)), "eligible": int(len(idx)), "candidate_pairs": int(len(cand)),
                      "links": int(len(links)), "clusters_2plus": int((sizes >= 2).sum()),
                      "clusters_3plus_accounts": int(sum(comments.loc[idx[labels == lab], "user_hash"].nunique() >= MIN_ACCOUNTS
                                                         for lab in sizes[sizes >= MIN_ACCOUNTS].index)),
                      "flagged": int(flags.sum())})
    return pd.DataFrame({"doc_id": comments["doc_id"].astype(str).to_numpy(), "coordinated": flags})


def run(v5_path: Path = V5_PATH, out: Path = OUT_PATH) -> dict:
    """Флаг для всех комментариев v5 -> parquet (doc_id, coordinated) и сводка рядом (только агрегаты)."""
    import relevance_v0 as rv
    t0 = time.time()
    v5 = pd.read_parquet(v5_path, columns=["doc_id", "source", "text", "date", "raw_metadata"])
    com = v5[v5["source"] == "telegram_comment"].reset_index(drop=True)
    users = com["raw_metadata"].map(lambda s: json.loads(s).get("user_hash") if isinstance(s, str) else None)
    if users.isna().any():
        raise ValueError(f"комментарии без user_hash: {int(users.isna().sum())}")
    stats: dict = {}
    flags = flag_comments(com.assign(user_hash=users)[["doc_id", "text", "user_hash", "date"]], stats)
    table = pa.table({"doc_id": pa.array(flags["doc_id"], pa.string()), "coordinated": pa.array(flags["coordinated"], pa.bool_())})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, out)
    summary = {"run_identity": rv.run_identity(), "out": str(out),
               "params": {"min_chars": MIN_CHARS, "threshold": THRESHOLD, "window_hours": WINDOW_HOURS,
                          "min_accounts": MIN_ACCOUNTS, "minhash": {"permutations": N_PERM, "bands": BANDS, "rows": ROWS,
                                                                    "seed": SEED, "bucket_max": BUCKET_MAX}},
               "sanity": {"rows_in": int(len(v5)), "posts_skipped": int(len(v5) - len(com)), "null_user_hash": 0, **stats},
               "seconds": round(time.time() - t0, 1)}
    rv.write_summary(summary, out.with_name(out.stem + "_summary.json"))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Флаг coordinated комментариев v5 по зафиксированному правилу")
    p.add_argument("--v5", type=Path, default=V5_PATH)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    a = p.parse_args(argv)
    s = run(a.v5, a.out)
    print(f"флаг: {a.out}; комментариев {s['sanity']['comments']}, участвуют {s['sanity']['eligible']}, "
          f"помечено {s['sanity']['flagged']}; {s['seconds']} с", flush=True)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
