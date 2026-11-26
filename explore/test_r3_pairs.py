# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r3_pairs as rp  # noqa: E402


def _planted(n=60, seed=0):
    """n true pairs (same vector plus noise, Δt <= 1 h) among 3n unrelated posts on each side over 60 days."""
    rng = np.random.default_rng(seed)
    d = 32
    base = rng.normal(size=(n, d))
    kz = np.vstack([base + 0.15 * rng.normal(size=(n, d)), rng.normal(size=(2 * n, d))])
    ru = np.vstack([base + 0.15 * rng.normal(size=(n, d)), rng.normal(size=(2 * n, d))])
    kz /= np.linalg.norm(kz, axis=1, keepdims=True)
    ru /= np.linalg.norm(ru, axis=1, keepdims=True)
    t_true = rng.uniform(0, 60 * 24, n)
    t_kz = np.concatenate([t_true, rng.uniform(0, 60 * 24, 2 * n)])
    t_ru = np.concatenate([t_true + rng.uniform(-1, 1, n), rng.uniform(0, 60 * 24, 2 * n)])
    return kz @ ru.T, np.abs(t_kz[:, None] - t_ru[None, :]), n


def _recovered(pairs, n):
    hits = sum(1 for i, j, _ in pairs if i == j and i < n)
    return hits / n, (len(pairs) - hits) / max(len(pairs), 1)


def test_planted_pairs_recovered_with_few_false():
    C, dt, n = _planted()
    thr, n_null = rp.null_threshold(C, dt)
    rec, false = _recovered(rp.match(C, dt, thr), n)
    assert n_null > 0 and rec >= 0.95 and false <= 0.05


def test_broken_without_time_window_or_threshold_admits_false_pairs():
    C, dt, n = _planted()
    _, false_broken = _recovered(rp.match(C, dt, thr=-1.0, window_h=1e9), n)
    assert false_broken > 0.3


def test_mutual_nearest_neighbour_blocks_one_to_many():
    C = np.array([[0.95], [0.94]])
    dt = np.zeros((2, 1))
    assert len(rp.match(C, dt, thr=0.5)) == 1
    assert len(rp.match(C, dt, thr=0.5, mutual=False)) == 2


def test_null_threshold_uses_only_far_pairs():
    C = np.array([[0.99, 0.1], [0.2, 0.3]])
    dt = np.array([[1.0, 100.0], [100.0, 100.0]])
    thr, n = rp.null_threshold(C, dt, gap_days=2, q=100)
    assert n == 3 and abs(thr - 0.3) < 1e-12


def test_digits_agree():
    assert rp.digits_agree("курс 512 тенге, 2026 год", "бағам 512 теңге, 2026 жыл") is True
    assert rp.digits_agree("12 млрд", "13 млрд") is False
    assert rp.digits_agree("без цифр", "12") is None
