"""Scores and paired estimates. One row is one question, never a single pair."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from corpus import norm

K = 5
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 413


def passages(row: dict) -> list[str]:
    return [f"{t}. {b}" for t, b in zip(row["titles"], row["bodies"], strict=True)]


def bm25(query: str, docs: list[str], k1=1.2, b=0.75) -> np.ndarray:
    """BM25 within a single supplied candidate set, with unique query terms."""
    docs_tf = [Counter(norm(text).split()) for text in docs]
    lengths = [sum(tf.values()) for tf in docs_tf]
    mean_length = sum(lengths) / len(docs) or 1.0
    df = Counter(term for counts in docs_tf for term in counts)
    scores = np.zeros(len(docs), dtype=float)
    for term in sorted(set(norm(query).split())):
        idf = math.log1p((len(docs) - df[term] + 0.5) / (df[term] + 0.5))
        for i, tf in enumerate(docs_tf):
            n = tf[term]
            scores[i] += idf * n * (k1 + 1) / (n + k1 * (1 - b + b * lengths[i] / mean_length))
    return scores


def rank(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    return np.argsort(-scores, axis=-1, kind="stable")


def per_question(scores: np.ndarray, gold: np.ndarray) -> dict[str, np.ndarray]:
    scores, gold = np.asarray(scores), np.asarray(gold)
    if scores.ndim != 2 or scores.shape != gold.shape or scores.shape[1] != 10 or not scores.shape[0]:
        raise ValueError("Expected aligned, non-empty (questions, 10) arrays")
    if not np.isin(gold, [0, 1]).all() or not (gold.sum(axis=1) == 2).all():
        raise ValueError("Expected exactly two annotated paragraphs per question")
    ordered = np.take_along_axis(gold, rank(scores), axis=1)
    count = ordered[:, :K].sum(axis=1)
    return {
        "both_at_5": (count == 2).astype(float),
        "recall_at_5": count / 2,
        "hit_at_5": (count > 0).astype(float),
        "recall_at_10": ordered.sum(axis=1) / 2,
    }


def summarize(scores: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    return {k: float(v.mean()) for k, v in per_question(scores, gold).items()}


def bootstrap(values: np.ndarray, *, seed=BOOTSTRAP_SEED, draws=N_RESAMPLES) -> dict:
    """Percentile CI on a mean. For contrasts, pass paired per-question differences."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or draws < 2:
        raise ValueError("Expected at least two finite observations and resamples")
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 128):
        indices = rng.integers(len(x), size=(min(128, draws-start), len(x)))
        means[start:start+len(indices)] = x[indices].mean(axis=1)
    return {"n": len(x), "estimate": float(x.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}
