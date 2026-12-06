"""Split scores and pool averages (paper Eq. 1 and the pool mean).

Outcome arrays follow one convention throughout this package:

    y[harness, task, run]  in {0, 1}

A split score averages each task's success rate over its runs, then averages
over tasks, so every task has equal weight whatever its number of runs.
"""

from __future__ import annotations

import numpy as np


def split_score(y: np.ndarray) -> float:
    """Eq. 1 for one harness: y has shape (tasks, runs) with values in {0, 1}.

    NaN entries are treated as missing runs and ignored within their task.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError("expected an array of shape (tasks, runs)")
    per_task = np.nanmean(y, axis=1)
    return float(np.mean(per_task))


def split_scores(y: np.ndarray) -> np.ndarray:
    """Eq. 1 for many harnesses at once: y has shape (harnesses, tasks, runs)."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 3:
        raise ValueError("expected an array of shape (harnesses, tasks, runs)")
    return np.nanmean(y, axis=2).mean(axis=1)


def pool_average(scores: np.ndarray) -> float:
    """Average split score over the whole candidate pool, selected winner included."""
    scores = np.asarray(scores, dtype=float)
    return float(scores.mean())
