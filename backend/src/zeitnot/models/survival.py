"""Evaluating "found a good move by time t" curves when failures are censored.

A model is described by its find curve G(t) = P(good move found by t), given at the times
of a grid. A successful move at T says the find happened then; a failure at T says only
that it had not happened by T. All measures assume that failing players would otherwise
have gone on like the players still searching (non-informative censoring).
"""

from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 1e-6


def kaplan_meier(t: np.ndarray, found: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical find curve at the grid times."""
    if not len(t):
        return np.full(len(grid), np.nan)
    times, inverse = np.unique(t, return_inverse=True)
    events = np.bincount(inverse, weights=found)
    at_risk = len(t) - np.concatenate([[0], np.cumsum(np.bincount(inverse))[:-1]])
    curve = 1 - np.cumprod(1 - events / at_risk)
    return np.concatenate([[0.0], curve])[np.searchsorted(times, grid, side="right")]


def grid_log_likelihood(
    curves: np.ndarray, t: np.ndarray, found: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """Log-likelihood per decision with times known only up to their grid interval.

    Grouping the times makes models comparable whatever their shape between grid times.
    For a failure at T the curve is read at T, linearly within its interval.
    """
    full = np.column_stack([np.zeros(len(curves)), curves])
    edges = np.concatenate([[0.5], grid])
    k = np.clip(np.searchsorted(grid, t), 0, len(grid) - 1)  # interval (edges[k], edges[k+1]]
    rows = np.arange(len(t))
    lo, hi = full[rows, k], full[rows, k + 1]
    w = np.clip((t - edges[k]) / (edges[k + 1] - edges[k]), 0, 1)
    probability = np.where(found, hi - lo, 1 - (lo + w * (hi - lo)))
    return np.log(np.clip(probability, _EPS, 1))


def concordance(
    score: np.ndarray, t: np.ndarray, found: np.ndarray, *, sample: int = 6000, seed: int = 0
) -> float:
    """Harrell's C: among pairs whose order is known (the earlier one is a find), the share
    in which the earlier find also has the higher score."""
    if len(t) > sample:
        pick = np.random.default_rng(seed).choice(len(t), sample, replace=False)
        score, t, found = score[pick], t[pick], found[pick]
    good = ties = pairs = 0.0
    for i in np.flatnonzero(found):
        later = t > t[i]
        pairs += later.sum()
        good += (score[i] > score[later]).sum()
        ties += (score[i] == score[later]).sum()
    return float((good + 0.5 * ties) / pairs)


def calibration(
    curves: np.ndarray, t: np.ndarray, found: np.ndarray, grid: np.ndarray, *, groups: int = 10
) -> dict[str, float]:
    """Mean gap between predicted and Kaplan-Meier find shares, in groups of similar
    prediction, at each grid time up to 30 s."""
    out = {}
    for j in np.flatnonzero(grid <= 31):
        order = np.argsort(curves[:, j], kind="stable")
        gaps = [
            abs(curves[g, j].mean() - kaplan_meier(t[g], found[g], grid[[j]])[0]) * len(g)
            for g in np.array_split(order, groups)
        ]
        out[f"{grid[j]:g}"] = round(float(sum(gaps) / len(t)), 4)
    return out


def metrics(
    curves: np.ndarray, t: np.ndarray, found: np.ndarray, grid: np.ndarray
) -> dict[str, Any]:
    gaps = calibration(curves, t, found, grid)
    at = int(np.searchsorted(grid, 8))  # rank by the find share after about 8 s
    return {
        "log_likelihood": round(float(grid_log_likelihood(curves, t, found, grid).mean()), 4),
        "concordance": round(concordance(curves[:, at], t, found), 4),
        "calibration_error": round(float(np.mean(list(gaps.values()))), 4),
        "calibration_by_time": gaps,
    }
