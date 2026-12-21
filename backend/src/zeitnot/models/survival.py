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


def share_found_by(ratio: np.ndarray, found: np.ndarray) -> tuple[float, float]:
    """Kaplan-Meier share of finds with ``ratio`` <= 1, and its standard error (Greenwood).

    With ratio = time / budget this is the share of players who find a move within their
    own budget. If the budgets are right for every decision, the ratio says nothing about
    the kind of decision, so the estimate holds within any subgroup even when hard
    positions are given up more often. For wrong budgets it shows a gap, whose exact size
    depends on who gives up.
    """
    order = np.lexsort((~found, ratio))  # finds before failures at equal times
    ratio, found = ratio[order], found[order]
    at_risk = len(ratio) - np.arange(len(ratio))
    use = found & (ratio <= 1)
    share = 1 - np.prod(1 - 1 / at_risk[use])
    n = at_risk[use].astype(float)
    variance = np.sum(1 / (n * np.maximum(n - 1, 1)))
    return float(share), float((1 - share) * np.sqrt(variance))


def integrated_brier(
    curves: np.ndarray, t: np.ndarray, found: np.ndarray, grid: np.ndarray, group: np.ndarray,
    *, floor: float = 0.05,
) -> float:  # fmt: skip
    """Brier score of the find curves over log time up to 30 s. Failures leave the sample at
    their time; the others are weighted up for them (inverse probability of censoring),
    estimated within ``group``."""
    use = grid <= 31
    grid, curves = grid[use], curves[:, use]
    before, at_grid = np.ones(len(t)), np.ones((len(t), len(grid)))
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        times = np.unique(t[i])
        gave_up = np.array([(~found[i] & (t[i] == x)).sum() for x in times])
        # Finds at the same time come first, so they no longer count as still searching.
        at_risk = np.array([(t[i] > x).sum() for x in times]) + gave_up
        kept = np.cumprod(1 - gave_up / np.maximum(at_risk, 1))
        kept = np.concatenate([[1.0], kept])
        before[i] = kept[np.searchsorted(times, t[i], side="left")]
        at_grid[i] = kept[np.searchsorted(times, grid, side="right")]
    t = t[:, None]
    done = (t <= grid) & found[:, None]
    score = np.where(done, (1 - curves) ** 2 / np.maximum(before, floor)[:, None], 0.0)
    score += np.where(t > grid, curves**2 / np.maximum(at_grid, floor), 0.0)
    log_t = np.log(grid)
    return float(np.trapezoid(score.mean(axis=0), log_t) / (log_t[-1] - log_t[0]))
