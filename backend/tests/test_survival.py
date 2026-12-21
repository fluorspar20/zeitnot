import numpy as np
import pytest

from zeitnot.models.survival import (
    calibration,
    concordance,
    grid_log_likelihood,
    integrated_brier,
    kaplan_meier,
    share_found_by,
)

GRID = np.array([1.5, 4.5, 10.5])


def test_kaplan_meier_by_hand() -> None:
    t = np.array([1.0, 2.0, 3.0, 4.0])
    found = np.array([True, False, True, False])
    # 1/4 find at 1 s; the failure at 2 s leaves the risk set; then 1 of 2 finds at 3 s.
    km = kaplan_meier(t, found, np.array([0.5, 1.5, 2.5, 3.5, 9.0]))
    assert km == pytest.approx([0, 0.25, 0.25, 0.625, 0.625])


def test_log_likelihood_by_hand() -> None:
    curves = np.tile([0.2, 0.5, 0.8], (3, 1))
    t, found = np.array([1.0, 3.0, 3.0]), np.array([True, True, False])
    ll = grid_log_likelihood(curves, t, found, GRID)
    assert np.exp(ll) == pytest.approx([0.2, 0.3, 1 - 0.35])


def test_concordance() -> None:
    t = np.array([1.0, 2.0, 3.0, 4.0])
    found = np.array([True, True, False, True])
    assert concordance(np.array([4, 3, 2, 1.0]), t, found) == 1.0
    assert concordance(np.array([1, 2, 3, 4.0]), t, found) == 0.0
    assert concordance(np.ones(4), t, found) == 0.5


def test_calibration_sees_a_shift() -> None:
    rng = np.random.default_rng(0)
    s = rng.exponential(8, 20_000)
    truth = np.tile(1 - np.exp(-GRID / 8), (len(s), 1))
    found = rng.random(len(s)) < 0.99
    assert max(calibration(truth, s, found, GRID).values()) < 0.03
    assert min(calibration(truth * 0.7, s, found, GRID).values()) > 0.04


def hard_and_easy(n: int) -> tuple[np.ndarray, ...]:
    """Two kinds of positions; hard ones take longer and are given up sooner."""
    rng = np.random.default_rng(1)
    mean = np.where(rng.random(n) < 0.5, 3.0, 20.0)
    s, d = rng.exponential(mean), rng.exponential(np.where(mean > 5, 5.0, 40.0))
    return mean, s, np.minimum(s, d), s <= d


def test_right_budgets_are_covered_despite_uneven_giving_up() -> None:
    mean, _, t, found = hard_and_easy(40_000)
    budget = mean * np.log(2)  # the true median
    share, se = share_found_by(t / budget, found)
    assert share == pytest.approx(0.5, abs=3 * se)
    assert 0 < se < 0.01
    assert share_found_by(t / (budget / 2), found)[0] < 0.35
    # Counting finds among all decisions would call the same budgets much too short.
    assert (found & (t <= budget)).mean() < 0.45


def test_standard_error_without_failures_is_binomial() -> None:
    ratio = np.linspace(0.01, 2, 400)
    share, se = share_found_by(ratio, np.ones(400, dtype=bool))
    assert share == pytest.approx((ratio <= 1).mean())
    assert se == pytest.approx(np.sqrt(share * (1 - share) / 400), rel=0.01)


def test_weighted_brier_matches_the_uncensored_one() -> None:
    mean, s, t, found = hard_and_easy(60_000)
    grid = np.array([1.5, 3.5, 8.5, 20.5])
    curves = 1 - np.exp(-grid / mean[:, None])
    log_t = np.log(grid)
    truth = ((curves - (s[:, None] <= grid)) ** 2).mean(axis=0)
    truth = np.trapezoid(truth, log_t) / (log_t[-1] - log_t[0])
    got = integrated_brier(curves, t, found, grid, mean, floor=0.001)
    assert got == pytest.approx(truth, abs=0.01)
    assert integrated_brier(curves * 0.5, t, found, grid, mean) > got
