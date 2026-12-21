import numpy as np
import pytest

from zeitnot.models.survival import (
    calibration,
    concordance,
    grid_log_likelihood,
    kaplan_meier,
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
