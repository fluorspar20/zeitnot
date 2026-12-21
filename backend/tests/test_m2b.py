from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("torch")

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.models.dataset import FEATURES
from zeitnot.models.m2b import M2b, behaviour_metrics, ending, find_curve, fit
from zeitnot.models.survival import kaplan_meier

GRID = np.array([1.5, 2.5, 4.5, 8.5, 16.5, 32.5])
RNG = np.random.default_rng(0)


def random_cells(n: int = 50) -> np.ndarray:
    return RNG.dirichlet(np.ones(14), n).reshape(n, 7, 2)


def test_endings() -> None:
    t = np.array([1.0, 1.0, 2.0, 40.0])
    good = np.array([True, False, True, False])
    assert ending(t, good, GRID).tolist() == [0, 1, 2, 13]


def test_speed_zero_is_plain_behaviour() -> None:
    c = random_cells()
    assert find_curve(c, 0.0) == pytest.approx(c.cumsum(axis=1)[:, :-1, 0])


def test_speed_one_by_hand() -> None:
    # Half of the players end in the first interval, a quarter of them badly: the find
    # rate is 3/4 of the total rate ln 2, so without giving up 1 - 0.5 ** 0.75 have found.
    c = np.zeros((1, 7, 2))
    c[0, 0], c[0, 6] = [0.375, 0.125], [0.5, 0.0]
    assert find_curve(c, 1.0)[0, 0] == pytest.approx(1 - 0.5**0.75)


def test_curves_are_ordered_by_speed_and_bounded() -> None:
    c = random_cells()
    curves = [find_curve(c, s) for s in (0, 0.25, 1, 2, 1e5)]
    for low, high in pairwise(curves):
        assert (high >= low - 1e-9).all()
    moved = c.cumsum(axis=1)[:, :-1].sum(axis=2)
    assert (curves[-1] <= moved + 1e-9).all()  # at best, giving up and finding coincide
    for curve in curves:
        assert (np.diff(curve, axis=1) >= -1e-9).all()


@pytest.mark.parametrize("speed", [0.0, 0.3, 1.0, 2.0])
def test_recovers_the_truth_when_the_speed_is_known(speed: float) -> None:
    n = 400_000
    find, stop = RNG.exponential(10, n), RNG.exponential(8, n)
    t, good = np.minimum(find, stop), find <= stop
    later = stop + RNG.exponential(10 / speed, n) if speed else np.inf
    would_find = np.where(good, find, later)
    # Exact probabilities of the endings, so that only the truth is simulated.
    rates = np.array([1 / 10, 1 / 8])
    left = np.exp(-rates.sum() * np.concatenate([[0], GRID, [np.inf]]))
    cells = (-np.diff(left)[:, None] * rates / rates.sum())[None]
    truth = (would_find[:, None] <= GRID).mean(axis=0)
    assert find_curve(cells, speed)[0] == pytest.approx(truth, abs=0.005)
    if speed == 1:
        assert find_curve(cells, 1.0)[0] == pytest.approx(kaplan_meier(t, good, GRID), abs=0.005)


def test_behaviour_metrics() -> None:
    t = np.tile([1.0, 3.0], 500)
    good = np.tile([True, False], 500)
    exact = np.tile([0.5] * 6, (1000, 1))  # half of all decisions end well at 1 s
    assert behaviour_metrics(exact, t, good, GRID)["calibration_error"] == pytest.approx(0)
    assert behaviour_metrics(exact + 0.1, t, good, GRID)["calibration_error"] == pytest.approx(0.1)
    assert behaviour_metrics(exact, t, good, GRID)["integrated_brier"] == pytest.approx(0.25)


def test_model_learns_and_reloads(tmp_path: Path) -> None:
    cfg = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
    small = cfg.m2b.model_copy(update={"hidden": 32, "max_epochs": 12, "learning_rate": 0.004})

    def simulate(n: int, seed: int) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        data = {f: rng.random(n) for f in FEATURES}
        ease = data["human_p_acceptable"]
        find, stop = rng.exponential(12 - 10 * ease), rng.exponential(8, n)
        data["y"] = find <= stop
        data["time_spent_s"] = np.maximum(1, np.round(np.minimum(find, stop)))
        return pl.DataFrame(data)

    model, info = fit(simulate(16_000, 0), simulate(4_000, 1), small, GRID.tolist(), seed=0)
    assert info["history"][-1] < info["history"][0]
    test = simulate(4_000, 2)
    cells = model.cells(test)
    assert cells.sum(axis=(1, 2)) == pytest.approx(1)
    ease = test["human_p_acceptable"].to_numpy()
    good = cells[..., 0].sum(axis=1)
    for part in (ease < 0.3, ease > 0.7):
        actual = test["y"].to_numpy()[part].mean()
        assert good[part].mean() == pytest.approx(actual, abs=0.04)
    model.save(tmp_path, small)
    assert M2b.load(tmp_path).cells(test[:20]) == pytest.approx(cells[:20], abs=1e-6)
