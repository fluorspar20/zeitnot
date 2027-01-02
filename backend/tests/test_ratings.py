"""My level: accuracy rating, pace and placement session."""

import random
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from test_api import GRID, FakeEvaluator, answer, cfg, db, pool, position_budgets, url, with_model
from zeitnot.api.app import create_app
from zeitnot.api.load import load_position_budgets, load_positions
from zeitnot.api.ratings import Belief, belief, information, median_find_ratio, solve_curves
from zeitnot.api.tables import Attempt, Serving, User
from zeitnot.config import PipelineConfig

__all__ = ["cfg", "db", "url"]  # fixtures

STEEP, FLAT = [0.05, 0.6, 0.7, 0.95], [0.5, 0.52, 0.53, 0.55]
ALL = np.ones


@pytest.fixture
def app_cfg(cfg: PipelineConfig) -> PipelineConfig:
    """Small sessions, and a pace from few attempts."""
    level = cfg.level.model_copy(update={"placement_positions": 2, "pace_min_attempts": 3,
                                         "placement_choose_from": 1})  # fmt: skip
    return with_model(cfg, "m2").model_copy(update={"level": level})


@pytest.fixture
def client(url: str, db: Session, app_cfg: PipelineConfig) -> Iterator[TestClient]:
    rates = {f"S{i}": STEEP for i in range(4)} | {f"F{i}": FLAT for i in range(4)}
    load_positions(db.get_bind(), pool([(k, "quiet", 1500) for k in rates]))
    load_position_budgets(db.get_bind(), position_budgets(rates), "m2", GRID, app_cfg)
    app = create_app(url=url, cfg=app_cfg, evaluator=FakeEvaluator(), rng=random.Random(3))
    with TestClient(app) as c:
        yield c


def level(client: TestClient) -> dict:
    r = client.get("/api/level")
    assert r.status_code == 200, r.text
    return r.json()


def place(client: TestClient, move: str | None = "b8c6", time_ms: int = 5000) -> dict:
    r = client.post("/api/placement/next")
    assert r.status_code == 200, r.text
    out = answer(client, r.json()["serving_id"], move, time_ms)
    assert out.status_code == 200, out.text
    return r.json()


def test_curves_are_interpolated_and_never_certain() -> None:
    ratings = np.array([400.0, 1100.0, 1800.0, 3000.0])
    curves = solve_curves(ratings, GRID, np.array([[0, 0.5, 0.6, 1]]))
    assert curves.round(3).tolist() == [[0.01, 0.25, 0.5, 0.99]]


def test_rating_recovers_simulated_players(cfg: PipelineConfig) -> None:
    rng = np.random.default_rng(1)
    rates = np.sort(rng.uniform(0.05, 0.95, (150, len(GRID))), axis=1)
    for true in (900, 1500, 2300):
        p = solve_curves(np.array([float(true)]), GRID, rates)[:, 0]
        inside = []
        for _ in range(60):
            b = belief(GRID, rates, rng.random(150) < p, ALL(150), cfg)
            inside.append(b.quantile(0.1) <= true <= b.quantile(0.9))
        assert 0.6 <= np.mean(inside) <= 0.97
        assert abs(b.mean - true) < 500


def test_nothing_known_is_the_default_rating(cfg: PipelineConfig) -> None:
    b = belief(GRID, np.empty((0, len(GRID))), np.empty(0, bool), np.empty(0), cfg)
    assert abs(b.mean - cfg.trainer.default_rating) < 50
    assert b.quantile(0.9) - b.quantile(0.1) > 1200


def test_new_attempts_count_more_and_a_timeout_less(cfg: PipelineConfig) -> None:
    n = 400
    rates = np.array([STEEP] * n)
    early = np.arange(n) < n / 2
    improved = belief(GRID, rates, ~early, ALL(n), cfg).mean
    declined = belief(GRID, rates, early, ALL(n), cfg).mean
    assert improved > declined + 100
    one, none = np.array([STEEP]), np.array([False])
    start = belief(GRID, one[:0], none[:0], ALL(0), cfg).mean
    gave_up = belief(GRID, one, none, ALL(1), cfg).mean
    cut_off = belief(GRID, one, none, ALL(1) / 2, cfg).mean
    assert gave_up < cut_off < start


def test_pace_is_a_censored_median() -> None:
    def ratio(t: list[float], good: list[int]) -> float | None:
        return median_find_ratio(np.array(t), np.array(good, dtype=bool))

    assert ratio([4, 1, 2, 3], [1, 1, 1, 1]) == 2
    # Quick wrong moves are no finds: they remove themselves, and the rest decides.
    assert ratio([0.1, 0.1, 1, 2, 3, 4], [0, 0, 1, 1, 1, 1]) == 2
    assert ratio([1, 2, 3, 4], [1, 0, 0, 0]) is None


def test_informative_positions_have_steep_curves() -> None:
    ratings = np.arange(400.0, 3001, 25)
    now = Belief(ratings, np.full(len(ratings), 1 / len(ratings)))
    steep, flat = information(solve_curves(ratings, GRID, np.array([STEEP, FLAT])), now)
    assert steep > 10 * flat


def test_level_before_and_after_attempts(client: TestClient) -> None:
    empty = level(client)
    assert empty["entered_rating"] == 1500
    assert empty["accuracy"] is None
    assert empty["pace"]["blitz"] == {
        "attempts": 0, "needed": 3, "ratio": None, "low": None, "high": None,
    }  # fmt: skip
    for _ in range(3):
        place(client)
    now = level(client)
    assert now["accuracy"]["attempts"] == 3
    assert now["accuracy"]["low"] < now["accuracy"]["rating"] < now["accuracy"]["high"]
    assert now["pace"]["blitz"]["ratio"] > 0
    assert now["pace"]["blitz"]["low"] <= now["pace"]["blitz"]["ratio"]
    assert now["pace"]["rapid"]["attempts"] == 0
    assert level(client) == now  # reproducible, and reading changes nothing


def test_good_moves_raise_the_rating_and_twice_the_time_doubles_the_pace(
    client: TestClient, db: Session
) -> None:  # fmt: skip
    for _ in range(3):
        place(client)
    good = level(client)
    attempts = db.scalars(select(Attempt)).all()
    for a in attempts:
        a.time_ms *= 2
    db.commit()
    assert level(client)["pace"]["blitz"]["ratio"] == pytest.approx(
        2 * good["pace"]["blitz"]["ratio"]
    )
    for a in attempts:
        a.acceptable = False
    db.commit()
    bad = level(client)
    assert bad["accuracy"]["rating"] < good["accuracy"]["rating"] - 200
    assert bad["pace"]["blitz"]["ratio"] is None


def test_placement_sessions(client: TestClient, db: Session) -> None:
    assert level(client)["placement"] == {"size": 2, "done": 0, "completed": 0}
    client.post("/api/placement/next")  # left without an answer: does not count
    first = place(client)
    assert first["target_rating"] == pytest.approx(1500, abs=50)
    assert first["continue_after_budget"] is True
    assert level(client)["placement"] == {"size": 2, "done": 1, "completed": 0}
    second = place(client)
    assert second["target_rating"] > first["target_rating"]  # follows the answers
    assert level(client)["placement"] == {"size": 2, "done": 0, "completed": 1}
    servings = db.scalars(select(Serving)).all()
    assert {s.mode for s in servings} == {"placement"}
    assert all(s.position_id.startswith("S") for s in servings)
    assert len({s.position_id for s in servings}) == 3


def test_placement_runs_out_of_positions(client: TestClient) -> None:
    for _ in range(8):
        place(client)
    assert client.post("/api/placement/next").status_code == 404


def test_other_users_do_not_count(client: TestClient, db: Session) -> None:
    place(client)
    other = User(name="other", rating=1500)
    db.add(other)
    db.flush()
    db.scalars(select(Attempt)).one().user_id = other.id
    db.commit()
    now = level(client)
    assert now["accuracy"] is None
    assert now["placement"]["done"] == 0


def test_needs_budgets_per_position(url: str, cfg: PipelineConfig) -> None:
    with TestClient(create_app(url=url, cfg=cfg, evaluator=FakeEvaluator())) as c:
        assert c.get("/api/level").status_code == 503
        assert c.post("/api/placement/next").status_code == 503
