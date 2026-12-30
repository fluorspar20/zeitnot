"""Think or move?: which positions are shown, and how answers count."""

import random
from collections import Counter
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from test_api import GRID, FakeEvaluator, cfg, db, pool, position_budgets, url, with_model
from zeitnot.api.app import create_app
from zeitnot.api.drill import pick
from zeitnot.api.load import load_position_budgets, load_positions
from zeitnot.api.tables import DrillItem, User
from zeitnot.config import PipelineConfig

__all__ = ["cfg", "db", "url"]  # fixtures

# Solve rates at 400 / 1800 / 1900 / 3000; the user is rated 1500.
HARD, EASY, MIDDLE = [0.1, 0.4, 0.5, 0.8], [0.8, 0.95, 0.95, 0.99], [0.6, 0.7, 0.8, 0.9]
POSITIONS = {
    "sharp-hard": ("tactical", 1500, HARD),
    "sharp-hard-far": ("only-move", 2300, HARD),
    "sharp-easy": ("tactical", 1500, EASY),
    "sharp-middle": ("defensive", 1500, MIDDLE),
    "calm-hard": ("quiet", 1500, HARD),
    "calm-easy": ("endgame", 1500, EASY),
    "calm-middle": ("quiet", 1500, MIDDLE),
}


@pytest.fixture
def app_cfg(cfg: PipelineConfig) -> PipelineConfig:
    return with_model(cfg, "m2")


@pytest.fixture
def client(url: str, db: Session, app_cfg: PipelineConfig) -> Iterator[TestClient]:
    load_positions(db.get_bind(), pool([(k, c, r) for k, (c, r, _) in POSITIONS.items()]))
    rates = {k: p for k, (_, _, p) in POSITIONS.items()}
    load_position_budgets(db.get_bind(), position_budgets(rates), "m2", GRID, app_cfg)
    app = create_app(url=url, cfg=app_cfg, evaluator=FakeEvaluator(), rng=random.Random(3))
    with TestClient(app) as c:
        yield c


def draw(db: Session, cfg: PipelineConfig, critical: bool, rating: int = 1500):
    found = pick(
        db, random.Random(1), user_id=1, rating=rating, tc_class="blitz", critical=critical,
        cfg=cfg,
    )  # fmt: skip
    return found and (found[0].id, round(found[1], 3))


def serve(client: TestClient) -> dict:
    r = client.post("/api/criticality/next")
    assert r.status_code == 200, r.text
    return r.json()


def answer(client: TestClient, drill_id: int, critical: bool, time_ms: int = 2000):
    body = {"drill_id": drill_id, "critical": critical, "time_ms": time_ms}
    return client.post("/api/criticality/answers", json=body)


def test_only_clear_cases_are_drawn(
    client: TestClient, db: Session, app_cfg: PipelineConfig
) -> None:  # fmt: skip
    assert draw(db, app_cfg, False) == ("calm-easy", 0.082)
    assert draw(db, app_cfg, True) == ("sharp-hard", 0.664)  # the source rating is nearest
    # Seen positions are not repeated; then the search goes further from the user's rating.
    db.add(
        DrillItem(user_id=1, position_id="sharp-hard", rating=1500, tc_class="blitz",
                  critical=True, error_rate=0.6)
    )  # fmt: skip
    db.commit()
    assert draw(db, app_cfg, True) == ("sharp-hard-far", 0.664)
    # What is hard depends on the rating: at 3000 only 20% go wrong here.
    assert draw(db, app_cfg, True, rating=3000) is None


def test_the_position_does_not_give_the_answer_away(client: TestClient) -> None:
    assert set(serve(client)) == {
        "drill_id", "fen", "prev_fen", "opp_prev_uci", "move_number", "side", "tc_class", "show_s",
    }  # fmt: skip


def test_answers_and_hit_rates(client: TestClient, db: Session) -> None:
    seen = Counter()
    while (r := client.post("/api/criticality/next")).status_code == 200:
        out = answer(client, r.json()["drill_id"], True).json()  # always "slow down"
        seen[out["critical"]] += 1
        assert out["correct"] == out["critical"]
        assert out["lines"][0]["san"] == "Nc6"
    assert seen[True] >= 1
    s = client.get("/api/criticality").json()
    assert s == out["stats"]
    assert s["critical"] == {"correct": seen[True], "shown": seen[True]}
    assert s["calm"] == {"correct": 0, "shown": seen[False]}


def test_only_the_first_answer_counts(client: TestClient) -> None:
    item = serve(client)["drill_id"]
    first = answer(client, item, True)
    assert answer(client, item, True).json() == first.json()
    assert answer(client, item, False).status_code == 409
    s = client.get("/api/criticality").json()
    assert s["critical"]["shown"] + s["calm"]["shown"] == 1


def test_drilled_positions_are_not_served_in_the_trainer(
    client: TestClient, db: Session
) -> None:  # fmt: skip
    for key in POSITIONS:
        db.add(
            DrillItem(user_id=1, position_id=key, rating=1500, tc_class="blitz", critical=True,
                      error_rate=0.6)
        )  # fmt: skip
    db.commit()
    r = client.post("/api/positions/next", json={})
    assert r.status_code == 404


def test_other_users_items_stay_private(client: TestClient, db: Session) -> None:
    item = serve(client)["drill_id"]
    other = User(name="other", rating=1500)
    db.add(other)
    db.flush()
    db.scalars(select(DrillItem)).one().user_id = other.id
    db.commit()
    assert answer(client, item, True).status_code == 404


def test_needs_budgets_per_position(url: str, cfg: PipelineConfig) -> None:
    with TestClient(create_app(url=url, cfg=cfg, evaluator=FakeEvaluator())) as c:
        assert c.post("/api/criticality/next").status_code == 503
