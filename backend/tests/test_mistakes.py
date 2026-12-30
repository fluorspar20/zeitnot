"""My Mistakes: collecting, the queue, answering and the schedule."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from test_api import FakeEvaluator
from test_games import FakeLabeler, FakeSite, cfg, db, finished, game, start, url, wait_for
from zeitnot.api import mistakes
from zeitnot.api.app import create_app
from zeitnot.api.db import make_engine
from zeitnot.api.srs import Schedule, next_schedule
from zeitnot.api.tables import Game, Mistake, MistakeReview, User
from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.data.chesscom import parse_game

__all__ = ["cfg", "db", "url"]  # fixtures

BACKEND = REPO_ROOT / "backend"

# The fake engine: 2.Nf3 (played in every game) loses 12 points, 2.a3 is best.
START = datetime(2026, 12, 1, 20, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.at = START

    def __call__(self) -> datetime:
        return self.at

    def pass_time(self, **delta: float) -> None:
        self.at += timedelta(**delta)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(mistakes, "now", clock)
    return clock


@pytest.fixture
def site() -> FakeSite:
    return FakeSite()


@pytest.fixture
def client(url: str, cfg: PipelineConfig, site: FakeSite, clock: Clock) -> Iterator[TestClient]:
    limits = cfg.mistakes.model_copy(update={"new_per_day": 1})
    app = create_app(
        url=url, cfg=cfg.model_copy(update={"mistakes": limits}), source=site,
        labeler=FakeLabeler(), evaluator=FakeEvaluator(),
    )  # fmt: skip
    with TestClient(app) as c:
        yield c


def play(client: TestClient, site: FakeSite, *games: dict) -> list[dict]:
    site.data["2026", "09"] = list(games)
    start(client)
    state = wait_for(client, lambda s: finished(s) and s["total"] == len(games))
    # Collecting follows the analysis of the last game.
    client.app.state.analyst.close()  # type: ignore[attr-defined]
    return state["games"]


def queue(client: TestClient) -> dict:
    return client.get("/api/mistakes").json()


def serve(client: TestClient, **body: bool) -> dict:
    r = client.post("/api/mistakes/next", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def answer(client: TestClient, serving: dict, move: str | None = "a2a3", time_ms: int = 1000):
    body = {"serving_id": serving["serving_id"], "move_uci": move, "time_ms": time_ms}
    return client.post("/api/mistakes/reviews", json=body)


def test_sm2_schedule() -> None:
    s, gaps = Schedule(), []
    for _ in range(4):
        s = next_schedule(s, "good")
        gaps.append(s.interval_days)
    assert gaps == [1, 6, 16, 45] and s.ease == pytest.approx(2.9)
    slow = next_schedule(s, "hard")
    assert (slow.interval_days, slow.repetitions) == (131, 5) and slow.ease == pytest.approx(2.76)
    assert next_schedule(slow, "again") == Schedule(slow.ease, 1, 0)
    for _ in range(20):
        s = next_schedule(s, "hard")
    assert s.ease == 1.3


def test_a_mistake_is_collected_once_per_position(
    client: TestClient, site: FakeSite, db: Session
) -> None:  # fmt: skip
    play(client, site, game(2), game(1))
    q = queue(client)
    assert (q["total"], q["new"], q["new_waiting"], q["due"], q["next_due_at"]) == (
        1,
        1,
        1,
        0,
        None,
    )
    (card,) = db.scalars(select(Mistake))
    assert card.ply == 3 and db.get_one(Game, card.game_id).site_game_id == "u2"  # the newest


def test_served_like_in_the_trainer(client: TestClient, site: FakeSite) -> None:
    play(client, site, game(1))
    s = serve(client)
    assert s["opp_prev_uci"] == "e7e5" and s["move_number"] == 2 and s["side"] == "w"
    assert s["prev_fen"].split()[1] == "b" and s["fen"].split()[1] == "w"
    # Blitz, quiet or alike, target 1500 + 300: the average for the kind of position.
    assert (s["tc_class"], s["target_rating"], s["budget_s"]) == ("blitz", 1800, 10)
    r = answer(client, s).json()
    assert (r["verdict"], r["within_budget"], r["next_in_days"]) == ("best", True, 1)
    assert r["budgets"]["rapid"]["budget_s"] == 20 and r["lines"][0]["san"] == "a3"
    assert r["game"]["move_san"] == "Nf3" and r["game"]["think_s"] == 5.0
    assert r["game"]["loss_win_pct"] == 12 and r["queue"]["due"] == 0


def test_repetition(client: TestClient, site: FakeSite, clock: Clock) -> None:
    play(client, site, game(1))
    assert answer(client, serve(client)).json()["next_in_days"] == 1
    assert client.post("/api/mistakes/next", json={}).status_code == 404
    clock.pass_time(hours=15)
    assert queue(client)["due"] == 0
    clock.pass_time(hours=1)  # the next morning
    assert queue(client)["due"] == 1
    slow = answer(client, serve(client), time_ms=60_000).json()
    assert (slow["acceptable"], slow["within_budget"], slow["next_in_days"]) == (True, False, 6)
    clock.pass_time(days=6)
    assert answer(client, serve(client), "g1f3").json()["next_in_days"] == 1  # wrong: again
    clock.pass_time(days=1)
    assert answer(client, serve(client), None).json()["verdict"] == "no-move"


def test_only_the_first_answer_counts(client: TestClient, site: FakeSite, db: Session) -> None:
    play(client, site, game(1))
    one, two = serve(client), serve(client)
    assert one["fen"] == two["fen"]
    first = answer(client, one)
    assert answer(client, one).json() == first.json()  # resent
    assert answer(client, one, "g1f3").status_code == 409
    # The same card from a second tab: stored, but the schedule does not advance twice.
    assert answer(client, two).json()["next_in_days"] == 1
    assert db.scalars(select(Mistake.repetitions)).one() == 1
    assert client.post(
        "/api/mistakes/reviews", json={"serving_id": 99, "time_ms": 1}
    ).status_code == 404  # fmt: skip
    third = db.scalars(select(MistakeReview)).all()
    assert [r.grade for r in third] == ["good", "good"]


def test_new_ones_are_limited_per_day(
    client: TestClient, site: FakeSite, clock: Clock, db: Session
) -> None:  # fmt: skip
    other = game(1)
    other["pgn"] = other["pgn"].replace("e4", "d4").replace("e5", "d5").replace("Bb5", "Bf4")
    play(client, site, game(2), other)
    q = queue(client)
    assert (q["new"], q["new_waiting"]) == (1, 2)
    first = serve(client)
    assert first["opp_prev_uci"] == "e7e5"  # from the newest game
    r = answer(client, first).json()
    assert (r["queue"]["new"], r["queue"]["new_waiting"]) == (0, 1)
    assert client.post("/api/mistakes/next", json={}).status_code == 404
    client.delete(f"/api/mistakes/{r['mistake_id']}")
    assert queue(client)["new"] == 0  # removing it does not free its place
    assert serve(client, extra=True)["opp_prev_uci"] == "d7d5"
    clock.pass_time(hours=16)
    assert queue(client)["new"] == 1


def test_adding_and_removing_by_hand(client: TestClient, site: FakeSite) -> None:
    (g,) = play(client, site, game(1))
    review = client.get(f"/api/games/{g['id']}/review").json()["moves"]
    first, knight, bishop = (review[i]["review"] for i in (0, 2, 4))
    assert not first["can_practice"]  # no move of the opponent before it
    assert knight["can_practice"] and knight["mistake_id"] and bishop["mistake_id"] is None

    def add(ply: int):
        return client.post("/api/mistakes", json={"game_id": g["id"], "ply": ply})

    added = add(5).json()["id"]
    assert add(5).json()["id"] == added and queue(client)["total"] == 2
    assert serve(client)["move_number"] == 3  # chosen by hand comes first
    assert client.delete(f"/api/mistakes/{knight['mistake_id']}").status_code == 204
    assert queue(client)["total"] == 1
    assert add(3).json()["id"] == knight["mistake_id"]  # and back
    assert add(1).status_code == 422
    assert add(2).status_code == 404 and add(99).status_code == 404  # not the user's moves


def test_a_removed_card_does_not_come_back_with_another_game(
    client: TestClient, site: FakeSite
) -> None:
    site.data["2026", "09"] = [game(1)]
    start(client)
    wait_for(client, lambda s: finished(s) and queue(client)["total"] == 1)
    r = answer(client, serve(client)).json()
    client.delete(f"/api/mistakes/{r['mistake_id']}")
    play(client, site, game(2), game(1))
    assert queue(client)["total"] == 0


def test_removing_the_account_removes_the_cards(
    client: TestClient, site: FakeSite, db: Session
) -> None:  # fmt: skip
    play(client, site, game(1))
    answer(client, serve(client))
    account = client.get("/api/games").json()["accounts"][0]["id"]
    assert client.delete(f"/api/accounts/{account}").status_code == 204
    assert queue(client)["total"] == 0
    assert db.scalars(select(MistakeReview.id)).all() == []


def test_other_users_cards_stay_private(
    client: TestClient, site: FakeSite, db: Session
) -> None:  # fmt: skip
    (g,) = play(client, site, game(1))
    serving = serve(client)
    other = User(name="other", rating=1500)
    db.add(other)
    db.flush()
    for table in (Game, Mistake, MistakeReview):
        for row in db.scalars(select(table)):
            row.user_id = other.id
    db.commit()
    card = db.scalars(select(Mistake.id)).one()
    assert queue(client)["total"] == 0
    assert client.post("/api/mistakes/next", json={"extra": True}).status_code == 404
    assert answer(client, serving).status_code == 404
    assert client.delete(f"/api/mistakes/{card}").status_code == 404
    assert client.post("/api/mistakes", json={"game_id": g["id"], "ply": 3}).status_code == 404


def test_games_from_before_are_collected_after_the_update(
    tmp_path: Path, cfg: PipelineConfig
) -> None:  # fmt: skip
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0005")
    engine = make_engine(url)
    stored = asdict(parse_game(game(1), "anna", cfg.time_controls, 2))
    row = {k: json.dumps(v) if isinstance(v, list) else v for k, v in stored.items()}
    row |= {"id": 1, "user_id": 1, "account_id": 1, "status": "done", "played_at": "2026-09-01"}
    line = {"uci": "a2a3", "cp": 0, "mate": None, "win_pct": 50.0}
    move = {
        "game_id": 1, "ply": 3, "lines": json.dumps([line]), "best_win_pct": 50,
        "played_win_pct": 38, "loss_win_pct": 12,
    }  # fmt: skip
    with engine.begin() as c:
        for table, values in (
            ("users", {"id": 1, "name": "x", "rating": 1500, "created_at": "2026-09-01"}),
            ("game_accounts", {"id": 1, "user_id": 1, "site": "chess.com", "username": "anna",
                               "created_at": "2026-09-01"}),
            ("games", row),
            ("game_moves", move),
        ):  # fmt: skip
            names = ", ".join(values)
            marks = ", ".join(f":{k}" for k in values)
            c.execute(text(f"INSERT INTO {table} ({names}) VALUES ({marks})"), values)
    command.upgrade(config, "head")
    with Session(engine) as s:
        (old,) = s.scalars(select(Game))
        assert old.mistakes_collected is False
        mistakes.collect(s, old, cfg)
        s.commit()
        assert s.scalars(select(Mistake.ply)).all() == [3]
    command.downgrade(config, "base")
    engine.dispose()
