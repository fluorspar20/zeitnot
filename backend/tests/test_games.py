"""Import, background analysis and the endpoints, with a fake site and a fake engine."""

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import chess
import polars as pl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from test_api import budgets as two_categories
from test_chesscom import raw
from zeitnot.api.app import create_app
from zeitnot.api.db import make_engine
from zeitnot.api.game_analysis import StockfishLabeler, user_positions
from zeitnot.api.load import ensure_user, load_budgets, migrate
from zeitnot.api.tables import Game, GameAccount, GameImport, GameMove, User
from zeitnot.config import REPO_ROOT, PipelineConfig, Settings
from zeitnot.data.chesscom import PlayerNotFoundError, parse_game
from zeitnot.engine.stockfish import StockfishNotFoundError, find_stockfish
from zeitnot.positions.categories import TRAINABLE


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    cfg = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
    games = cfg.games.model_copy(update={"min_plies": 2, "max_games": 3, "workers": 2})
    return cfg.model_copy(update={"games": games})


class FakeSite:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.asked: list[tuple[str, str]] = []
        self.gate = threading.Event()
        self.gate.set()

    def months(self, username: str) -> list[tuple[str, str]]:
        self.gate.wait(10)
        if username != "anna":
            raise PlayerNotFoundError("Chess.com has no player with this name")
        return sorted(self.data, reverse=True)

    def games(self, username: str, year: str, month: str) -> list[dict[str, Any]]:
        self.asked.append((year, month))
        return self.data[year, month]


class FakeLabeler:
    """The knight move costs 12 points; anything else is best."""

    def __init__(self) -> None:
        self.gate = threading.Event()
        self.gate.set()
        self.broken = False

    def label(self, fen: str, played_uci: str) -> dict[str, Any]:
        self.gate.wait(10)
        if self.broken:
            raise RuntimeError("engine")
        loss = 12.0 if played_uci == "g1f3" else 0.0
        line = {"uci": "a2a3", "cp": 0, "mate": None, "win_pct": 50.0}
        played = {"uci": played_uci, "win_pct": 50.0 - loss, "loss_win_pct": loss}
        return {"lines": [line], "best_win_pct": 50.0, "played": [played]}

    def release(self) -> None:
        pass


def game(n: int, **changes: Any) -> dict[str, Any]:
    return raw(uuid=f"u{n}", end_time=1_790_000_000 + n, **changes)


@pytest.fixture
def url(tmp_path: Path, cfg: PipelineConfig) -> str:
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    migrate(url)
    engine = make_engine(url)
    ensure_user(engine, cfg)
    table = two_categories()
    quiet = table.filter(pl.col("category") == "quiet")
    others = [c for c in TRAINABLE if c not in ("quiet", "tactical")]
    more = [quiet.with_columns(pl.lit(c).alias("category")) for c in others]
    load_budgets(engine, pl.concat([table, *more]), "m0")
    engine.dispose()
    return url


@pytest.fixture
def site() -> FakeSite:
    return FakeSite()


@pytest.fixture
def labeler() -> FakeLabeler:
    return FakeLabeler()


@pytest.fixture
def client(
    url: str, cfg: PipelineConfig, site: FakeSite, labeler: FakeLabeler
) -> Iterator[TestClient]:
    with TestClient(create_app(url=url, cfg=cfg, source=site, labeler=labeler)) as c:
        yield c
        site.gate.set()
        labeler.gate.set()


@pytest.fixture
def db(url: str) -> Iterator[Session]:
    engine = make_engine(url)
    with Session(engine) as s:
        yield s
    engine.dispose()


def wait_for(client: TestClient, ready: Callable[[dict], bool]) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = client.get("/api/games").json()
        if ready(state):
            return state
        time.sleep(0.02)
    raise AssertionError(f"timed out: {state}")


def imported(state: dict) -> bool:
    return state["last_import"] is not None and state["last_import"]["status"] != "running"


def finished(state: dict) -> bool:
    return imported(state) and state["pending"] == 0


def start(client: TestClient, username: str = "Anna") -> None:
    assert client.post("/api/games/import", json={"username": username}).status_code == 202


def test_import_and_analysis(client: TestClient, site: FakeSite) -> None:
    site.data["2026", "09"] = [game(2), game(1, time_control="60")]
    start(client)
    state = wait_for(client, finished)
    assert state["last_import"] == {
        "username": "anna", "status": "done", "message": None,
        "checked": 2, "added": 1, "skipped": {"time_control": 1},
    }  # fmt: skip
    assert [a["username"] for a in state["accounts"]] == ["anna"]
    (g,) = state["games"]
    assert g["played_at"].endswith(("Z", "+00:00"))
    assert g["status"] == "done" and g["weak_moves"] == 1 and g["moves"] == 3
    assert (g["clock_left_s"], g["longest_think_s"], g["longest_think_move"]) == (179.5, 5.0, 2)


def test_times_are_shown_before_the_analysis_is_done(
    client: TestClient, site: FakeSite, labeler: FakeLabeler
) -> None:
    labeler.gate.clear()
    site.data["2026", "09"] = [game(1)]
    start(client)
    state = wait_for(client, imported)
    assert state["pending"] == 1
    assert state["games"][0]["longest_think_s"] == 5.0 and state["games"][0]["weak_moves"] is None


def test_only_the_newest_games_are_fetched(client: TestClient, site: FakeSite) -> None:
    site.data = {
        ("2026", "07"): [game(1)],
        ("2026", "08"): [game(3), game(2)],
        ("2026", "09"): [game(5), game(4)],
    }
    start(client)
    state = wait_for(client, finished)
    assert state["total"] == 3 and site.asked == [("2026", "09"), ("2026", "08")]
    assert state["last_import"]["checked"] == 3
    # Later there is one new game: only that one is added, nothing twice.
    site.data["2026", "09"].insert(0, game(6))
    start(client, "ANNA")
    state = wait_for(client, lambda s: finished(s) and s["total"] == 4)
    assert state["last_import"]["added"] == 1 and len(state["accounts"]) == 1


def test_failures_are_reported(client: TestClient, site: FakeSite) -> None:
    start(client, "nobody")
    state = wait_for(client, imported)
    assert state["last_import"]["status"] == "failed"
    assert "no player" in state["last_import"]["message"] and state["accounts"] == []
    site.data["2026", "09"] = [None]  # type: ignore[list-item]  # a surprise, not an ImportError
    start(client)
    state = wait_for(client, imported)
    assert state["last_import"]["message"] == "The import failed unexpectedly."
    assert client.post("/api/games/import", json={"username": "../x"}).status_code == 422


def test_one_import_at_a_time(client: TestClient, site: FakeSite) -> None:
    site.gate.clear()
    start(client)
    assert client.post("/api/games/import", json={"username": "ben"}).status_code == 409
    site.gate.set()
    wait_for(client, imported)
    start(client)


def test_a_game_that_cannot_be_analysed_does_not_block_the_rest(
    client: TestClient, site: FakeSite, labeler: FakeLabeler
) -> None:
    labeler.broken = True
    site.data["2026", "09"] = [game(1)]
    start(client)
    assert wait_for(client, finished)["games"][0]["status"] == "failed"
    labeler.broken = False
    site.data["2026", "09"].insert(0, game(2))
    start(client)
    state = wait_for(client, lambda s: finished(s) and s["total"] == 2)
    assert [g["status"] for g in state["games"]] == ["done", "failed"]


def test_work_continues_after_a_restart(
    url: str, cfg: PipelineConfig, site: FakeSite, labeler: FakeLabeler, db: Session
) -> None:
    labeler.gate.clear()
    site.data["2026", "09"] = [game(1)]
    with TestClient(create_app(url=url, cfg=cfg, source=site, labeler=labeler)) as c:
        start(c)
        wait_for(c, imported)
        threading.Timer(0.2, labeler.gate.set).start()
    db.add(GameImport(user_id=1, site="chess.com", username="anna", status="running",
                      checked=0, added=0, skipped={}))  # fmt: skip
    db.commit()
    with TestClient(create_app(url=url, cfg=cfg, source=site, labeler=labeler)) as c:
        state = wait_for(c, finished)
        assert state["games"][0]["status"] == "done"
        assert state["last_import"]["message"].startswith("Interrupted")
        start(c)  # not blocked by the interrupted one


def test_removing_an_account_removes_its_games(
    client: TestClient, site: FakeSite, db: Session
) -> None:
    site.data["2026", "09"] = [game(1)]
    start(client)
    account = wait_for(client, finished)["accounts"][0]["id"]
    assert client.delete(f"/api/accounts/{account}").status_code == 204
    for table in (GameAccount, Game, GameMove, GameImport):
        assert db.scalar(select(func.count()).select_from(table)) == 0
    assert client.delete(f"/api/accounts/{account}").status_code == 404


def test_review(client: TestClient, site: FakeSite, labeler: FakeLabeler) -> None:
    labeler.gate.clear()
    site.data["2026", "09"] = [game(1)]
    start(client)
    game_id = wait_for(client, imported)["games"][0]["id"]
    early = client.get(f"/api/games/{game_id}/review").json()
    assert early["summary"] is None and [m["think_s"] for m in early["moves"]][:2] == [1.5, 0.4]
    assert all(m["review"] is None for m in early["moves"])
    labeler.gate.set()
    wait_for(client, finished)
    r = client.get(f"/api/games/{game_id}/review").json()
    assert [m["san"] for m in r["moves"]] == ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]
    assert [m["review"] is not None for m in r["moves"]] == [True, False] * 3
    knight = r["moves"][2]["review"]
    assert knight["weak"] and knight["loss_win_pct"] == 12 and knight["lines"][0]["san"] == "a3"
    assert r["game"]["weak_moves"] == 1 and r["summary"]["think_s"] == 6.5
    assert r["end_fen"] == "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
    assert client.get("/api/games/999/review").status_code == 404


def test_other_users_games_stay_private(
    client: TestClient, db: Session, cfg: PipelineConfig
) -> None:
    other = User(name="other", rating=1500)
    db.add(other)
    db.flush()
    account = GameAccount(user_id=other.id, site="chess.com", username="carl")
    db.add(account)
    db.flush()
    theirs = asdict(parse_game(game(1), "anna", cfg.time_controls, 2))
    db.add(Game(user_id=other.id, account_id=account.id, status="failed", **theirs))
    db.commit()
    assert client.get("/api/games").json()["accounts"] == []
    assert client.delete(f"/api/accounts/{account.id}").status_code == 404
    their_game = db.scalars(select(Game.id)).one()
    assert client.get(f"/api/games/{their_game}/review").status_code == 404


def test_positions_are_those_before_the_users_moves() -> None:
    moves = ["e2e4", "e7e5", "g1f3"]
    white, black = user_positions(moves, "w"), user_positions(moves, "b")
    assert [(ply, uci) for ply, _, uci in white] == [(1, "e2e4"), (3, "g1f3")]
    assert white[0][1] == chess.STARTING_FEN
    assert [(ply, uci) for ply, _, uci in black] == [(2, "e7e5")]
    assert " b " in black[0][1]


@pytest.mark.engine
def test_real_engine_labels_and_recovers(cfg: PipelineConfig) -> None:
    try:
        path = find_stockfish(Settings(_env_file=None))
    except StockfishNotFoundError as e:
        pytest.skip(str(e))
    fast = cfg.engine.model_copy(update={"nodes": 50_000, "played_move_nodes": 20_000})
    labeler = StockfishLabeler(path, cfg.model_copy(update={"engine": fast}))
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    try:
        first = labeler.label(fen, "d8g5")  # loses the queen
        assert first["played"][0]["loss_win_pct"] > 30
        engine = labeler._idle.get()
        engine.close()  # dies while idle
        labeler._idle.put(engine)
        assert labeler.label(fen, "d8g5")["played"] == first["played"]
    finally:
        labeler.release()
