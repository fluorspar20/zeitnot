import random
from collections import Counter
from pathlib import Path

import chess
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from zeitnot.api.app import create_app
from zeitnot.api.budgets import category_budgets
from zeitnot.api.db import make_engine
from zeitnot.api.grading import (
    EngineUnavailableError,
    IllegalMoveError,
    StockfishEvaluator,
    grade_move,
)
from zeitnot.api.load import (
    eligible_range,
    ensure_user,
    load_budgets,
    load_position_budgets,
    load_position_moves,
    load_positions,
    migrate,
)
from zeitnot.api.selection import pick_position
from zeitnot.api.tables import Attempt, Serving
from zeitnot.config import REPO_ROOT, PipelineConfig, Settings
from zeitnot.engine.stockfish import StockfishNotFoundError, find_stockfish
from zeitnot.positions.pool import POOL_COLUMNS

# After 1.e4 e5 2.Nf3, Black to move.
FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
PREV = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
LINES = [
    {"uci": "b8c6", "cp": -20, "mate": None, "win_pct": 48.0},
    {"uci": "g8f6", "cp": -30, "mate": None, "win_pct": 47.0},
    {"uci": "f7f6", "cp": -150, "mate": None, "win_pct": 36.0},
]


class FakeEvaluator:
    """Every move outside the stored lines is worth the same."""

    def __init__(self) -> None:
        self.value = 45.0
        self.calls = 0
        self.available = True

    def win_pct(self, board: chess.Board, move: chess.Move) -> float:
        self.calls += 1
        if not self.available:
            raise EngineUnavailableError("no engine")
        return self.value

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    """Budgets per category; the tests of budgets per position switch the model."""
    cfg = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
    return with_model(cfg, "m0")


def with_model(cfg: PipelineConfig, model: str) -> PipelineConfig:
    trainer = cfg.trainer.model_copy(update={"budget_model": model})
    return cfg.model_copy(update={"trainer": trainer})


def pool(rows: list[tuple[str, str, int]]) -> pl.DataFrame:
    """rows: (position id, category, source rating)"""
    return pl.DataFrame([
        {
            "position_id": pid, "fen": FEN, "prev_fen": PREV, "opp_prev_uci": "g1f3",
            "category": category, "phase": "opening", "move_number": 2, "side": "b",
            "best_uci": "b8c6", "best_win_pct": 48.0, "lines": LINES,
            "n_acceptable_lines": 2, "gap_1_2": 1.0, "source_game_id": "abcdefgh",
            "source_month": "2026-06", "source_tc_class": "blitz", "source_rating": rating,
        }
        for pid, category, rating in rows
    ]).select(POOL_COLUMNS)  # fmt: skip


def budgets() -> pl.DataFrame:
    rows = [
        {"tc_class": tc, "category": cat, "rating": r, "budget_s": k * b,
         "budget_strict_s": k * b / 2, "p_inf": p, "sparse": r == 3000}
        for tc, k in (("blitz", 1), ("rapid", 2))
        for cat in ("quiet", "tactical")
        for r, b, p in ((400, 20.0, 0.4), (1800, 10.0, 0.6), (1900, 8.0, 0.7), (3000, 4.0, 0.9))
    ]  # fmt: skip
    return pl.DataFrame(rows)


@pytest.fixture
def url(tmp_path: Path, cfg: PipelineConfig) -> str:
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    migrate(url)
    engine = make_engine(url)
    load_positions(engine, pool([("Q1", "quiet", 1800), ("Q2", "quiet", 1750)]))
    load_budgets(engine, budgets(), "m0")
    ensure_user(engine, cfg)  # rating 1500, offset 300 -> target 1800
    engine.dispose()
    return url


@pytest.fixture
def evaluator() -> FakeEvaluator:
    return FakeEvaluator()


@pytest.fixture
def client(url: str, cfg: PipelineConfig, evaluator: FakeEvaluator):
    app = create_app(url=url, cfg=cfg, evaluator=evaluator, rng=random.Random(1))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def db(url: str):
    engine = make_engine(url)
    with Session(engine) as s:
        yield s
    engine.dispose()


def serve(client: TestClient, **body: str) -> dict:
    r = client.post("/api/positions/next", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def answer(client: TestClient, serving_id: int, move: str | None, time_ms: int = 5000):
    body = {"serving_id": serving_id, "move_uci": move, "time_ms": time_ms}
    return client.post("/api/attempts", json=body)


# --- serving -----------------------------------------------------------------


def test_served_position_does_not_reveal_the_answer(client: TestClient) -> None:
    p = serve(client)
    assert p["fen"] == FEN and p["prev_fen"] == PREV and p["opp_prev_uci"] == "g1f3"
    assert p["tc_class"] == "blitz" and p["target_rating"] == 1800 and p["budget_s"] == 10.0
    assert not {"category", "lines", "best_uci", "n_acceptable_lines", "phase"} & set(p)


def test_class_can_be_chosen_per_position(client: TestClient) -> None:
    assert serve(client, tc_class="rapid")["budget_s"] == 20.0
    assert client.post("/api/positions/next", json={"tc_class": "bullet"}).status_code == 422


def test_positions_do_not_repeat_and_run_out(client: TestClient, db: Session) -> None:
    serve(client)
    serve(client)
    assert client.post("/api/positions/next", json={}).status_code == 404
    servings = db.scalars(select(Serving).order_by(Serving.id)).all()
    assert {s.position_id for s in servings} == {"Q1", "Q2"}
    assert [s.propensity for s in servings] == [0.5, 1.0]  # two unseen, then one


def pick(db: Session, rng: random.Random, **kw):
    args = {"user_id": 1, "target": 1800, "mix": {"quiet": 1.0, "tactical": 3.0}, "window": 200,
            "min_candidates": 1, "max_half_width": 3000,
            "tc_class": "blitz", "model": "m0"}  # fmt: skip
    return pick_position(db, rng, **(args | kw))


def test_propensity_matches_how_often_positions_are_picked(url: str, db: Session) -> None:
    rows = [("Q1", "quiet", 1800), ("Q2", "quiet", 1750), ("T1", "tactical", 1900)]
    load_positions(db.get_bind(), pool(rows))
    rng, n = random.Random(0), 2000
    counts: Counter[str] = Counter()
    stated: dict[str, float] = {}
    for _ in range(n):
        p = pick(db, rng)
        counts[p.position.id] += 1
        stated[p.position.id] = p.propensity
    assert stated == {"Q1": 0.125, "Q2": 0.125, "T1": 0.75}
    for pid, prob in stated.items():
        assert counts[pid] / n == pytest.approx(prob, abs=0.04)


def test_empty_categories_are_renormalized_away(db: Session) -> None:
    assert pick(db, random.Random(0)).propensity == 0.5  # no tactical positions loaded
    assert pick(db, random.Random(0), mix={"tactical": 1.0}) is None


def test_rating_window_widens_only_when_needed(db: Session) -> None:
    load_positions(db.get_bind(), pool([("near", "quiet", 1900), ("far", "quiet", 2500)]))
    only_quiet = {"quiet": 1.0}
    assert pick(db, random.Random(0), mix=only_quiet).position.id == "near"
    wide = {pick(db, random.Random(i), mix=only_quiet, min_candidates=2).position.id
            for i in range(20)}  # fmt: skip
    assert wide == {"near", "far"}


# --- budgets -----------------------------------------------------------------


def test_budgets_interpolate_and_clamp(db: Session) -> None:
    mid = category_budgets(db, "m0", "quiet", 1850)
    assert mid["blitz"].budget_s == pytest.approx(9.0)
    assert mid["blitz"].solve_rate == pytest.approx(0.65)
    assert mid["rapid"].seconds("strict") == pytest.approx(9.0)
    assert not category_budgets(db, "m0", "quiet", 1900)["blitz"].sparse  # exactly on a solid row
    assert category_budgets(db, "m0", "quiet", 1950)["blitz"].sparse
    assert category_budgets(db, "m0", "quiet", 100)["blitz"].budget_s == 20.0
    assert category_budgets(db, "m0", "quiet", 9999)["blitz"].budget_s == 4.0


GRID = [400, 1800, 1900, 3000]


def position_budgets(solve: dict[str, list[float]]) -> pl.DataFrame:
    return pl.DataFrame([
        {"position_id": pid, "tc_class": tc, "budget_s": [k * b for b in (40.0, 12.0, 6.0, 3.0)],
         "budget_strict_s": [k * b for b in (20.0, 6.0, 3.0, 3.0)], "solve_rate": p}
        for pid, p in solve.items() for tc, k in (("blitz", 1), ("rapid", 2))
    ])  # fmt: skip


@pytest.fixture
def per_position(url: str, db: Session, cfg: PipelineConfig, evaluator: FakeEvaluator):
    """Q1 suits a target of 1800, Q2 is too easy for it."""
    m2 = with_model(cfg, "m2")
    rates = {"Q1": [0.1, 0.5, 0.6, 0.8], "Q2": [0.5, 0.95, 0.97, 0.99]}
    load_position_budgets(db.get_bind(), position_budgets(rates), "m2", GRID, m2)
    moves = {"b8c6": [0.1, 0.5], "g8f6": [0.1, 0.1], "d7d6": [0.6, 0.2], "f7f6": [0.1, 0.05],
             "a7a6": [0.05, 0.04], "h7h6": [0.04, 0.02]}  # fmt: skip
    table = pl.DataFrame({
        "position_id": ["Q1"], "uci": [list(moves)], "share": [list(moves.values())],
    })  # fmt: skip
    load_position_moves(db.get_bind(), table, [600, 2600])
    app = create_app(url=url, cfg=m2, evaluator=evaluator, rng=random.Random(1))
    with TestClient(app) as c:
        yield c


def test_eligible_range_is_exact() -> None:
    ratings = [400, 600, 800]
    solve = np.array([[0.1, 0.3, 0.95], [0.3, 0.3, 0.9], [0.95, 0.96, 0.97], [0.0, 0.1, 0.19]])
    first, last = eligible_range(ratings, solve, 0.2, 0.9)
    assert list(zip(first, last, strict=True))[:2] == [(500, 784), (400, 800)]
    assert (first[2:] > last[2:]).all()
    for i, row in enumerate(solve):
        for r in range(400, 801):
            assert (first[i] <= r <= last[i]) == (0.2 <= np.interp(r, ratings, row) <= 0.9)


def test_only_suitable_positions_are_served(per_position: TestClient, db: Session) -> None:
    p = serve(per_position)
    assert p["budget_s"] == 12.0
    assert per_position.post("/api/positions/next", json={}).status_code == 404  # Q2: too easy
    s = db.scalars(select(Serving)).one()
    assert (s.position_id, s.budget_model, s.propensity) == ("Q1", "m2", 1.0)


def test_missing_budgets_say_what_to_do(url: str, cfg: PipelineConfig) -> None:
    app = create_app(url=url, cfg=with_model(cfg, "m2"), evaluator=FakeEvaluator())
    with TestClient(app) as c:
        r = c.post("/api/positions/next", json={})
    assert r.status_code == 503 and "load_app_db" in r.json()["detail"]


def test_result_with_budgets_per_position(per_position: TestClient) -> None:
    r = answer(per_position, serve(per_position)["serving_id"], "a7a6", 14_000).json()
    assert {c: (b["budget_s"], b["within"], b["solve_rate"], b["sparse"])
            for c, b in r["budgets"].items()} == {
        "blitz": (12.0, False, 0.5, False), "rapid": (24.0, True, 0.5, False),
    }  # fmt: skip
    # 1800 is 60% of the way from 600 to 2600. a6 is the user's own move (45 of 48: good).
    assert [(m["san"], round(m["share"], 3), m["acceptable"]) for m in r["human_moves"]] == [
        ("d6", 0.36, False), ("Nc6", 0.34, True), ("Nf6", 0.1, True), ("f6", 0.07, False),
        ("a6", 0.044, True),
    ]  # fmt: skip


def test_ratings_beyond_the_human_model_are_flagged(per_position: TestClient) -> None:
    per_position.put("/api/settings", json=body(rating=2700, strictness="median"))
    r = answer(per_position, serve(per_position)["serving_id"], "b8c6").json()
    assert all(b["sparse"] for b in r["budgets"].values())


# --- attempts ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("move", "verdict", "graded_by"),
    [
        ("b8c6", "best", "lines"),
        ("g8f6", "acceptable", "lines"),
        ("f7f6", "inaccurate", "lines"),
        ("d7d6", "acceptable", "engine"),  # 48 - 45 = 3 points
    ],
)
def test_grading(client: TestClient, move: str, verdict: str, graded_by: str) -> None:
    r = answer(client, serve(client)["serving_id"], move).json()
    assert (r["verdict"], r["graded_by"]) == (verdict, graded_by)
    assert r["acceptable"] == (verdict != "inaccurate")


def test_result_reveals_everything(client: TestClient) -> None:
    r = answer(client, serve(client)["serving_id"], "g8f6", 14_000).json()
    assert r["move_san"] == "Nf6" and r["loss_win_pct"] == 1.0
    assert r["category"] == "quiet"
    assert [(x["san"], x["acceptable"]) for x in r["lines"]] == [
        ("Nc6", True), ("Nf6", True), ("f6", False),
    ]  # fmt: skip
    # 14 s: too slow for blitz (10 s), fine for rapid (20 s).
    assert not r["within_budget"]
    assert {c: b["within"] for c, b in r["budgets"].items()} == {"blitz": False, "rapid": True}
    assert r["budgets"]["blitz"]["solve_rate"] == 0.6
    assert r["source_url"] == "https://lichess.org/abcdefgh#3"


def test_grace_period(client: TestClient) -> None:
    assert answer(client, serve(client)["serving_id"], "b8c6", 10_500).json()["within_budget"]
    late = answer(client, serve(client)["serving_id"], "b8c6", 10_501).json()
    assert not late["within_budget"] and late["verdict"] == "best"


def test_time_out_without_a_move(client: TestClient, db: Session) -> None:
    r = answer(client, serve(client)["serving_id"], None, 10_000).json()
    assert r["verdict"] == "no-move" and not r["within_budget"] and not r["acceptable"]
    assert not any(b["within"] for b in r["budgets"].values())
    a = db.scalars(select(Attempt)).one()
    assert a.move_uci is None and a.loss_win_pct is None and a.graded_by is None


def test_attempt_keeps_the_terms_it_was_served_with(client: TestClient, db: Session) -> None:
    p = serve(client)
    s = client.get("/api/settings").json()
    s = {k: v for k, v in s.items() if k not in ("target_rating", "limits")}
    changed = s | {"rating": 2500, "strictness": "strict"}
    assert client.put("/api/settings", json=changed).status_code == 200
    r = answer(client, p["serving_id"], "b8c6").json()
    assert r["target_rating"] == 1800 and r["budgets"]["blitz"]["budget_s"] == 10.0
    a = db.scalars(select(Attempt)).one()
    assert (a.budget_s, a.strictness, a.propensity, a.mode) == (10.0, "median", 0.5, "mix")


def test_resending_returns_the_same_attempt(client: TestClient, db: Session) -> None:
    sid = serve(client)["serving_id"]
    first = answer(client, sid, "d7d6")
    assert answer(client, sid, "d7d6").json() == first.json()
    assert answer(client, sid, "b8c6").status_code == 409  # no second try
    assert len(db.scalars(select(Attempt)).all()) == 1


def test_bad_requests_store_nothing(
    client: TestClient, db: Session, evaluator: FakeEvaluator
) -> None:
    sid = serve(client)["serving_id"]
    assert answer(client, sid, "e2e4").status_code == 422  # not Black's move
    assert answer(client, sid, "nonsense").status_code == 422
    assert answer(client, sid, "0000").status_code == 422  # null move
    assert answer(client, sid, "b8c6", -1).status_code == 422
    assert answer(client, 999, "b8c6").status_code == 404
    evaluator.available = False
    assert answer(client, sid, "d7d6").status_code == 503
    assert db.scalars(select(Attempt)).all() == []
    evaluator.available = True
    assert answer(client, sid, "d7d6").status_code == 200  # the attempt was not lost


# --- settings ----------------------------------------------------------------


def body(**changes: object) -> dict:
    return {
        "rating": 1500, "target_offset": 300, "default_class": "rapid", "strictness": "strict",
        "category_mix": {"quiet": 2}, "continue_after_budget": False,
    } | changes  # fmt: skip


def test_settings_round_trip_and_apply(client: TestClient) -> None:
    out = client.put("/api/settings", json=body(target_offset=400)).json()
    assert out == client.get("/api/settings").json()
    assert out["target_rating"] == 1900
    assert out["category_mix"]["quiet"] == 2 and out["category_mix"]["tactical"] == 0
    p = serve(client)
    assert p["tc_class"] == "rapid" and p["budget_s"] == 8.0  # rapid 16 s, strict half
    assert p["continue_after_budget"] is False


def test_target_stays_inside_the_budget_grid(client: TestClient) -> None:
    out = client.put("/api/settings", json=body(rating=2900)).json()
    assert out["target_rating"] == out["limits"]["target_max"] == 3000


@pytest.mark.parametrize(
    "bad",
    [
        {"rating": 100}, {"rating": 4000}, {"target_offset": -1}, {"target_offset": 5000},
        {"default_class": "bullet"}, {"strictness": "loose"}, {"category_mix": {}},
        {"category_mix": {"quiet": 0}}, {"category_mix": {"quiet": -1}},
        {"category_mix": {"forced": 1}}, {"unknown": 1},
    ],
)  # fmt: skip
def test_invalid_settings_are_rejected(client: TestClient, bad: dict) -> None:
    before = client.get("/api/settings").json()
    assert client.put("/api/settings", json=body(**bad)).status_code == 422
    assert client.get("/api/settings").json() == before


def test_empty_database_says_what_to_do(tmp_path: Path, cfg: PipelineConfig) -> None:
    url = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    migrate(url)
    with TestClient(create_app(url=url, cfg=cfg, evaluator=FakeEvaluator())) as c:
        r = c.get("/api/settings")
    assert r.status_code == 503 and "load_app_db" in r.json()["detail"]


# --- real engine -------------------------------------------------------------


@pytest.mark.engine
def test_stockfish_evaluator_grades_and_recovers(cfg: PipelineConfig) -> None:
    try:
        path = find_stockfish(Settings(_env_file=None))
    except StockfishNotFoundError as e:
        pytest.skip(str(e))
    ev = StockfishEvaluator(path, cfg.engine, cfg.acceptability)
    try:
        ok = grade_move(FEN, "d7d6", LINES, ev, cfg.acceptability)
        assert ok.graded_by == "engine" and ok.loss_win_pct < 15
        blunder = grade_move(FEN, "d8g5", LINES, ev, cfg.acceptability)  # Nxg5 wins the queen
        assert not blunder.acceptable and blunder.loss_win_pct > 30
        with pytest.raises(IllegalMoveError):
            grade_move(FEN, "e8e6", LINES, ev, cfg.acceptability)
        ev._engine.close()  # engine dies: the next request starts a new one, same verdict
        assert grade_move(FEN, "d7d6", LINES, ev, cfg.acceptability) == ok
    finally:
        ev.close()


def test_missing_engine_is_reported(cfg: PipelineConfig) -> None:
    ev = StockfishEvaluator(None, cfg.engine, cfg.acceptability)
    with pytest.raises(EngineUnavailableError):
        grade_move(FEN, "d7d6", LINES, ev, cfg.acceptability)
