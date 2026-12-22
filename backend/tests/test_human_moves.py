import math

import chess
import polars as pl
import pytest

from zeitnot.positions.human_moves import (
    HISTORY,
    build_features,
    build_requests,
    popular_moves,
    reference_features,
    reference_requests,
)

GAME = [
    "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6", "f1e2", "e7e5",
]  # fmt: skip


def fen_before(ply: int) -> str:
    board = chess.Board()
    for uci in GAME[: ply - 1]:
        board.push_uci(uci)
    return board.fen()


def moves() -> pl.LazyFrame:
    n = len(GAME)
    return pl.LazyFrame(
        {"game_id": ["g"] * n, "ply": range(1, n + 1), "uci": GAME},
        schema_overrides={"ply": pl.Int16},
    )


def obs(*plies: int, fen: str | None = None) -> pl.LazyFrame:
    return pl.LazyFrame(
        [
            {
                "game_id": "g", "ply": p, "position_id": f"P{p}", "fen": fen or fen_before(p),
                "mover_elo": 1500, "opp_elo": 1700, "y": True, "best_uci": GAME[p - 1],
                "opp_prev_uci": GAME[p - 2],
            }
            for p in plies
        ],
        schema_overrides={"ply": pl.Int16},
    )  # fmt: skip


def test_requests_hold_the_positions_before_each_decision() -> None:
    r = build_requests(obs(4, 11), moves(), workers=1)
    assert r["request_id"].to_list() == [0, 1, 2, 3]
    rows = {(x["ply"], x["kind"]): x for x in r.iter_rows(named=True)}
    # Nothing at or after the decision may appear: the last position is the one faced.
    assert rows[4, "now"]["fens"] == [fen_before(p) for p in (1, 2, 3, 4)]
    assert rows[4, "before"]["fens"] == [fen_before(p) for p in (1, 2, 3)]
    assert rows[11, "now"]["fens"] == [fen_before(p) for p in range(4, 12)]
    assert rows[11, "before"]["fens"] == [fen_before(p) for p in range(3, 11)]
    assert len(rows[11, "now"]["fens"]) == HISTORY
    # The earlier position is the opponent's decision, so the ratings swap.
    assert (rows[4, "now"]["self_elo"], rows[4, "now"]["oppo_elo"]) == (1500, 1700)
    assert (rows[4, "before"]["self_elo"], rows[4, "before"]["oppo_elo"]) == (1700, 1500)


def test_a_replay_mismatch_is_an_error() -> None:
    with pytest.raises(ValueError, match="replay failed"):
        build_requests(obs(4, fen=fen_before(5)), moves(), workers=1)


def predictions() -> pl.LazyFrame:
    return pl.LazyFrame(
        {  # request 0 = "before", 1 = "now" (sorted by kind)
            "request_id": [0, 1],
            "uci": [["g1f3", "b1c3"], ["d7d6", "b8c6", "e7e6"]],
            "p": [[0.9, 0.1], [0.5, 0.3, 0.2]],
        },
        schema_overrides={"request_id": pl.UInt32},
    )


def labels() -> pl.LazyFrame:
    lines = [("d7d6", 50.0), ("e7e6", 46.0), ("b8c6", 40.0)]
    return pl.LazyFrame(
        {"position_id": ["P4"], "lines": [[{"uci": u, "win_pct": w} for u, w in lines]]}
    )


def test_features_by_hand() -> None:
    r = build_requests(obs(4), moves(), workers=1).lazy()
    f = build_features(obs(4), labels(), r, predictions(), tau=5.0).row(0, named=True)
    assert f["human_p_best"] == pytest.approx(0.5)
    assert f["human_p_acceptable"] == pytest.approx(0.7)  # d6 and e6; Nc6 loses 10 points
    assert f["human_p_top"] == pytest.approx(0.5)
    assert f["human_entropy"] == pytest.approx(-sum(p * math.log(p) for p in (0.5, 0.3, 0.2)))
    assert f["human_p_opp_move"] == pytest.approx(0.9)


def test_missing_predictions_are_an_error() -> None:
    r = build_requests(obs(4), moves(), workers=1).lazy()
    only_now = predictions().filter(pl.col("request_id") == 1)
    with pytest.raises(ValueError, match="incomplete"):
        build_features(obs(4), labels(), r, only_now, tau=5.0)


def test_reference_ratings_by_hand() -> None:
    asked = pl.LazyFrame({
        "request_id": [0, 1, 2], "game_id": ["g", "g", "h"], "ply": [4, 4, 6],
        "kind": ["before", "now", "now"], "fens": [["x"], ["x", "y"], ["z"]],
        "self_elo": [900, 900, 900], "oppo_elo": [950, 950, 950],
    })  # fmt: skip
    wanted = pl.LazyFrame({
        "game_id": ["g"], "ply": [4], "position_id": [7], "best_uci": ["e2e4"],
    })  # fmt: skip
    r = reference_requests(asked, wanted, [1100, 2100])
    assert r.select("request_id", "ply", "self_elo", "oppo_elo").rows() == [
        (0, 4, 1100, 1100), (1, 4, 2100, 2100)
    ]  # fmt: skip
    assert r["fens"].to_list() == [["x", "y"]] * 2
    lines = pl.LazyFrame({"position_id": [7], "lines": [[
        {"uci": "e2e4", "win_pct": 60.0}, {"uci": "d2d4", "win_pct": 57.0},
        {"uci": "a2a3", "win_pct": 40.0},
    ]]})  # fmt: skip
    moves = ["e2e4", "d2d4", "a2a3"]
    guesses = pl.LazyFrame({
        "request_id": [0, 1], "uci": [moves, moves], "p": [[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]],
    })  # fmt: skip
    f = reference_features(wanted, lines, r.lazy(), guesses, tau=5.0).row(0, named=True)
    assert f["human_p_best_1100"] == pytest.approx(0.2)
    assert f["human_p_acceptable_1100"] == pytest.approx(0.5)
    assert f["human_p_top_1100"] == pytest.approx(0.5)
    assert f["human_p_acceptable_2100"] == pytest.approx(0.9)
    assert f["human_entropy_2100"] < f["human_entropy_1100"]


def test_popular_moves_keep_engine_lines_and_the_top_at_any_rating() -> None:
    positions = pl.DataFrame({
        "position_id": ["P"], "game_id": ["g"], "ply": [3], "lines": [[{"uci": "e"}]],
    })  # fmt: skip
    requests = pl.DataFrame({
        "request_id": [0, 1], "game_id": ["g", "g"], "ply": [3, 3], "self_elo": [600, 2600],
    })  # fmt: skip
    predictions = pl.LazyFrame({
        "request_id": [1, 0], "uci": [["b", "a", "c", "e"], ["a", "b", "c", "e"]],
        "p": [[0.7, 0.2, 0.1, 0.0], [0.5, 0.3, 0.15, 0.05]],
    })  # fmt: skip
    row = popular_moves(positions, requests, predictions, [600, 2600], 1).row(0, named=True)
    assert row["uci"] == ["a", "b", "e"]  # c is never the most popular
    assert row["share"] == [[0.5, 0.2], [0.3, 0.7], [0.05, 0.0]]
