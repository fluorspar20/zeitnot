from pathlib import Path

import chess
import polars as pl
import pytest

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.positions.puzzle_sample import build

GAME = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]


def write(interim: Path, fen: str) -> None:
    moves, puzzles = (interim / d / "month=2026-06" for d in ("moves", "puzzle_positions"))
    moves.mkdir(parents=True)
    puzzles.mkdir(parents=True)
    n = len(GAME)
    pl.DataFrame({
        "game_id": ["g"] * n, "ply": range(1, n + 1), "uci": GAME,
        "time_spent_s": [None, None, 1.0, 2.0, 3.0, 4.0],
        "eval_white_cp": [0] * n, "eval_white_mate": [None] * n,
    }, schema_overrides={
        "ply": pl.Int16, "eval_white_cp": pl.Int16, "eval_white_mate": pl.Int16,
    }).write_parquet(moves / "part-00000.parquet")  # fmt: skip
    pl.DataFrame({
        "puzzle_id": ["p"], "game_id": ["g"], "month": ["2026-06"], "ply": [6], "fen": [fen],
        "epd": ["-"], "puzzle_rating": [1500], "solver_elo": [1600], "opponent_elo": [1700],
        "played_uci": ["g8f6"], "tc_class": ["blitz"],
    }).write_parquet(puzzles / "puzzle_positions.parquet")  # fmt: skip


def test_puzzles_get_the_context_of_their_game(tmp_path: Path) -> None:
    cfg = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
    board = chess.Board()
    for uci in GAME[:5]:
        board.push_uci(uci)
    write(tmp_path, board.fen())
    row = build(tmp_path, "2026-06", cfg).row(0, named=True)
    assert row["fen"] == board.fen()
    assert (row["mover_elo"], row["opp_elo"], row["puzzle_rating"]) == (1600, 1700, 1500)
    assert (row["opp_prev_uci"], row["opp_prev_time_spent_s"]) == ("f1c4", 3.0)
    assert (row["prev_own_time_spent_s"], row["move_number"]) == (2.0, 3)


def test_a_different_position_is_an_error(tmp_path: Path) -> None:
    cfg = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
    write(tmp_path, chess.STARTING_FEN)
    with pytest.raises(ValueError, match="does not reproduce"):
        build(tmp_path, "2026-06", cfg)
