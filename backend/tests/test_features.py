import chess
import polars as pl
import pytest

from zeitnot.models.dataset import FEATURES, OUTCOME_COLUMNS, training_table
from zeitnot.positions.features import (
    BOARD_SCHEMA,
    POSITION_FEATURES,
    _markdown,
    board_features,
    build,
    quality_report,
)
from zeitnot.positions.human_moves import HUMAN_FEATURES

# White: Kg1, Qd1, Rf1, pawns f2 g2 h2. Black: Kg8, Nd5, pawns f7 g7 h7.
FORK = "6k1/5ppp/8/3n4/8/8/5PPP/3Q1RK1 w - - 0 1"


def test_board_features_by_hand() -> None:
    f = board_features(FORK, "d1d5")
    assert (f["n_pawns"], f["n_pieces"], f["queens"]) == (6, 3, 1)
    assert f["material_balance"] == 9 + 5 - 3
    assert f["n_captures"] == 1 and f["n_checks"] == 0
    assert f["opp_loose"] == 1 and f["own_loose"] == 0  # the knight is attacked and undefended
    assert f["own_king_shield"] == 3
    assert f["best_piece"] == chess.QUEEN and f["best_capture"] and not f["best_backward"]
    assert f["best_distance"] == 4 and not f["best_to_attacked"]


def test_loose_counts_pieces_attacked_by_cheaper_ones() -> None:
    # Black's rook on d5 is defended by the e6 pawn but attacked by the c4 pawn.
    f = board_features("6k1/8/4p3/3r4/2P5/8/8/6K1 w - - 0 1", "c4d5")
    assert f["opp_loose"] == 1
    # Attacked only by the king and defended: not loose.
    f = board_features("6k1/8/4p3/3r4/2K5/8/8/8 w - - 0 1", "c4c3")
    assert f["opp_loose"] == 0


@pytest.mark.parametrize(
    ("fen", "best"),
    [
        (FORK, "d1d5"),
        ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
        ("r3k2r/8/8/8/3Q4/8/8/R3K2R w KQkq - 0 1", "d4d1"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
    ],
)
def test_features_do_not_depend_on_colour(fen: str, best: str) -> None:
    mirrored = chess.Board(fen).mirror().fen()
    move = chess.Move.from_uci(best)
    flipped = chess.Move(
        chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion
    )
    assert board_features(fen, best) == board_features(mirrored, flipped.uci())


def test_special_moves() -> None:
    castle = board_features("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1")
    assert castle["best_castling"] and not castle["best_capture"]
    en_passant = board_features("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6")
    assert en_passant["best_capture"]
    assert board_features("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q")["best_promotion"]


def obs() -> pl.LazyFrame:
    base = {
        "position_id": "A", "game_id": "g1", "month": "2026-06", "ply": 20, "fen": FORK,
        "move_number": 11, "phase": "endgame", "tc_class": "blitz", "category": "tactical",
        "position_state": "balanced", "base_s": 300, "increment_s": 0, "mover_elo": 1500,
        "opp_elo": 1600, "own_clk_before_s": 100.0, "opp_clk_s": 90.0,
        "prev_own_time_spent_s": None, "opp_prev_time_spent_s": 4.0, "opp_prev_was_capture": True,
        "opp_prev_uci": "b4d5", "sampling_weight": 2.0, "best_uci": "d1d5", "best_win_pct": 80.0,
        "gap_1_2": None, "gap_1_3": None, "n_acceptable_lines": 1, "best_move_first_depth": 3,
        "best_move_stable_depth": 4, "played_uci": "d1d5", "played_win_pct": 80.0,
        "played_in_multipv": True, "is_best": True, "is_capture": True, "is_recapture": True,
        "eval_after_white_cp": 1, "eval_after_white_mate": None, "time_spent_s": 5.0, "y": True,
        "loss_win_pct": 0.0,
    }  # fmt: skip
    # Same position from another game (another move order), and an unlabeled one.
    other = base | {"game_id": "g2", "opp_prev_uci": "h6h7", "y": False, "time_spent_s": 9.0}
    unlabeled = base | {"position_id": "B", "best_uci": None, "y": None}
    return pl.LazyFrame([base, other, unlabeled], infer_schema_length=None)


def labels(mate: int | None = 2) -> pl.LazyFrame:
    line = pl.Struct({"uci": pl.String, "mate": pl.Int32})
    return pl.LazyFrame(
        {"position_id": ["A"], "lines": [[{"uci": "d1d5", "mate": mate}]]},
        schema={"position_id": pl.String, "lines": pl.List(line)},
    )


def test_one_row_per_labeled_position() -> None:
    f = build(obs(), labels(), workers=1)
    assert f["position_id"].to_list() == ["A"]
    assert f.columns == ["position_id", *POSITION_FEATURES]
    assert f["best_is_mate"].item() is True
    assert build(obs(), labels(-3), workers=1)["best_is_mate"].item() is False  # being mated
    assert build(obs(), labels(None), workers=1)["best_is_mate"].item() is False


def human() -> pl.LazyFrame:
    ids = {"game_id": ["g1", "g2"], "ply": [20, 20]}
    return pl.LazyFrame(ids | {c: [0.25, 0.75] for c in HUMAN_FEATURES})


def test_training_table() -> None:
    f = build(obs(), labels(), workers=1)
    t = training_table(obs(), f.lazy(), human()).sort("game_id").collect()
    assert t.height == 2  # the unlabeled decision is left out
    assert t["elo_diff"].to_list() == [-100, -100]
    # The same position can follow different opponent moves.
    assert t["best_takes_last_moved"].to_list() == [True, False]
    assert t["human_p_best"].to_list() == [0.25, 0.75]
    assert set(FEATURES) <= set(t.columns)


def test_nothing_about_the_played_move_is_a_feature() -> None:
    assert not OUTCOME_COLUMNS & set(FEATURES)
    # Changing everything that is known only after the move leaves all inputs unchanged.
    changed = obs().with_columns(
        pl.lit("g2g3").alias("played_uci"), pl.lit(1.0).alias("played_win_pct"),
        *(pl.lit(False).alias(c) for c in ("is_best", "is_capture", "is_recapture")),
        pl.lit(77.0).alias("time_spent_s"), pl.lit(33.0).alias("loss_win_pct"),
    )  # fmt: skip

    def inputs(o: pl.LazyFrame) -> pl.DataFrame:
        table = training_table(o, build(o, labels(), workers=1).lazy(), human())
        return table.sort("game_id").select(FEATURES).collect()

    assert inputs(obs()).equals(inputs(changed))


def test_report_covers_every_feature() -> None:
    f = build(obs(), labels(), workers=1)
    r = quality_report(f, obs().collect())
    assert _markdown(r).count("| 100% |") == 2  # both gaps are null here
    assert [x["feature"] for x in r["features"]] == POSITION_FEATURES
    assert len(BOARD_SCHEMA) - 1 + 7 == len(POSITION_FEATURES)
