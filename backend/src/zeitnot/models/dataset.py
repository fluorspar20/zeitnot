"""The training table: one row per decision, with every column's role stated explicitly.

- position features: what the position is like (``positions.features``);
- human-move features: what players of the mover's rating tend to play there
  (``positions.human_moves``);
- context features: who is playing, under which clock, and how prepared they were. The
  app replaces them with a fixed reference context when it computes a budget;
- targets: thinking time and whether the move was acceptable.

Columns that describe the move actually played are never features. ``training_table``
builds its result from the lists below, so a new input column cannot slip in unnoticed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from zeitnot.config import PipelineConfig
from zeitnot.positions.categories import TRAINABLE
from zeitnot.positions.features import POSITION_FEATURES
from zeitnot.positions.human_moves import HUMAN_FEATURES, RATING_FEATURES

KEYS = ["position_id", "game_id", "month", "ply"]
STRATA = ["tc_class", "category", "phase", "position_state"]  # for reports, not inputs
TARGETS = ["time_spent_s", "y", "loss_win_pct"]
WEIGHT = "sampling_weight"
CONTEXT_FEATURES = [
    "mover_elo",
    "elo_diff",  # own rating minus the opponent's
    "base_s",
    "increment_s",
    "own_clk_before_s",
    "opp_clk_s",
    "move_number",
    # Preparedness: how much thinking may have happened before the clock ran.
    "prev_own_time_s",
    "opp_prev_time_s",
    "opp_prev_capture",
    "best_takes_last_moved",  # the best move captures the piece the opponent just moved
    "human_p_opp_move",  # how predictable the opponent's move was
]
FEATURES = POSITION_FEATURES + RATING_FEATURES + CONTEXT_FEATURES
OUTCOME_COLUMNS = {  # known only after the decision; must never be inputs
    "played_uci", "played_win_pct", "played_in_multipv", "is_best", "is_capture", "is_recapture",
    "eval_after_white_cp", "eval_after_white_mate", *TARGETS,
}  # fmt: skip


def split_expr(cfg: PipelineConfig) -> pl.Expr:
    """ "train", "valid" or "test" by a hash of the game id: all decisions of a game stay together,
    and a game keeps its split when more data is added."""

    def assign(game_id: str) -> str:
        digest = hashlib.blake2b(f"{cfg.seed}:{game_id}".encode(), digest_size=8).digest()
        u = int.from_bytes(digest) / 2**64
        if u < cfg.split.test_share:
            return "test"
        return "valid" if u < cfg.split.test_share + cfg.split.valid_share else "train"

    return pl.col("game_id").map_elements(assign, return_dtype=pl.String).alias("split")


def servable_expr(cfg: PipelineConfig) -> pl.Expr:
    """Decisions on the kind of positions the Trainer serves."""
    return pl.col("category").cast(pl.String).is_in(TRAINABLE) & pl.col("position_state").cast(
        pl.String
    ).is_in(cfg.trainer.position_states)


def training_table(obs: pl.LazyFrame, features: pl.LazyFrame, human: pl.LazyFrame) -> pl.LazyFrame:
    """Labeled decisions joined with the features of their position."""

    def to_square(c: str) -> pl.Expr:
        return pl.col(c).str.slice(2, 2)

    return (
        obs.filter(pl.col("y").is_not_null())
        .join(human.select("game_id", "ply", *HUMAN_FEATURES), on=["game_id", "ply"], how="left")
        .with_columns(
            (pl.col("mover_elo") - pl.col("opp_elo")).alias("elo_diff"),
            pl.col("prev_own_time_spent_s").alias("prev_own_time_s"),
            pl.col("opp_prev_time_spent_s").alias("opp_prev_time_s"),
            pl.col("opp_prev_was_capture").alias("opp_prev_capture"),
            (to_square("best_uci") == to_square("opp_prev_uci")).alias("best_takes_last_moved"),
        )
        .select(*KEYS, *STRATA, *TARGETS, WEIGHT, *RATING_FEATURES, *CONTEXT_FEATURES)
        .join(features.select("position_id", *POSITION_FEATURES), on="position_id", how="inner")
    )


@dataclass(frozen=True)
class Splits:
    train: pl.DataFrame  # every decision with a real choice
    valid: pl.DataFrame
    test: pl.DataFrame  # servable positions only: what the models are used for
    train_servable: pl.DataFrame  # for the group-average baselines


def load_splits(folder: Path, cfg: PipelineConfig) -> Splits:
    """The training table of a positions folder, split by game; forced moves are left out."""
    table = (
        training_table(
            pl.scan_parquet(folder / "labeled_observations.parquet"),
            pl.scan_parquet(folder / "position_features.parquet"),
            pl.scan_parquet(folder / "human_features.parquet"),
        )
        .filter(pl.col("tc_class").is_in(cfg.time_controls.supported) & (pl.col("n_legal") > 1))
        .sort("game_id", "ply")
        .collect()
        .with_columns(split_expr(cfg))
    )
    part = {s: table.filter(pl.col("split") == s) for s in ("train", "valid", "test")}
    servable = servable_expr(cfg)
    return Splits(
        part["train"], part["valid"], part["test"].filter(servable), part["train"].filter(servable)
    )
