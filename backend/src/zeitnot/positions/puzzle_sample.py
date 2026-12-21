"""puzzle_sample job: the joined puzzle positions in the format of ``sampled_positions``.

Lichess puzzles have a rating found by thousands of attempts, an independent measure of
difficulty. In this format every later step (engine labels, observations, features,
human-move predictions) runs on them unchanged, in a folder of their own. They are for
checking models only: puzzles are not a random sample of positions.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import polars as pl

from zeitnot.config import PipelineConfig, get_settings
from zeitnot.data.parts import write_parquet_atomic
from zeitnot.positions.sampling import replay_positions

log = logging.getLogger(__name__)

PUZZLE_COLUMNS = ["puzzle_id", "puzzle_rating", "rating_deviation", "nb_plays"]


def build(interim: Path, month: str, cfg: PipelineConfig) -> pl.DataFrame:
    puzzles = (
        pl.read_parquet(interim / "puzzle_positions" / f"month={month}" / "*.parquet")
        .unique(["game_id", "ply"], keep="first", maintain_order=True)
        .with_columns(pl.col("ply").cast(pl.Int16), pl.lit(month).alias("month"))
        .rename({"solver_elo": "mover_elo", "opponent_elo": "opp_elo", "fen": "puzzle_fen"})
        .drop("epd")
    )
    replayed = replay_positions(puzzles, interim, month, cfg)
    out = puzzles.join(replayed, on=["game_id", "ply"], how="inner")
    if out.height != puzzles.height or (out["fen"] != out["puzzle_fen"]).any():
        raise ValueError("replay does not reproduce the puzzle positions")
    return out.with_columns(
        ((pl.col("ply") + 1) // 2).cast(pl.Int16).alias("move_number"),
        pl.lit(1.0).alias("sampling_weight"),
    ).drop("puzzle_fen")


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("months", nargs="+", metavar="YYYY-MM")
    p.add_argument("--interim", type=Path, default=settings.interim_dir)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = settings.load_pipeline()
    out = pl.concat([build(args.interim, m, cfg) for m in args.months])
    folder = args.interim / "puzzle_sample"
    folder.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(out, folder / "sampled_positions.parquet")
    log.info("%s puzzle positions -> %s", f"{out.height:,}", folder)
    return 0
