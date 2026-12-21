"""human_moves job: what players of a given rating tend to play in each position.

The predictions come from a separate tool (``tools/maia3``) that exchanges Parquet files
with this module, in three steps:

1. ``requests``: two positions per sampled decision, each with the preceding positions of
   its game: the decision itself (asked for the mover) and the one before it (asked for
   the opponent).
2. The tool predicts the probability of every legal move.
3. ``features``: one row per decision:

- ``human_p_best``: probability of the engine's best move;
- ``human_p_acceptable``: total probability of the acceptable moves among the engine's
  lines (a lower bound when more moves than lines are acceptable);
- ``human_p_top``, ``human_entropy``: how obvious the choice looks to such a player;
- ``human_p_opp_move``: how predictable the opponent's last move was. After a predictable
  move the reply may have been prepared on the opponent's time.

The first four depend on the rating, so budgets for a target rating need predictions for
that rating.
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import chess
import polars as pl

from zeitnot.config import get_settings
from zeitnot.data.parts import write_atomic_json, write_parquet_atomic

log = logging.getLogger(__name__)

HISTORY = 8  # positions per request, including the one to predict
CHUNK_GAMES = 2000
RATING_FEATURES = ["human_p_best", "human_p_acceptable", "human_p_top", "human_entropy"]
HUMAN_FEATURES = [*RATING_FEATURES, "human_p_opp_move"]
_HISTORIES = {
    "game_id": pl.String, "ply": pl.Int16, "replayed_fen": pl.String,
    "now": pl.List(pl.String), "before": pl.List(pl.String),
}  # fmt: skip


def _replay(games: list[tuple[str, list[str], list[int]]]) -> pl.DataFrame:
    """Positions leading to each wanted ply; ``before`` stops at the opponent's decision."""
    rows = []
    for game_id, ucis, plies in games:
        board = chess.Board()
        fens = [board.fen()]  # fens[k] = position after k moves; move `ply` is made from ply - 1
        for uci in ucis[: max(plies) - 1]:
            board.push(chess.Move.from_uci(uci))
            fens.append(board.fen())
        rows += [
            (game_id, ply, fens[ply - 1], fens[max(0, ply - HISTORY) : ply],
             fens[max(0, ply - 1 - HISTORY) : ply - 1])
            for ply in plies
        ]  # fmt: skip
    return pl.DataFrame(rows, schema=_HISTORIES, orient="row")


def build_requests(obs: pl.LazyFrame, moves: pl.LazyFrame, workers: int) -> pl.DataFrame:
    decisions = (
        obs.filter(pl.col("y").is_not_null() & pl.col("opp_prev_uci").is_not_null())
        .select("game_id", "ply", "fen", "mover_elo", "opp_elo")
        .collect()
    )
    plies = decisions.group_by("game_id").agg(pl.col("ply").sort().alias("plies"))
    games = (
        moves.select("game_id", "ply", "uci")
        .join(plies.lazy().select("game_id"), on="game_id", how="semi")
        .sort("game_id", "ply")
        .group_by("game_id", maintain_order=True)
        .agg("uci")
        .join(plies.lazy(), on="game_id")
        .sort("game_id")
        .collect()
        .rows()
    )
    chunks = [games[i : i + CHUNK_GAMES] for i in range(0, len(games), CHUNK_GAMES)]
    if workers == 1 or len(chunks) == 1:
        parts = [_replay(c) for c in chunks]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_replay, chunks))
    joined = decisions.join(pl.concat(parts), on=["game_id", "ply"], how="left")
    wrong = joined.filter(pl.col("replayed_fen").ne_missing(pl.col("fen"))).height
    if wrong:
        raise ValueError(f"replay failed for {wrong} decisions")

    def ask(kind: str, me: str, other: str) -> pl.DataFrame:
        return joined.select(
            "game_id", "ply", pl.lit(kind).alias("kind"), pl.col(kind).alias("fens"),
            pl.col(me).alias("self_elo"), pl.col(other).alias("oppo_elo"),
        )  # fmt: skip

    return (
        pl.concat([ask("now", "mover_elo", "opp_elo"), ask("before", "opp_elo", "mover_elo")])
        .sort("game_id", "ply", "kind")
        .with_row_index("request_id")
    )


def acceptable_moves(labels: pl.LazyFrame, tau: float) -> pl.LazyFrame:
    """(position_id, uci) of every stored engine line within tau of the best."""
    return (
        labels.select("position_id", "lines")
        .explode("lines", empty_as_null=True)
        .unnest("lines")
        .filter(pl.col("win_pct").max().over("position_id") - pl.col("win_pct") <= tau)
        .select("position_id", "uci")
    )


def build_features(
    obs: pl.LazyFrame, labels: pl.LazyFrame, requests: pl.LazyFrame, predictions: pl.LazyFrame,
    tau: float,
) -> pl.DataFrame:  # fmt: skip
    key = ["game_id", "ply"]
    probs = (
        requests.select("request_id", *key, "kind")
        .join(predictions, on="request_id", how="inner")
        .drop("request_id")
        .explode("uci", "p", empty_as_null=True)
        .join(obs.select(*key, "position_id", "best_uci", "opp_prev_uci"), on=key)
    )
    now = probs.filter(pl.col("kind") == "now")
    choice = now.group_by(key).agg(
        pl.col("p").filter(pl.col("uci") == pl.col("best_uci")).sum().alias("human_p_best"),
        pl.col("p").max().alias("human_p_top"),
        (-(pl.col("p") * pl.col("p").clip(1e-12).log())).sum().alias("human_entropy"),
    )
    acceptable = (
        now.join(acceptable_moves(labels, tau), on=["position_id", "uci"], how="semi")
        .group_by(key)
        .agg(pl.col("p").sum().alias("human_p_acceptable"))
    )
    opponent = (
        probs.filter((pl.col("kind") == "before") & (pl.col("uci") == pl.col("opp_prev_uci")))
        .group_by(key)
        .agg(pl.col("p").sum().alias("human_p_opp_move"))
    )
    out = (
        choice.join(acceptable, on=key, how="left")
        .join(opponent, on=key, how="left")
        .select(*key, *HUMAN_FEATURES)
        .sort(key)
        .collect()
    )
    if any(out.null_count().row(0)):
        raise ValueError(f"incomplete predictions: {out.null_count().to_dicts()[0]}")
    return out


def _requests(args: argparse.Namespace, workers: int) -> dict[str, Any]:
    folder = args.observations.parent
    moves = pl.scan_parquet((args.moves or folder.parent / "moves") / "**" / "*.parquet")
    requests = build_requests(pl.scan_parquet(args.observations), moves, workers)
    write_parquet_atomic(requests, folder / "human_requests.parquet")
    return {"requests": requests.height}


def _features(args: argparse.Namespace, tau: float) -> dict[str, Any]:
    folder = args.observations.parent
    requests = pl.scan_parquet(folder / "human_requests.parquet")
    predictions = pl.scan_parquet(folder / "human_predictions" / "part-*.parquet")
    n_requests, n_predictions = (
        f.select(pl.len()).collect().item() for f in (requests, predictions)
    )
    if n_requests != n_predictions:
        raise SystemExit(f"{n_predictions:,} of {n_requests:,} predictions: finish the tool's run")
    obs = pl.scan_parquet(args.observations)
    labels = pl.scan_parquet(folder / "labels" / "part-*.parquet")
    features = build_features(obs, labels, requests, predictions, tau)
    write_parquet_atomic(features, folder / "human_features.parquet")
    j = features.lazy().join(
        obs.select("game_id", "ply", "y", "time_spent_s", "is_best", "played_uci"),
        on=["game_id", "ply"],
    )
    report = {"decisions": features.height, "features": {}}
    for c in HUMAN_FEATURES:
        report["features"][c] = {
            k: round(v, 4)
            for k, v in j.select(
                pl.col(c).mean().alias("mean"),
                pl.corr(c, pl.col("time_spent_s"), method="spearman").alias("corr_time"),
                pl.corr(c, pl.col("y").cast(pl.Int8), method="spearman").alias("corr_success"),
            )
            .collect()
            .row(0, named=True)
            .items()
        }
    write_atomic_json(folder / "_human_features_report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["requests", "features"])
    p.add_argument(
        "--observations",
        type=Path,
        default=settings.interim_dir / "positions" / "labeled_observations.parquet",
    )
    p.add_argument("--moves", type=Path, help="default: <observations folder>/../moves")
    p.add_argument("--workers", type=int, default=cfg.parse.workers)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.step == "requests":
        report = _requests(args, args.workers)
    else:
        report = _features(args, cfg.acceptability.tau_win_pct)
    log.info("%s", json.dumps(report))
    return 0
