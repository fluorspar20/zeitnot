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
that rating. ``reference-requests`` / ``reference-features`` do the same for every servable
position at fixed ratings, which gives features of the position alone, and ``grid-requests``
/ ``grid-features`` for the Trainer pool at a grid of ratings, for its budgets. ``pool-moves`` keeps
the popular moves of that run, which the app shows after an attempt.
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

from zeitnot.config import PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json, write_parquet_atomic
from zeitnot.positions.categories import servable_expr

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


def choice_features(
    probs: pl.LazyFrame, labels: pl.LazyFrame, tau: float, key: list[str]
) -> pl.LazyFrame:
    """RATING_FEATURES per ``key`` from one row per legal move (uci, p, best_uci, position_id)."""
    choice = probs.group_by(key).agg(
        pl.col("p").filter(pl.col("uci") == pl.col("best_uci")).sum().alias("human_p_best"),
        pl.col("p").max().alias("human_p_top"),
        (-(pl.col("p") * pl.col("p").clip(1e-12).log())).sum().alias("human_entropy"),
    )
    acceptable = (
        probs.join(acceptable_moves(labels, tau), on=["position_id", "uci"], how="semi")
        .group_by(key)
        .agg(pl.col("p").sum().alias("human_p_acceptable"))
    )
    return choice.join(acceptable, on=key, how="left").select(*key, *RATING_FEATURES)


def reference_requests(
    requests: pl.LazyFrame, obs: pl.LazyFrame, ratings: list[int]
) -> pl.DataFrame:
    """The positions of ``obs`` once per rating, as if both players had that rating."""
    return (
        requests.filter(pl.col("kind") == "now")
        .join(obs.select("game_id", "ply"), on=["game_id", "ply"], how="semi")
        .select("game_id", "ply", "fens")
        .sort("game_id", "ply")
        .join(pl.LazyFrame({"self_elo": ratings}), how="cross", maintain_order="left_right")
        .with_columns(pl.col("self_elo").alias("oppo_elo"))
        .collect()
        .with_row_index("request_id")
    )


def reference_features(
    obs: pl.LazyFrame, labels: pl.LazyFrame, requests: pl.LazyFrame, predictions: pl.LazyFrame,
    tau: float,
) -> pl.DataFrame:  # fmt: skip
    """One row per decision; columns such as ``human_p_best_1100``."""
    key = ["game_id", "ply"]
    probs = (
        requests.select("request_id", *key, "self_elo")
        .join(predictions, on="request_id", how="inner")
        .explode("uci", "p", empty_as_null=True)
        .join(obs.select(*key, "position_id", "best_uci"), on=key)
    )
    long = choice_features(probs, labels, tau, [*key, "self_elo"]).collect()
    if any(long.null_count().row(0)):
        raise ValueError(f"incomplete predictions: {long.null_count().to_dicts()[0]}")
    ratings = long["self_elo"].unique().sort().to_list()
    out = long.select(key).unique().sort(key)
    for r in ratings:
        part = long.filter(pl.col("self_elo") == r).drop("self_elo")
        names = {f: f"{f}_{r}" for f in RATING_FEATURES}
        out = out.join(part.rename(names), on=key, how="left", maintain_order="left")
    return out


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
    choice = choice_features(probs.filter(pl.col("kind") == "now"), labels, tau, key)
    opponent = (
        probs.filter((pl.col("kind") == "before") & (pl.col("uci") == pl.col("opp_prev_uci")))
        .group_by(key)
        .agg(pl.col("p").sum().alias("human_p_opp_move"))
    )
    out = (
        choice.join(opponent, on=key, how="left").select(*key, *HUMAN_FEATURES).sort(key).collect()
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


def _finished_run(folder: Path, name: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    requests = pl.scan_parquet(folder / f"{name}_requests.parquet")
    predictions = pl.scan_parquet(folder / f"{name}_predictions" / "part-*.parquet")
    n_requests, n_predictions = (
        f.select(pl.len()).collect().item() for f in (requests, predictions)
    )
    if n_requests != n_predictions:
        raise SystemExit(f"{n_predictions:,} of {n_requests:,} predictions: finish the tool's run")
    return requests, predictions


def _reference_requests(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    folder = args.observations.parent
    servable = pl.scan_parquet(args.observations)
    if not args.all_positions:
        servable = servable.filter(servable_expr(cfg))
    ratings = cfg.human_moves.reference_ratings
    requests = reference_requests(
        pl.scan_parquet(folder / "human_requests.parquet"), servable, ratings
    )
    write_parquet_atomic(requests, folder / "human_reference_requests.parquet")
    return {"requests": requests.height, "ratings": ratings}


def _reference_features(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    folder = args.observations.parent
    requests, predictions = _finished_run(folder, "human_reference")
    labels = pl.scan_parquet(folder / "labels" / "part-*.parquet")
    features = reference_features(
        pl.scan_parquet(args.observations), labels, requests, predictions,
        cfg.acceptability.tau_win_pct,
    )  # fmt: skip
    write_parquet_atomic(features, folder / "human_reference_features.parquet")
    means = features.select(pl.exclude("game_id", "ply").mean().round(4)).row(0, named=True)
    report = {"decisions": features.height, "means": means}
    write_atomic_json(folder / "_human_reference_features_report.json", report)
    return report


def _grid_requests(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    folder, pool = args.observations.parent, pl.scan_parquet(args.pool)
    ply = 2 * pl.col("move_number") - (pl.col("side") == "w").cast(pl.Int16)
    source = pool.select(pl.col("source_game_id").alias("game_id"), ply.alias("ply"))
    ratings = cfg.human_moves.grid_ratings
    requests = reference_requests(
        pl.scan_parquet(folder / "human_requests.parquet"), source, ratings
    )
    positions = pool.select(pl.len()).collect().item()
    if requests.height != positions * len(ratings):
        raise SystemExit("some pool positions have no decision in human_requests.parquet")
    write_parquet_atomic(requests, folder / "human_grid_requests.parquet")
    return {"requests": requests.height, "ratings": ratings}


def _grid_features(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    """One row per pool decision and rating (long format), one rating at a time in memory."""
    folder = args.observations.parent
    requests, predictions = _finished_run(folder, "human_grid")
    labels = pl.scan_parquet(folder / "labels" / "part-*.parquet")
    obs = pl.scan_parquet(args.observations)
    parts = []
    for rating in cfg.human_moves.grid_ratings:
        asked = requests.filter(pl.col("self_elo") == rating)
        wide = reference_features(obs, labels, asked, predictions, cfg.acceptability.tau_win_pct)
        names = {f"{f}_{rating}": f for f in RATING_FEATURES}
        parts.append(wide.rename(names).with_columns(pl.lit(rating).alias("rating")))
    out = pl.concat(parts)
    write_parquet_atomic(out, folder / "human_grid_features.parquet")
    means = out.group_by("rating").agg(pl.col(RATING_FEATURES).mean().round(4)).sort("rating")
    report = {"rows": out.height, "means": means.to_dicts()}
    write_atomic_json(folder / "_human_grid_features_report.json", report)
    return report


def popular_moves(
    positions: pl.DataFrame, requests: pl.DataFrame, predictions: pl.LazyFrame,
    ratings: list[int], top: int,
) -> pl.DataFrame:  # fmt: skip
    """Share of players per move and rating, for moves among the ``top`` at some rating or
    among the engine's lines. ``positions``: position_id, game_id, ply, lines."""
    keys = requests.join(positions.select("position_id", "game_id", "ply"), on=["game_id", "ply"])
    by_rating = []
    keep = [positions.select("position_id", uci=pl.col("lines").list.eval(
        pl.element().struct.field("uci"))).explode("uci", empty_as_null=False)]  # fmt: skip
    for rating in ratings:
        asked = keys.filter(pl.col("self_elo") == rating).select("request_id", "position_id")
        long = (
            asked.lazy()
            .join(predictions, on="request_id")
            .select("position_id", "uci", "p")
            .explode("uci", "p", empty_as_null=False)
            .collect()
        )
        rank = pl.col("p").rank("ordinal", descending=True).over("position_id")
        keep.append(long.filter(rank <= top).select("position_id", "uci"))
        by_rating.append(long)
    out = pl.concat(keep).unique()
    for rating, long in zip(ratings, by_rating, strict=True):
        out = out.join(long.rename({"p": str(rating)}), on=["position_id", "uci"], how="left")
    if out.null_count().sum_horizontal().item():
        raise ValueError("moves without a prediction")
    return (
        out.select("position_id", "uci", share=pl.concat_list([str(r) for r in ratings]))
        .sort("position_id", "uci")
        .group_by("position_id", maintain_order=True)
        .agg("uci", "share")
    )


def _pool_moves(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    folder = args.observations.parent
    requests, predictions = _finished_run(folder, "human_grid")
    ply = 2 * pl.col("move_number") - (pl.col("side") == "w").cast(pl.Int16)
    positions = pl.read_parquet(args.pool).select(
        "position_id", pl.col("source_game_id").alias("game_id"), ply.alias("ply"), "lines"
    )
    ratings = cfg.human_moves.grid_ratings
    table = popular_moves(
        positions, requests.collect(), predictions, ratings, cfg.trainer.human_moves_shown
    )
    if table.height != positions.height:
        raise SystemExit("some pool positions have no predictions: run grid-requests again")
    out = args.pool.parent
    write_parquet_atomic(table, out / "position_moves.parquet")
    report = {"positions": table.height, "ratings": ratings,
              "moves_per_position": round(table["uci"].list.len().mean(), 2)}  # fmt: skip
    write_atomic_json(out / "_position_moves_manifest.json", report)
    return report


def _features(args: argparse.Namespace, tau: float) -> dict[str, Any]:
    folder = args.observations.parent
    requests, predictions = _finished_run(folder, "human")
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


STEPS = {
    "requests": lambda args, cfg: _requests(args, args.workers),
    "features": lambda args, cfg: _features(args, cfg.acceptability.tau_win_pct),
    "reference-requests": _reference_requests,
    "reference-features": _reference_features,
    "grid-requests": _grid_requests,
    "grid-features": _grid_features,
    "pool-moves": _pool_moves,
}


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=list(STEPS))
    p.add_argument(
        "--observations",
        type=Path,
        default=settings.interim_dir / "positions" / "labeled_observations.parquet",
    )
    p.add_argument("--moves", type=Path, help="default: <observations folder>/../moves")
    p.add_argument(
        "--pool",
        type=Path,
        default=settings.processed_dir / "trainer_pool.parquet",
        help="grid-requests, pool-moves: the Trainer's positions",
    )
    p.add_argument("--workers", type=int, default=cfg.parse.workers)
    p.add_argument(
        "--all-positions",
        action="store_true",
        help="reference-requests: also positions the Trainer would not serve",
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("%s", json.dumps(STEPS[args.step](args, cfg)))
    return 0
