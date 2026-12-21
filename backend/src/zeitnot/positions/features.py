"""build_features job: numeric descriptions of positions for the time and accuracy models.

One row per distinct labeled position, computed only from the position and its engine
label, so the same features can be computed for any position the app may serve:

- engine: how good the best move is, how far ahead of the alternatives, and how deep the
  search had to go to find and keep it;
- board: material, mobility, forcing moves available, loose pieces, king safety;
- best move: what kind of move has to be found (quiet, capture, check, backward, ...).

All values are from the point of view of the side to move. A gap is null when the
position has too few legal moves for it.

Nothing here may depend on the move that was played: the models predict the time and the
quality of that move, so it would leak the answer.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import chess
import polars as pl

from zeitnot.config import get_settings
from zeitnot.data.parts import write_atomic_json, write_parquet_atomic

log = logging.getLogger(__name__)

VALUE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}  # fmt: skip
PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
CHUNK_POSITIONS = 2000

BOARD_SCHEMA: dict[str, pl.DataType] = {
    "position_id": pl.String(),
    "n_legal": pl.Int16(),
    "n_captures": pl.Int16(),
    "n_checks": pl.Int16(),
    "in_check": pl.Boolean(),
    "n_pawns": pl.Int8(),
    "n_pieces": pl.Int8(),
    "queens": pl.Int8(),
    "material_balance": pl.Int8(),
    "own_loose": pl.Int8(),
    "opp_loose": pl.Int8(),
    "own_king_attacks": pl.Int8(),
    "opp_king_attacks": pl.Int8(),
    "own_king_shield": pl.Int8(),
    "best_piece": pl.Int8(),
    "best_capture": pl.Boolean(),
    "best_check": pl.Boolean(),
    "best_promotion": pl.Boolean(),
    "best_castling": pl.Boolean(),
    "best_backward": pl.Boolean(),
    "best_distance": pl.Int8(),
    "best_to_attacked": pl.Boolean(),
    "best_was_threatened": pl.Boolean(),
}
ENGINE_FEATURES = [
    "best_win_pct",
    "gap_1_2",
    "gap_1_3",
    "n_acceptable_lines",
    "best_move_first_depth",
    "best_move_stable_depth",
    "best_is_mate",
]
BOARD_FEATURES = [c for c in BOARD_SCHEMA if c != "position_id"]
POSITION_FEATURES = ENGINE_FEATURES + BOARD_FEATURES


def _loose(board: chess.Board, color: chess.Color) -> int:
    """Pieces (not pawns or the king) that are attacked and either undefended or worth
    more than their cheapest attacker."""
    n = 0
    for piece_type in PIECES:
        for sq in board.pieces(piece_type, color):
            attackers = board.attackers(not color, sq)
            if not attackers:
                continue
            cheapest = min(
                VALUE[t] if (t := board.piece_type_at(a)) != chess.KING else 10 for a in attackers
            )
            n += not board.attackers(color, sq) or cheapest < VALUE[piece_type]
    return n


def _king_attacks(board: chess.Board, color: chess.Color) -> int:
    """Enemy pieces (not pawns or the king) attacking the squares around this king."""
    king = board.king(color)
    assert king is not None
    zone = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    return sum(
        bool(int(board.attacks(sq)) & zone)
        for piece_type in PIECES
        for sq in board.pieces(piece_type, not color)
    )


def _king_shield(board: chess.Board, color: chess.Color) -> int:
    """Own pawns next to the king."""
    king = board.king(color)
    assert king is not None
    return chess.popcount(int(board.pieces(chess.PAWN, color)) & chess.BB_KING_ATTACKS[king])


def board_features(fen: str, best_uci: str) -> dict[str, Any]:
    board = chess.Board(fen)
    us, them = board.turn, not board.turn
    legal = list(board.legal_moves)

    def material(color: chess.Color) -> int:
        return sum(v * len(board.pieces(t, color)) for t, v in VALUE.items())

    best = chess.Move.from_uci(best_uci)
    piece = board.piece_type_at(best.from_square)
    assert piece is not None, f"no piece on {best_uci} in {fen}"
    advance = chess.square_rank(best.to_square) - chess.square_rank(best.from_square)
    return {
        "n_legal": len(legal),
        "n_captures": sum(board.is_capture(m) for m in legal),
        "n_checks": sum(board.gives_check(m) for m in legal),
        "in_check": board.is_check(),
        "n_pawns": chess.popcount(board.pawns),
        "n_pieces": chess.popcount(board.occupied & ~board.pawns & ~board.kings),
        "queens": chess.popcount(board.queens),
        "material_balance": material(us) - material(them),
        "own_loose": _loose(board, us),
        "opp_loose": _loose(board, them),
        "own_king_attacks": _king_attacks(board, us),
        "opp_king_attacks": _king_attacks(board, them),
        "own_king_shield": _king_shield(board, us),
        "best_piece": piece,
        "best_capture": board.is_capture(best),
        "best_check": board.gives_check(best),
        "best_promotion": best.promotion is not None,
        "best_castling": board.is_castling(best),
        "best_backward": (advance if us == chess.WHITE else -advance) < 0,
        "best_distance": chess.square_distance(best.from_square, best.to_square),
        "best_to_attacked": board.is_attacked_by(them, best.to_square),
        "best_was_threatened": board.is_attacked_by(them, best.from_square),
    }


def _chunk(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    out = [{"position_id": pid, **board_features(fen, best)} for pid, fen, best in rows]
    return pl.DataFrame(out, schema=BOARD_SCHEMA)


def engine_features(labels: pl.LazyFrame, obs: pl.LazyFrame) -> pl.LazyFrame:
    """One row per labeled position. The gaps and counts come from the observation table."""
    mate = pl.col("lines").list.first().struct.field("mate")
    label = labels.select("position_id", (mate > 0).fill_null(False).alias("best_is_mate"))
    return (
        obs.filter(pl.col("best_uci").is_not_null())
        .unique("position_id", keep="any")
        .select("position_id", "fen", "best_uci", *[c for c in ENGINE_FEATURES if c[-4:] != "mate"])
        .join(label, on="position_id", how="left")
    )


def build(obs: pl.LazyFrame, labels: pl.LazyFrame, workers: int) -> pl.DataFrame:
    engine = engine_features(labels, obs).sort("position_id").collect()
    rows = engine.select("position_id", "fen", "best_uci").rows()
    chunks = [rows[i : i + CHUNK_POSITIONS] for i in range(0, len(rows), CHUNK_POSITIONS)]
    if workers == 1 or len(chunks) == 1:
        parts = [_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_chunk, chunks))
    out = engine.drop("fen", "best_uci").join(
        pl.concat(parts), on="position_id", how="left", validate="1:1"
    )
    return out.select("position_id", *POSITION_FEATURES)


def quality_report(features: pl.DataFrame, obs: pl.DataFrame) -> dict[str, Any]:
    """Nulls, ranges, and rank correlation with thinking time and with success."""
    numeric = features.with_columns(pl.col(pl.Boolean).cast(pl.Int8))
    j = obs.select("position_id", "time_spent_s", pl.col("y").cast(pl.Int8)).join(
        numeric, on="position_id", how="inner"
    )
    rows = []
    for c in POSITION_FEATURES:
        s = numeric[c]
        if s.null_count() == len(s):
            rows.append({"feature": c, "null_share": 1.0})
            continue
        ok = j.filter(pl.col(c).is_not_null())
        corr = ok.select(
            pl.corr(c, "time_spent_s", method="spearman").alias("t"),
            pl.corr(c, "y", method="spearman").alias("y"),
        ).row(0)
        rows.append(
            {
                "feature": c,
                "null_share": round(s.null_count() / len(s), 4),
                "min": s.min(),
                "mean": round(float(s.mean()), 3),  # type: ignore[arg-type]
                "max": s.max(),
                "corr_time": round(corr[0], 3),
                "corr_success": round(corr[1], 3),
            }
        )
    return {"positions": features.height, "observations": j.height, "features": rows}


def _markdown(r: dict[str, Any]) -> str:
    lines = [
        "# build_features report",
        "",
        f"- positions: {r['positions']:,}; observations: {r['observations']:,}",
        "- corr = Spearman rank correlation over the sampled decisions (unweighted)",
        "",
        "| feature | null | min | mean | max | corr with time | corr with success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {f['feature']} | 100% | | | | | |" for f in r["features"] if "min" not in f]
    lines += [
        f"| {f['feature']} | {f['null_share']:.1%} | {f['min']:.4g} | {f['mean']:.4g} | "
        f"{f['max']:.4g} | {f['corr_time']:+.3f} | {f['corr_success']:+.3f} |"
        for f in r["features"]
        if "min" in f
    ]
    return "\n".join(lines) + "\n"


def run(obs_path: Path, labels_dir: Path, out_dir: Path, workers: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    obs = pl.scan_parquet(obs_path)
    features = build(obs, pl.scan_parquet(labels_dir / "part-*.parquet"), workers)
    write_parquet_atomic(features, out_dir / "position_features.parquet")
    report = quality_report(features, obs.collect())
    report["seconds"] = round(time.perf_counter() - t0, 1)
    write_atomic_json(out_dir / "_features_report.json", report)
    (out_dir / "_features_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    folder = settings.interim_dir / "positions"
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--observations", type=Path, default=folder / "labeled_observations.parquet")
    p.add_argument("--labels", type=Path, help="default: <observations folder>/labels")
    p.add_argument("--workers", type=int, default=cfg.parse.workers)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    folder = args.observations.parent
    report = run(args.observations, args.labels or folder / "labels", folder, args.workers)
    log.info("%s", json.dumps({k: v for k, v in report.items() if k != "features"}))
    return 0
