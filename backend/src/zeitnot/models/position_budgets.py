"""position_budgets job: budget and solve rate of every Trainer position on a rating grid.

For each position, class and rating the models are asked about one fixed situation, the
reference context:

- the class's reference time control, both clocks at the median of real games in that time
  control at that move number and rating, players of equal rating;
- both players' previous thinking times at the median of the class;
- an opponent's move that was not obvious beforehand (a low quantile).

The previous thinking times are typical ones and not zero. In games a quick move by the
opponent goes with a simple position, so "the opponent used no time" would shorten the
budget although it leaves the player less time to prepare. How much more time a player
needs who sees the position without having played the game cannot be read off game data.

Results per position and class, as lists over the rating grid:

- ``budget_s`` / ``budget_strict_s``: time by which half (30%) of the players would have
  found an acceptable move (M2);
- ``solve_rate``: share of players who find one in a game (M1). It stands in for the share
  who would *ever* find one, which game data does not determine.

Shape rules are enforced over the grid, because the human-move features change with the
rating: budgets never increase and solve rates never decrease with rating (isotonic
regression), and rapid is never below blitz. Budgets are clipped per class at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from zeitnot.config import PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json, write_parquet_atomic
from zeitnot.models.dataset import TRAINING_FILES, load_splits, training_table
from zeitnot.models.m1 import M1
from zeitnot.models.m2 import M2
from zeitnot.models.registry import code_state, record
from zeitnot.positions.human_moves import RATING_FEATURES

log = logging.getLogger(__name__)

VALUES = ["budget_s", "budget_strict_s", "solve_rate"]


def reference_clocks(moves: pl.LazyFrame, games: pl.LazyFrame, cfg: PipelineConfig) -> pl.DataFrame:
    """Median clock before a move: one row per class, grid rating and move number.

    Cells with too few moves take the value of the nearest rating (towards the best-covered
    one) and then of the previous move number. Clocks never rise with the move number.
    """
    p = cfg.budget.per_position
    ratings = p.rating_grid.values()
    parts = []
    for tc in cfg.time_controls.supported:
        ref = cfg.time_controls.reference[tc]
        elo = pl.when(pl.col("side") == "w").then("white_elo").otherwise("black_elo")
        nearest = ((elo - ratings[0]) / p.rating_grid.step).round() * p.rating_grid.step
        table = (
            moves.filter(~pl.col("berserk") & pl.col("own_clk_before_s").is_not_null())
            .join(
                games.filter(
                    (pl.col("base_s") == ref.base_s) & (pl.col("increment_s") == ref.increment_s)
                ).select("game_id", "white_elo", "black_elo"),
                on="game_id",
            )
            .select(
                (nearest.cast(pl.Int64) + ratings[0]).clip(ratings[0], ratings[-1]).alias("rating"),
                ((pl.col("ply") + 1) // 2).cast(pl.Int64).alias("move_number"),
                "own_clk_before_s",
            )
            .group_by("rating", "move_number")
            .agg(pl.len().alias("n"), pl.col("own_clk_before_s").median().alias("clock_s"))
            .filter(pl.col("n") >= p.min_clock_moves)
            .collect()
        )
        if table.is_empty():
            raise ValueError(f"no games in the reference time control of {tc}")
        last = int(table["move_number"].max())  # type: ignore[arg-type]
        grid = pl.DataFrame({"rating": ratings}).join(
            pl.DataFrame({"move_number": range(1, last + 1)}), how="cross"
        )
        clock = (
            grid.join(table, on=["rating", "move_number"], how="left")
            .sort("rating", "move_number")["clock_s"]
            .to_numpy()
            .astype(float)
            .reshape(len(ratings), last)
        )
        middle = int((~np.isnan(clock)).sum(axis=1).argmax())  # the best-covered rating
        for i in [*range(middle - 1, -1, -1), *range(middle + 1, len(ratings))]:
            inner = clock[i + 1 if i < middle else i - 1]
            clock[i] = np.where(np.isnan(clock[i]), inner, clock[i])
        clock = np.fmin.accumulate(clock, axis=1)  # also carries values over gaps
        clock = np.where(np.isnan(clock), float(ref.base_s), clock)
        parts.append(
            grid.sort("rating", "move_number").with_columns(
                pl.lit(tc).alias("tc_class"), pl.Series("clock_s", clock.ravel())
            )
        )
    return pl.concat(parts)


def isotonic_rows(x: np.ndarray, *, increasing: bool) -> np.ndarray:
    """Least-squares monotone fit of every row, by the min-max formula: the value at i is
    the largest over starts s <= i of the smallest mean of x[s..e] over ends e >= i."""
    if not increasing:
        return -isotonic_rows(-x, increasing=True)
    n = x.shape[1]
    total = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, axis=1, dtype=float)], axis=1)
    out = np.full(x.shape, -np.inf)
    for s in range(n):
        lowest = np.full(len(x), np.inf)
        for e in range(n - 1, s - 1, -1):  # lowest mean over ends >= e
            lowest = np.minimum(lowest, (total[:, e + 1] - total[:, s]) / (e + 1 - s))
            out[:, e] = np.maximum(out[:, e], lowest)
    return out


def interpolate(values: np.ndarray, at: list[int], rating: int) -> np.ndarray:
    """``values[:, k]`` belongs to rating ``at[k]``; outside, the nearest end applies."""
    r = min(max(rating, at[0]), at[-1])
    hi = int(np.searchsorted(at, r))
    if at[hi] == r:
        return values[:, hi]
    w = (r - at[hi - 1]) / (at[hi] - at[hi - 1])
    return (1 - w) * values[:, hi - 1] + w * values[:, hi]


def pool_rows(pool: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    """The training-table row of each pool position (its source decision), in pool order."""
    ply = 2 * pl.col("move_number").cast(pl.Int64) - (pl.col("side") == "w").cast(pl.Int64)
    keys = pool.select(
        pl.col("position_id").alias("pool_id"),
        pl.col("source_game_id").alias("game_id"),
        ply.cast(table.schema["ply"]).alias("ply"),
    )
    rows = keys.join(table, on=["game_id", "ply"], how="left", maintain_order="left")
    if (rows["position_id"] != rows["pool_id"]).fill_null(True).any():
        raise ValueError("pool positions without their source decision")
    return rows.drop("pool_id")


def typical_context(train: pl.DataFrame, cfg: PipelineConfig) -> dict[str, dict[str, float]]:
    q = cfg.budget.per_position.opp_move_quantile
    out = {}
    for tc in cfg.time_controls.supported:
        rows = train.filter(pl.col("tc_class") == tc)
        out[tc] = {
            "prev_own_time_s": float(rows["prev_own_time_s"].median()),  # type: ignore[arg-type]
            "opp_prev_time_s": float(rows["opp_prev_time_s"].median()),  # type: ignore[arg-type]
            "human_p_opp_move": float(rows["human_p_opp_move"].quantile(q)),  # type: ignore[arg-type]
        }
    return out


def in_reference_context(
    rows: pl.DataFrame, tc: str, rating: int, human: dict[str, np.ndarray],
    clocks: pl.DataFrame, context: dict[str, float], cfg: PipelineConfig,
) -> pl.DataFrame:  # fmt: skip
    """The same positions, faced by a player of this rating in the reference situation."""
    ref = cfg.time_controls.reference[tc]
    here = clocks.filter((pl.col("tc_class") == tc) & (pl.col("rating") == rating))
    clock = here.sort("move_number")["clock_s"].to_numpy()
    if not len(clock):
        raise ValueError(f"no reference clocks for {tc} at {rating}")
    own = clock[np.clip(rows["move_number"].to_numpy().astype(int), 1, len(clock)) - 1]
    fixed = {"base_s": ref.base_s, "increment_s": ref.increment_s, "mover_elo": rating,
             "elo_diff": 0, **context}  # fmt: skip
    return rows.with_columns(
        pl.lit(tc).alias("tc_class"),
        *(pl.lit(v).cast(rows.schema[k]).alias(k) for k, v in fixed.items()),
        *(pl.Series(k, own).cast(rows.schema[k]) for k in ("own_clk_before_s", "opp_clk_s")),
        *(pl.Series(k, v) for k, v in human.items()),
    )


def raw_values(
    rows: pl.DataFrame, human: dict[str, np.ndarray], human_ratings: list[int], ratings: list[int],
    tc: str, clocks: pl.DataFrame, context: dict[str, float], m1: M1, m2: M2,
    cfg: PipelineConfig,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Model answers before the shape rules, [positions, ratings] per value."""
    out: dict[str, list[np.ndarray]] = {v: [] for v in VALUES}
    for rating in ratings:
        features = {k: interpolate(v, human_ratings, rating) for k, v in human.items()}
        asked = in_reference_context(rows, tc, rating, features, clocks, context, cfg)
        out["budget_s"].append(m2.quantile(asked, cfg.budget.quantile))
        out["budget_strict_s"].append(m2.quantile(asked, cfg.budget.strict_quantile))
        out["solve_rate"].append(m1.p_success(asked))
    return {k: np.column_stack(v) for k, v in out.items()}


def apply_rules(
    raw: dict[str, dict[str, np.ndarray]], cfg: PipelineConfig
) -> dict[str, dict[str, np.ndarray]]:
    """Order over ratings, then over classes (fastest first), then the class limits."""
    out: dict[str, dict[str, np.ndarray]] = {}
    previous: dict[str, np.ndarray] | None = None
    for tc in cfg.time_controls.supported:
        # Budgets on the log scale: ratios matter more than differences.
        now = {
            k: np.exp(isotonic_rows(np.log(raw[tc][k]), increasing=False)) for k in VALUES[:2]
        } | {"solve_rate": isotonic_rows(raw[tc]["solve_rate"], increasing=True)}
        if previous:
            now = {k: np.maximum(v, previous[k]) for k, v in now.items()}
        previous = now
        clip = cfg.budget.clip_s[tc]
        out[tc] = {k: np.clip(v, clip.min, clip.max) if k != "solve_rate" else v
                   for k, v in now.items()}  # fmt: skip
    return out


def check(final: dict[str, dict[str, np.ndarray]], cfg: PipelineConfig) -> list[str]:
    problems = []
    eps = 1e-9
    for tc, v in final.items():
        if any(not np.isfinite(x).all() for x in v.values()):
            problems.append(f"{tc}: missing values")
        if (np.diff(v["budget_s"], axis=1) > eps).any() or (
            np.diff(v["budget_strict_s"], axis=1) > eps
        ).any():
            problems.append(f"{tc}: a budget increases with rating")
        if (np.diff(v["solve_rate"], axis=1) < -eps).any():
            problems.append(f"{tc}: a solve rate decreases with rating")
        if (v["budget_strict_s"] > v["budget_s"] + eps).any():
            problems.append(f"{tc}: a strict budget above the regular one")
    classes = cfg.time_controls.supported
    for fast, slow in pairwise(classes):
        if any((final[fast][k] > final[slow][k] + eps).any() for k in VALUES):
            problems.append(f"{fast} above {slow}")
    return problems


def human_grid(path: Path, rows: pl.DataFrame, ratings: list[int]) -> dict[str, np.ndarray]:
    """RATING_FEATURES as [positions, ratings] arrays, in the order of ``rows``."""
    long = pl.read_parquet(path)
    keys = rows.select("game_id", "ply")
    columns: dict[str, list[np.ndarray]] = {f: [] for f in RATING_FEATURES}
    for r in ratings:
        part = keys.join(
            long.filter(pl.col("rating") == r), on=["game_id", "ply"], how="left",
            maintain_order="left",
        )  # fmt: skip
        if part["rating"].null_count():
            raise ValueError(f"positions without human-move predictions at {r}")
        for f in RATING_FEATURES:
            columns[f].append(part[f].to_numpy())
    return {f: np.column_stack(v) for f, v in columns.items()}


def quality_report(
    pool: pl.DataFrame, raw: dict[str, dict[str, np.ndarray]],
    final: dict[str, dict[str, np.ndarray]], m0: pl.DataFrame | None, cfg: PipelineConfig,
) -> dict[str, Any]:  # fmt: skip
    ratings = cfg.budget.per_position.rating_grid.values()
    category = pool["category"].to_numpy()
    shown = [r for r in (800, 1200, 1600, 2000, 2400, 2800) if r in ratings]
    out: dict[str, Any] = {"positions": pool.height, "violations": check(final, cfg)}
    for tc, v in final.items():
        r = raw[tc]["budget_s"]
        clip = cfg.budget.clip_s[tc]
        out[tc] = {
            "positions_with_budget_rising_somewhere": round(
                float((np.diff(np.log(r), axis=1) > 1e-6).any(axis=1).mean()), 4
            ),
            "positions_with_rise_over_10_percent": round(
                float((np.log(r[:, 1:]) - np.minimum.accumulate(np.log(r), axis=1)[:, :-1]
                       > np.log(1.1)).any(axis=1).mean()), 4),
            "at_minimum": round(float((v["budget_s"] <= clip.min).mean()), 4),
            "at_maximum": round(float((v["budget_s"] >= clip.max).mean()), 4),
            "solve_rate_in_range": round(float(
                ((v["solve_rate"] >= cfg.budget.p_inf_min)
                 & (v["solve_rate"] <= cfg.budget.p_inf_max)).mean()), 4),
        }  # fmt: skip
    table = []
    for tc, v in final.items():
        for cat in sorted(set(category)):
            for rating in shown:
                i, k = category == cat, ratings.index(rating)
                b = v["budget_s"][i, k]
                row = {
                    "tc_class": tc, "category": cat, "rating": rating,
                    **{f"p{q}": round(float(np.quantile(b, q / 100)), 1) for q in (10, 50, 90)},
                    "solve_rate": round(float(v["solve_rate"][i, k].mean()), 3),
                }  # fmt: skip
                if m0 is not None:
                    same = m0.filter(
                        (pl.col("tc_class") == tc) & (pl.col("category") == cat)
                        & (pl.col("rating") == rating)
                    )  # fmt: skip
                    row |= {"m0": round(same["budget_s"][0], 1),
                            "m0_solve_rate": round(same["p_inf"][0], 3)}  # fmt: skip
                table.append(row)
    out["budgets"] = table
    return out


def _markdown(r: dict[str, Any], cfg: PipelineConfig) -> str:
    lines = [
        "# Position budgets report",
        "",
        f"- positions: {r['positions']:,}; rule violations after the fixes: "
        f"{r['violations'] or 'none'}",
        f"- typical context: {json.dumps(r['context'])}",
        "",
        "| class | budget rises with rating somewhere (raw) | by over 10% | at minimum "
        "| at maximum | solve rate in range |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tc in cfg.time_controls.supported:
        c = r[tc]
        lines.append(
            f"| {tc} | {c['positions_with_budget_rising_somewhere']:.1%} "
            f"| {c['positions_with_rise_over_10_percent']:.1%} | {c['at_minimum']:.1%} "
            f"| {c['at_maximum']:.1%} | {c['solve_rate_in_range']:.1%} |"
        )
    lines += [
        "",
        "Budgets in seconds over the positions of a category (M0 = the same for all of them):",
        "",
        "| class | category | rating | 10% | median | 90% | M0 | solve rate | M0 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {b['tc_class']} | {b['category']} | {b['rating']} | {b['p10']} | {b['p50']} "
        f"| {b['p90']} | {b.get('m0', '')} | {b['solve_rate']:.0%} "
        f"| {format(b['m0_solve_rate'], '.0%') if 'm0_solve_rate' in b else ''} |"
        for b in r["budgets"]
    ]
    return "\n".join(lines) + "\n"


def run(folder: Path, out_dir: Path, cfg: PipelineConfig) -> dict[str, Any]:
    code = code_state()
    t0 = time.perf_counter()
    pool = pl.read_parquet(out_dir / "trainer_pool.parquet")
    table = training_table(
        pl.scan_parquet(folder / "labeled_observations.parquet"),
        pl.scan_parquet(folder / "position_features.parquet"),
        pl.scan_parquet(folder / "human_features.parquet"),
    ).collect()
    rows = pool_rows(pool, table)
    ratings = cfg.budget.per_position.rating_grid.values()
    human_ratings = cfg.human_moves.grid_ratings
    human = human_grid(folder / "human_grid_features.parquet", rows, human_ratings)
    interim = folder.parent
    clocks = reference_clocks(
        pl.scan_parquet(interim / "moves" / "**" / "*.parquet"),
        pl.scan_parquet(interim / "games" / "**" / "*.parquet"),
        cfg,
    )
    context = typical_context(load_splits(folder, cfg).train_servable, cfg)
    m1 = M1.load(out_dir / "m1")
    m2 = M2.load(out_dir / "m2", "cuda" if torch.cuda.is_available() else "cpu")
    raw = {
        tc: raw_values(rows, human, human_ratings, ratings, tc, clocks, context[tc], m1, m2, cfg)
        for tc in cfg.time_controls.supported
    }
    final = apply_rules(raw, cfg)
    parts = [
        pool.select("position_id").with_columns(
            pl.lit(tc).alias("tc_class"),
            *(pl.Series(k, x.astype(np.float32), dtype=pl.List(pl.Float32))
              for k, x in ((k, v[k]) for k in VALUES)),
        )
        for tc, v in final.items()
    ]  # fmt: skip
    write_parquet_atomic(pl.concat(parts), out_dir / "position_budgets.parquet")
    write_parquet_atomic(clocks, out_dir / "reference_clocks.parquet")
    m0_path = out_dir / "budgets_m0.parquet"
    report = quality_report(
        pool, raw, final, pl.read_parquet(m0_path) if m0_path.exists() else None, cfg
    )
    report |= {"context": context, "seconds": round(time.perf_counter() - t0, 1)}
    write_atomic_json(out_dir / "_position_budgets_report.json", report)
    (out_dir / "_position_budgets_report.md").write_text(_markdown(report, cfg), encoding="utf-8")
    manifest = {
        "budget_model": "m2", "solve_rate_model": "m1", "ratings": ratings,
        "human_ratings": human_ratings, "context": context, "budget": cfg.budget.model_dump(),
        "reference": {k: v.model_dump() for k, v in cfg.time_controls.reference.items()},
        "tau_win_pct": cfg.acceptability.tau_win_pct, "seed": cfg.seed,
    }  # fmt: skip
    write_atomic_json(out_dir / "_position_budgets_manifest.json", manifest)
    files = [folder / f"{f}.parquet" for f in (*TRAINING_FILES, "human_grid_features")]
    record(
        out_dir,
        "position_budgets",
        code=code,
        positions=folder,
        inputs=[*files, out_dir / "trainer_pool.parquet", interim / "moves", interim / "games"],
        cfg=cfg,
        metrics={"positions": pool.height, "violations": report["violations"]},
        uses=("m1", "m2"),
    )
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", type=Path, default=settings.interim_dir / "positions")
    p.add_argument(
        "--out", type=Path, default=settings.processed_dir, help="holds the pool, m1/ and m2/"
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run(args.positions, args.out, cfg)
    log.info("%s", json.dumps({k: v for k, v in report.items() if k != "budgets"}))
    return 1 if report["violations"] else 0
