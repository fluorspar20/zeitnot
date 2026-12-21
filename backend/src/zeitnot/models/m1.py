"""M1: gradient-boosted trees for success and for the thinking time of successful moves.

Two LightGBM models on the features of ``models.dataset``:

- success: P(acceptable move | position, rating, context);
- time: P(T <= t | acceptable move, position, rating, context).

The time model is a distribution regression: every successful decision is asked at each
time of a fixed grid whether the player had moved by then, and one classifier with
``log t`` as an input learns all answers together. Quantiles come from inverting the
predicted curve. Direct quantile regression is not an option: LightGBM does not allow
monotonicity constraints with it, because it re-estimates leaf values in a way that would
break them. The grid also suits clocks with whole seconds, where quantiles of the raw
values would jump.

Monotonicity by construction, everything else held fixed: more time on the clock, a longer
base time or increment never lowers the success probability and never shortens the time; a
higher rating never lowers success and never lengthens the time. The human-move features
depend on the rating too, so the rating rule is not guaranteed once they change with it.

Known limitation: the time model sees successful decisions only. Players who searched long
and failed are missing from it, so its quantiles are typical times of those who succeeded,
not the time needed to find a move. M1 is the baseline for models that handle this.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from zeitnot.config import M1Config, PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json
from zeitnot.models import m0
from zeitnot.models.dataset import FEATURES, servable_expr, split_expr, training_table

log = logging.getLogger(__name__)

MORE_TIME = ["base_s", "increment_s", "own_clk_before_s"]
SUCCESS_SIGNS = dict.fromkeys([*MORE_TIME, "mover_elo", "human_p_acceptable"], 1)
TIME_SIGNS = dict.fromkeys(MORE_TIME, -1) | {"mover_elo": 1, "log_t": 1}  # signs of P(T <= t)


def matrix(rows: pl.DataFrame, features: list[str]) -> np.ndarray:
    return rows.select(pl.col(features).cast(pl.Float32)).to_numpy()


def _train(
    x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, names: list[str],
    signs: dict[str, int], cfg: M1Config, seed: int,
) -> lgb.Booster:  # fmt: skip
    params = {
        "objective": "binary",
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": cfg.feature_fraction,
        "monotone_constraints": [signs.get(n, 0) for n in names],
        # The "advanced" method let a few small violations through on our data (LightGBM
        # 4.7); "basic" gave none, with the same accuracy.
        "monotone_constraints_method": "basic",
        "num_threads": cfg.threads,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    train = lgb.Dataset(x, y, feature_name=names, free_raw_data=True)
    valid = lgb.Dataset(xv, yv, reference=train)
    return lgb.train(
        params, train, cfg.max_rounds, valid_sets=[valid],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )  # fmt: skip


def with_times(x: np.ndarray, grid: list[float]) -> np.ndarray:
    """Each row once per grid time, with log t as an extra last column."""
    log_t = np.tile(np.log(np.asarray(grid, dtype=np.float32)), len(x))
    return np.column_stack([np.repeat(x, len(grid), axis=0), log_t])


def quantile_from_cdf(cdf: np.ndarray, grid: list[float], q: float) -> np.ndarray:
    """Invert curves given at the grid times (rows of ``cdf``), linearly in log t.

    Before the first grid time the curve rises linearly in t from 0 at t = 0. A curve that
    never reaches q gives the last grid time.
    """
    t = np.asarray(grid)
    k = (cdf >= q).argmax(axis=1)
    reached = cdf[:, -1] >= q
    rows = np.arange(len(cdf))
    hi, lo = cdf[rows, k], cdf[rows, np.maximum(k - 1, 0)]
    w = np.clip((q - lo) / np.maximum(hi - lo, 1e-12), 0, 1)
    inner = np.exp((1 - w) * np.log(t[np.maximum(k - 1, 0)]) + w * np.log(t[k]))
    first = t[0] * q / np.maximum(hi, 1e-12)
    return np.where(~reached, t[-1], np.where(k == 0, first, inner))


@dataclass
class M1:
    success: lgb.Booster
    time: lgb.Booster
    grid: list[float]
    features: list[str]

    def p_success(self, rows: pl.DataFrame) -> np.ndarray:
        return np.asarray(self.success.predict(matrix(rows, self.features)))

    def time_cdf(self, rows: pl.DataFrame) -> np.ndarray:
        """P(T <= t | success) at the grid times, one row per decision."""
        x = with_times(matrix(rows, self.features), self.grid)
        return np.asarray(self.time.predict(x)).reshape(-1, len(self.grid))

    def time_quantile(self, rows: pl.DataFrame, q: float) -> np.ndarray:
        return quantile_from_cdf(self.time_cdf(rows), self.grid, q)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.success.save_model(folder / "success.txt")
        self.time.save_model(folder / "time.txt")
        write_atomic_json(folder / "model.json", {"grid": self.grid, "features": self.features})

    @classmethod
    def load(cls, folder: Path) -> M1:
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        return cls(
            lgb.Booster(model_file=folder / "success.txt"),
            lgb.Booster(model_file=folder / "time.txt"),
            meta["grid"],
            meta["features"],
        )


def fit(
    train: pl.DataFrame,
    valid: pl.DataFrame,
    cfg: PipelineConfig,
    *,
    features: list[str] = FEATURES,
    constrained: bool = True,
) -> M1:
    """Fit both models; ``valid`` decides when to stop adding trees."""
    grid = cfg.m1.time_grid_s

    def answers(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        solved = rows.filter(pl.col("y"))
        t = solved["time_spent_s"].to_numpy()
        x = with_times(matrix(solved, features), grid)
        return x, (t[:, None] <= np.asarray(grid)).ravel()

    success = _train(
        matrix(train, features), train["y"].to_numpy(),
        matrix(valid, features), valid["y"].to_numpy(),
        features, SUCCESS_SIGNS if constrained else {}, cfg.m1, cfg.seed,
    )  # fmt: skip
    signs = TIME_SIGNS if constrained else {"log_t": 1}
    timing = _train(*answers(train), *answers(valid), [*features, "log_t"], signs, cfg.m1, cfg.seed)
    return M1(success, timing, grid, features)


# --- evaluation --------------------------------------------------------------


def auc(score: np.ndarray, y: np.ndarray) -> float:
    ranks = pl.Series(score).rank().to_numpy()
    n = int(y.sum())
    return float((ranks[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def success_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = pl.DataFrame({"p": p, "y": y.astype(float)}).with_columns(
        (pl.col("p") * 10).floor().alias("b")
    )
    gaps = bins.group_by("b").agg(
        pl.len(), (pl.col("p").mean() - pl.col("y").mean()).abs().alias("g")
    )
    return {
        "log_loss": round(float(-np.mean(np.where(y, np.log(p), np.log(1 - p)))), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "auc": round(auc(p, y), 4),
        "calibration_error": round(float((gaps["g"] * gaps["len"]).sum() / len(y)), 4),
    }


def coverage(t: np.ndarray, bound: np.ndarray) -> float:
    """Share of times below ``bound``; a recorded second t stands for [t - 0.5, t + 0.5]."""
    return float(np.clip(bound - (t - 0.5), 0, 1).mean())


def time_metrics(cdf: np.ndarray, t: np.ndarray, cfg: PipelineConfig) -> dict[str, float]:
    grid = np.asarray(cfg.m1.time_grid_s)
    brier = ((cdf - (t[:, None] <= grid)) ** 2).mean(axis=0)
    median = quantile_from_cdf(cdf, cfg.m1.time_grid_s, 0.5)
    out = {
        # Brier score averaged over log time: the usual summary of a predicted distribution.
        "integrated_brier": round(
            float(np.trapezoid(brier, np.log(grid)) / math.log(grid[-1] / grid[0])), 4
        ),
        "rank_corr": round(
            pl.select(pl.corr(pl.Series(median), pl.Series(t), method="spearman")).item(), 4
        ),
    }
    for q in (cfg.budget.strict_quantile, cfg.budget.quantile):
        bound = quantile_from_cdf(cdf, cfg.m1.time_grid_s, q)
        out[f"coverage_{q:g}"] = round(coverage(t, bound), 4)
    return out


BAND = 400
GROUP = ["tc_class", "category", "band"]


def _banded(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(
        pl.col("category").cast(pl.String), (pl.col("mover_elo") // BAND * BAND).alias("band")
    )


def group_cdf(train: pl.DataFrame, rows: pl.DataFrame, grid: list[float]) -> np.ndarray:
    """Baseline without position features: the empirical time distribution of the group."""
    names = [f"c{i}" for i in range(len(grid))]
    hit = [(pl.col("time_spent_s") <= g).mean().alias(n) for g, n in zip(grid, names, strict=True)]
    solved = _banded(train).filter(pl.col("y"))
    table = solved.group_by(GROUP).agg(hit)
    fallback = solved.group_by("tc_class").agg(hit)
    j = _banded(rows).select(GROUP).join(table, on=GROUP, how="left", maintain_order="left")
    f = j.select("tc_class").join(fallback, on="tc_class", how="left", maintain_order="left")
    return j.select(pl.col(n).fill_null(f[n]) for n in names).to_numpy()


def m0_success(m0_table: pl.DataFrame, rows: pl.DataFrame, cfg: PipelineConfig) -> np.ndarray:
    grid = cfg.budget.rating_grid
    nearest = ((pl.col("mover_elo") / grid.step).round() * grid.step).clip(grid.min, grid.max)
    return (
        rows.select(
            "tc_class", pl.col("category").cast(pl.String), nearest.cast(pl.Int64).alias("rating")
        )
        .join(m0_table.with_columns(pl.col("rating").cast(pl.Int64)),
              on=["tc_class", "category", "rating"], how="left", maintain_order="left")["p_inf"]
        .to_numpy()
    )  # fmt: skip


def monotonicity_violations(model: M1, rows: pl.DataFrame, cfg: PipelineConfig) -> dict[str, int]:
    """Move one input at a time in its "easier" direction and count broken rules."""
    changes = {
        "more_clock": pl.col("own_clk_before_s") * 2,
        "longer_base": pl.col("base_s") * 2,
        "more_increment": pl.col("increment_s") + 5,
        "higher_rating": pl.col("mover_elo") + 300,
    }
    p, b = model.p_success(rows), model.time_quantile(rows, cfg.budget.quantile)
    out = {}
    for name, change in changes.items():
        moved = rows.with_columns(change)
        longer = model.time_quantile(moved, cfg.budget.quantile) - b
        wrong_way = longer > 1e-6 if name == "higher_rating" else longer < -1e-6
        out[name] = int((model.p_success(moved) < p - 1e-9).sum() + wrong_way.sum())
    return out


def evaluate(model: M1, test: pl.DataFrame, cfg: PipelineConfig) -> dict[str, Any]:
    solved = test.filter(pl.col("y"))
    return {
        "success": success_metrics(model.p_success(test), test["y"].to_numpy()),
        "time": time_metrics(model.time_cdf(solved), solved["time_spent_s"].to_numpy(), cfg),
    }


def by_group(model: M1, test: pl.DataFrame, cfg: PipelineConfig) -> list[dict[str, Any]]:
    """Calibration within class x category and class x rating band."""
    q = cfg.budget.quantile
    rows = _banded(test).with_columns(
        pl.Series("p", model.p_success(test)), pl.Series("b", model.time_quantile(test, q))
    )
    covered = (pl.col("b") - (pl.col("time_spent_s") - 0.5)).clip(0, 1)
    out = []
    for group in ("category", "band"):
        table = rows.group_by("tc_class", group).agg(
            pl.len().alias("n"),
            pl.col("p").mean().round(3).alias("predicted"),
            pl.col("y").mean().round(3).alias("actual"),
            covered.filter(pl.col("y")).mean().round(3).alias("coverage"),
            pl.col("b").quantile(0.1).round(1).alias("median_time_p10"),
            pl.col("b").quantile(0.9).round(1).alias("median_time_p90"),
        )
        out += table.rename({group: "group"}).sort("tc_class", "group").to_dicts()
    return out


def _markdown(r: dict[str, Any], cfg: PipelineConfig) -> str:
    qs = [f"coverage_{q:g}" for q in (cfg.budget.strict_quantile, cfg.budget.quantile)]
    lines = [
        "# M1 report",
        "",
        f"- decisions: {r['rows']}; test metrics on servable positions only ({r['test_rows']:,})",
        f"- trees: {r['trees']}; monotonicity violations: {r['violations']}",
        "",
        "| model | log loss | Brier | AUC | calibration error |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {name} | {m['success']['log_loss']} | {m['success']['brier']} | {m['success']['auc']} "
        f"| {m['success']['calibration_error']} |"
        for name, m in r["models"].items()
    ]
    lines += [
        "",
        f"| time of successful moves | integrated Brier | rank corr | {qs[0]} | {qs[1]} |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {name} | {m['time']['integrated_brier']} | {m['time']['rank_corr']} "
        f"| {m['time'][qs[0]]} | {m['time'][qs[1]]} |"
        for name, m in r["models"].items()
    ]
    lines += [
        "",
        "| class | group | n | predicted success | actual | coverage of median "
        "| predicted median time (10th-90th percentile) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {g['tc_class']} | {g['group']} | {g['n']:,} | {g['predicted']:.1%} | {g['actual']:.1%} "
        f"| {g['coverage'] or 0:.1%} | {g['median_time_p10']}-{g['median_time_p90']} s |"
        for g in r["groups"]
    ]
    lines += ["", "Most used features (share of total gain):", ""]
    for name, top in r["importance"].items():
        lines.append(f"- {name}: " + ", ".join(f"{f} {s:.0%}" for f, s in top))
    return "\n".join(lines) + "\n"


def _importance(booster: lgb.Booster, n: int = 10) -> list[tuple[str, float]]:
    gain = booster.feature_importance("gain")
    top = np.argsort(-gain)[:n]
    return [(booster.feature_name()[i], round(float(gain[i] / gain.sum()), 4)) for i in top]


def run(folder: Path, out_dir: Path, cfg: PipelineConfig, *, ablations: bool) -> dict[str, Any]:
    obs = pl.scan_parquet(folder / "labeled_observations.parquet")
    table = (
        training_table(
            obs,
            pl.scan_parquet(folder / "position_features.parquet"),
            pl.scan_parquet(folder / "human_features.parquet"),
        )
        .filter(pl.col("tc_class").is_in(cfg.time_controls.supported) & (pl.col("n_legal") > 1))
        .sort("game_id", "ply")
        .collect()
        .with_columns(split_expr(cfg))
    )
    train, valid, test = (table.filter(pl.col("split") == s) for s in ("train", "valid", "test"))
    test = test.filter(servable_expr(cfg))
    t0 = time.perf_counter()
    model = fit(train, valid, cfg)
    log.info("fitted in %.0f s", time.perf_counter() - t0)
    model.save(out_dir / "m1")

    train_servable = train.filter(servable_expr(cfg))
    solved = test.filter(pl.col("y"))
    m0_table = m0.fit(
        obs.join(train.lazy().select("game_id").unique(), on="game_id", how="semi").collect(), cfg
    )
    models = {
        "M1": evaluate(model, test, cfg),
        "averages (category, rating, class)": {
            "success": success_metrics(m0_success(m0_table, test, cfg), test["y"].to_numpy()),
            "time": time_metrics(
                group_cdf(train_servable, solved, cfg.m1.time_grid_s),
                solved["time_spent_s"].to_numpy(), cfg,
            ),
        },
    }  # fmt: skip
    if ablations:
        no_human = [f for f in FEATURES if not f.startswith("human_")]
        models["M1 without human-move features"] = evaluate(
            fit(train, valid, cfg, features=no_human), test, cfg
        )
        models["M1 without monotonicity rules"] = evaluate(
            fit(train, valid, cfg, constrained=False), test, cfg
        )
    report = {
        "rows": {s: table.filter(pl.col("split") == s).height for s in ("train", "valid", "test")},
        "test_rows": test.height,
        "trees": {"success": model.success.best_iteration, "time": model.time.best_iteration},
        "violations": monotonicity_violations(model, test, cfg),
        "models": models,
        "groups": by_group(model, test, cfg),
        "importance": {"success": _importance(model.success), "time": _importance(model.time)},
        "config": {"m1": cfg.m1.model_dump(), "split": cfg.split.model_dump(), "seed": cfg.seed},
    }
    write_atomic_json(out_dir / "m1" / "_report.json", report)
    (out_dir / "m1" / "_report.md").write_text(_markdown(report, cfg), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", type=Path, default=settings.interim_dir / "positions")
    p.add_argument("--out", type=Path, default=settings.processed_dir)
    p.add_argument("--ablations", action="store_true", help="also fit the comparison variants")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run(args.positions, args.out, cfg, ablations=args.ablations)
    log.info("%s", json.dumps(report["models"]))
    return 1 if any(report["violations"].values()) else 0
