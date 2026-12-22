"""Validation of the time models on games they have not seen.

Steps:

- ``temporal``: train M1, M2, M2b and M3 on the earlier month(s) only and compare them on
  held-out games of the same months and on the latest month.
- ``ponder-requests``: the test decisions for Maia-3's thinking-time model
  (``tools/maia3/ponder.py``), an outside benchmark for the time predictions.
- ``report``: budgets, calibration in every class x category x rating cell, built-in rules,
  outside checks; includes the results of the two other steps when they exist.

The central check is budget coverage. A budget claims that a share q of the players would
have found an acceptable move by then. So among real decisions, the share found within
their own budget should be q, in every subgroup, with failures treated as censored.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from zeitnot.config import PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json, write_parquet_atomic
from zeitnot.models import m0, m1, m2, m2b, m3
from zeitnot.models.dataset import (
    load_splits,
    servable_expr,
    training_table,
)
from zeitnot.models.m2b import group_cells
from zeitnot.models.registry import version_of
from zeitnot.models.survival import (
    concordance,
    integrated_brier,
    metrics,
    share_found_by,
)
from zeitnot.positions.human_moves import RATING_FEATURES

log = logging.getLogger(__name__)

BAND = m1.BAND
TEMPORAL, PONDER = "_temporal.json", "ponder_scores.parquet"


def jittered(t: np.ndarray, seed: int) -> np.ndarray:
    """A recorded second stands for [t - 0.5, t + 0.5]; draw a time from it, so that
    budgets are not compared with whole seconds only."""
    return t + np.random.default_rng(seed).uniform(-0.5, 0.5, len(t))


def m0_budgets(table: pl.DataFrame, rows: pl.DataFrame, cfg: PipelineConfig) -> dict[float, Any]:
    """The budgets in use before the learned models: by class, category and nearest rating."""
    grid = cfg.budget.rating_grid
    rating = ((pl.col("mover_elo") / grid.step).round() * grid.step).clip(grid.min, grid.max)
    keys = rows.select(
        "tc_class", pl.col("category").cast(pl.String), rating.cast(pl.Int64).alias("rating")
    )
    found = keys.join(
        table.with_columns(pl.col("rating").cast(pl.Int64)),
        on=["tc_class", "category", "rating"], how="left", maintain_order="left",
    )  # fmt: skip
    return {
        cfg.budget.quantile: found["budget_s"].to_numpy(),
        cfg.budget.strict_quantile: found["budget_strict_s"].to_numpy(),
    }


def cells(rows: pl.DataFrame, by: list[str]) -> dict[tuple, np.ndarray]:
    table = rows.with_row_index("i").select(
        "i", "tc_class", pl.col("category").cast(pl.String),
        (pl.col("mover_elo") // BAND * BAND).alias("band"),
    )  # fmt: skip
    groups = table.sort(*by, "i").group_by(by, maintain_order=True)
    return {k: g["i"].to_numpy() for k, g in groups}


def judge(gap: float, se: float, tolerance: float) -> str:
    """ "ok", "unclear" (outside, but noise could explain it) or "outside"."""
    if abs(gap) <= tolerance:
        return "ok"
    return "outside" if abs(gap) - tolerance > 1.96 * se else "unclear"


def by_cell(
    rows: pl.DataFrame, by: list[str], check: Any, cfg: PipelineConfig
) -> list[dict[str, Any]]:
    """``check(row numbers)`` gives (gap, standard error); small cells are left out."""
    out = []
    for key, i in cells(rows, by).items():
        if len(i) < cfg.validation.min_cell:
            continue
        gap, se = check(i)
        out.append({
            **dict(zip(by, key, strict=True)), "n": len(i), "gap": round(gap, 4),
            "se": round(se, 4), "verdict": judge(gap, se, cfg.validation.tolerance),
        })  # fmt: skip
    return out


def summary(table: list[dict[str, Any]]) -> dict[str, Any]:
    count = {v: sum(r["verdict"] == v for r in table) for v in ("ok", "unclear", "outside")}
    return {"cells": len(table), **count}


def at_rating(rows: pl.DataFrame, reference: pl.DataFrame, rating: int) -> pl.DataFrame:
    """The same decisions as if the player had this rating, human-move features included."""
    names = {f"{f}_{rating}": f for f in RATING_FEATURES}
    ref = reference.select("game_id", "ply", *names).rename(names)
    return (
        rows.drop(RATING_FEATURES)
        .join(ref, on=["game_id", "ply"], how="left", maintain_order="left")
        .with_columns(pl.lit(rating).cast(rows.schema["mover_elo"]).alias("mover_elo"))
    )


def at_clock(rows: pl.DataFrame, base_s: float, clock_s: float) -> pl.DataFrame:
    def same(value: float, column: str) -> pl.Expr:
        return pl.lit(value).cast(rows.schema[column]).alias(column)

    return rows.with_columns(
        same(base_s, "base_s"), same(0, "increment_s"), same(clock_s, "own_clk_before_s"),
        same(clock_s, "opp_clk_s"),
    )  # fmt: skip


def changed(before: np.ndarray, after: np.ndarray, *, up: bool) -> dict[str, float]:
    """How often a value moves the wrong way, and by how much when it does."""
    ratio = after / before
    wrong = ratio < 1 - 1e-6 if up else ratio > 1 + 1e-6
    size = np.abs(np.log(ratio[wrong]))
    return {
        "wrong_share": round(float(wrong.mean()), 4),
        "typical_size": round(float(np.expm1(np.median(size))), 4) if len(size) else 0.0,
        "median_ratio": round(float(np.median(ratio)), 3),
    }


def rules(
    a: m1.M1, b: m2.M2, rows: pl.DataFrame, reference: pl.DataFrame, cfg: PipelineConfig
) -> dict[str, Any]:
    """The built-in rules, and the same questions asked the way budgets will be computed,
    where several inputs change together."""
    q = cfg.budget.quantile
    low, high = min(cfg.human_moves.reference_ratings), max(cfg.human_moves.reference_ratings)
    weak, strong = at_rating(rows, reference, low), at_rating(rows, reference, high)
    blitz, rapid = at_clock(rows, 300, 200), at_clock(rows, 600, 400)
    return {
        "one input at a time": {
            "M1": m1.monotonicity_violations(a, rows, cfg),
            "M2": m2.monotonicity_violations(b, rows, q),
        },
        f"rating {low} -> {high} with its human-move features": {
            "M1 success": changed(a.p_success(weak), a.p_success(strong), up=True),
            "M2 budget": changed(b.quantile(weak, q), b.quantile(strong, q), up=False),
        },
        "blitz 5+0 -> rapid 10+0, both clocks at 2/3": {
            "M1 success": changed(a.p_success(blitz), a.p_success(rapid), up=True),
            "M2 budget": changed(b.quantile(blitz, q), b.quantile(rapid, q), up=True),
        },
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return round(pl.select(pl.corr(pl.Series(a), pl.Series(b), method="spearman")).item(), 4)


def puzzle_check(folder: Path, model: m3.M3, cfg: PipelineConfig) -> dict[str, Any]:
    """Rank correlation with puzzle ratings: difficulty from M3 and single features."""
    source = pl.read_parquet(folder / "sampled_positions.parquet").select(
        "game_id", "ply", "puzzle_rating", "nb_plays"
    )
    rows = (
        training_table(
            pl.scan_parquet(folder / "labeled_observations.parquet"),
            pl.scan_parquet(folder / "position_features.parquet"),
            pl.scan_parquet(folder / "human_features.parquet"),
        )
        .collect()
        .join(source, on=["game_id", "ply"], how="inner")
        .filter(pl.col("n_legal") > 1)
        .sort("game_id", "ply")
    )
    reference = pl.read_parquet(folder / "human_reference_features.parquet")
    rows = m3.with_reference(rows, reference)
    low, high = min(cfg.human_moves.reference_ratings), max(cfg.human_moves.reference_ratings)
    rows = rows.with_columns(pl.Series("difficulty", model.difficulty(rows)))
    out = {}
    for name, part in {
        "all puzzles": rows,
        "at least 50 plays": rows.filter(pl.col("nb_plays") >= 50),
        "kind the Trainer serves": rows.filter(servable_expr(cfg)),
    }.items():
        rating = part["puzzle_rating"].to_numpy()
        out[name] = {
            "n": part.height,
            "M3 difficulty": _spearman(part["difficulty"].to_numpy(), rating),
            **{f"-{c}": _spearman(-part[c].to_numpy(), rating)
               for c in (f"human_p_best_{low}", f"human_p_best_{high}")},
            "gap_1_2": _spearman(part["gap_1_2"].fill_null(100).to_numpy(), rating),
            "median puzzle rating": part["puzzle_rating"].median(),
            "median M3 difficulty": round(part["difficulty"].median()),
        }  # fmt: skip
    return out


# --- temporal ----------------------------------------------------------------


def _scores(
    models: dict[str, Any], rows: pl.DataFrame, train: pl.DataFrame,
    reference: pl.DataFrame, cfg: PipelineConfig,
) -> dict[str, Any]:  # fmt: skip
    grid = np.asarray(cfg.m1.time_grid_s)
    t, y = rows["time_spent_s"].to_numpy(), rows["y"].to_numpy()
    q = cfg.budget.quantile
    label = m2b.ending(t, y, grid)
    pick = np.arange(len(t))

    def behaviour(c: np.ndarray) -> float:
        return round(float(np.log(c.reshape(len(c), -1)[pick, label]).mean()), 4)

    averages = group_cells(train.filter(servable_expr(cfg)), rows, grid)
    p3, _ = models["M3"].predict(m3.with_reference(rows, reference), [1.0])
    share, se = share_found_by(jittered(t, cfg.seed) / models["M2"].quantile(rows, q), y)
    return {
        "n": rows.height,
        "averages: success AUC": round(m1.auc(averages[..., 0].sum(axis=1), y), 4),
        "averages: behaviour log-likelihood": behaviour(averages),
        **{f"M1: success {k}": v for k, v in
           m1.success_metrics(models["M1"].p_success(rows), y).items()},
        **{f"M2: {k}": v for k, v in
           metrics(models["M2"].find_curve(rows, grid), t, y, grid).items()
           if k != "calibration_by_time"},
        f"M2: found within the {q:.0%} budget": round(share, 4),
        "M2: its standard error": round(se, 4),
        "M2b: behaviour log-likelihood": behaviour(models["M2b"].cells(rows)),
        **{f"M3: success {k}": v for k, v in m1.success_metrics(p3, y).items()},
    }  # fmt: skip


def temporal(folder: Path, out_dir: Path, cfg: PipelineConfig) -> dict[str, Any]:
    s = load_splits(folder, cfg)
    reference = pl.read_parquet(folder / "human_reference_features.parquet")
    months = sorted(s.train["month"].unique())
    if len(months) < 2:
        raise SystemExit("the temporal check needs at least two months")
    latest = months[-1]
    early = pl.col("month") < latest
    train, valid = s.train.filter(early), s.valid.filter(early)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = cfg.m1.time_grid_s
    models = {
        "M1": m1.fit(train, valid, cfg),
        "M2": m2.fit(train, valid, cfg.m2, seed=cfg.seed, device=device)[0],
        "M2b": m2b.fit(train, valid, cfg.m2b, grid, seed=cfg.seed, device=device)[0],
        "M3": m3.fit(
            m3.with_reference(train.filter(servable_expr(cfg)), reference), cfg, device=device
        )[0],
    }
    # Nothing of the latest month was used, so all of its games can serve as test data.
    everything = pl.concat([s.train, s.valid]).filter(servable_expr(cfg))
    later = pl.concat([everything.filter(~early), s.test.filter(~early)])
    return {
        "trained on": months[:-1],
        "latest month": latest,
        "same months": _scores(models, s.test.filter(early), train, reference, cfg),
        # The models trained on all months, on the same games: what more data brings.
        "same months, trained on all": _scores(
            load_models(out_dir), s.test.filter(early), s.train, reference, cfg
        ),
        "later month": _scores(models, later, train, reference, cfg),
    }


# --- report ------------------------------------------------------------------


def ponder_requests(folder: Path, cfg: PipelineConfig) -> pl.DataFrame:
    test = load_splits(folder, cfg).test
    asked = pl.read_parquet(folder / "human_requests.parquet").filter(pl.col("kind") == "now")
    clocks = test.select(
        "game_id", "ply", "base_s", "increment_s", pl.col("own_clk_before_s").alias("clock_s")
    )
    return asked.join(clocks, on=["game_id", "ply"], how="inner").drop("kind")


def ponder_check(folder: Path, scores: Path, test: pl.DataFrame, ours: dict) -> dict[str, Any]:
    ids = pl.read_parquet(
        folder / "human_requests.parquet", columns=["request_id", "game_id", "ply", "kind"]
    ).filter(pl.col("kind") == "now")
    maia = pl.read_parquet(scores).join(ids, on="request_id")
    j = test.select("game_id", "ply", "tc_class", "time_spent_s").join(
        maia, on=["game_id", "ply"], how="left", maintain_order="left"
    )
    if j["time_score"].null_count():
        raise ValueError("thinking-time predictions are missing for some test decisions")
    all_scores = {"Maia-3 ponder": j["time_score"].to_numpy(), **ours}
    t = j["time_spent_s"].to_numpy()
    return {
        tc: {n: _spearman(v[i], t[i]) for n, v in all_scores.items()}
        for tc in sorted(j["tc_class"].unique())
        for i in [np.flatnonzero((j["tc_class"] == tc).to_numpy())]
    }


def load_models(out_dir: Path) -> dict[str, Any]:
    kinds = {"M1": m1.M1, "M2": m2.M2, "M2b": m2b.M2b, "M3": m3.M3}
    return {n: kind.load(out_dir / n.lower()) for n, kind in kinds.items()}


def report(folder: Path, out_dir: Path, puzzles: Path, cfg: PipelineConfig) -> dict[str, Any]:
    s = load_splits(folder, cfg)
    test = s.test
    reference = pl.read_parquet(folder / "human_reference_features.parquet")
    models = load_models(out_dir)
    t, y = test["time_spent_s"].to_numpy(), test["y"].to_numpy()
    exact = jittered(t, cfg.seed)
    grid = np.asarray(cfg.m1.time_grid_s)
    quantiles = (cfg.budget.strict_quantile, cfg.budget.quantile)

    train_games = s.train.lazy().select("game_id").unique()
    obs = pl.scan_parquet(folder / "labeled_observations.parquet")
    table = m0.fit(obs.join(train_games, on="game_id", how="semi").collect(), cfg)
    budgets = {
        "M0": m0_budgets(table, test, cfg),
        "M1": {q: models["M1"].time_quantile(test, q) for q in quantiles},
        "M2": {q: models["M2"].quantile(test, q) for q in quantiles},
    }

    group = np.empty(len(t), dtype=np.int64)
    for number, i in enumerate(cells(test, ["tc_class", "category", "band"]).values()):
        group[i] = number
    behaviour = models["M2b"].cells(test)
    p1 = models["M1"].p_success(test)
    curves = {
        "averages (as M0)": m2.group_km(s.train_servable, test, grid),
        "M1": p1[:, None] * models["M1"].time_cdf(test),
        "M2": models["M2"].find_curve(test, grid),
        "M2b at speed 1": m2b.find_curve(behaviour, 1.0),
    }
    overall = {
        n: {k: v for k, v in metrics(c, t, y, grid).items() if k != "calibration_by_time"}
        | {"integrated_brier": round(integrated_brier(c, t, y, grid, group), 4)}
        for n, c in curves.items()
    }

    def coverage(b: np.ndarray, q: float) -> Any:
        def check(i: np.ndarray) -> tuple[float, float]:
            share, se = share_found_by(exact[i] / b[i], y[i])
            return share - q, se

        return check

    levels = {"class x category": ["tc_class", "category"], "class x rating": ["tc_class", "band"],
              "class x category x rating": ["tc_class", "category", "band"]}  # fmt: skip
    budget_table = {}
    for name, b in budgets.items():
        budget_table[name] = {
            "concordance": round(concordance(-b[quantiles[1]], t, y), 4),
            "coverage": {
                f"{q:g}": [round(x, 4) for x in share_found_by(exact / b[q], y)] for q in quantiles
            },
            "cells": {
                f"{q:g}": {k: by_cell(test, by, coverage(b[q], q), cfg) for k, by in levels.items()}
                for q in quantiles
            },
        }

    p3, cdf3 = models["M3"].predict(m3.with_reference(test, reference), cfg.m1.time_grid_s)

    def success(p: np.ndarray) -> Any:
        return lambda i: (
            float(p[i].mean() - y[i].mean()), math.sqrt(float((p[i] * (1 - p[i])).mean()) / len(i))
        )  # fmt: skip

    success_table = {
        n: {k: by_cell(test, by, success(p), cfg) for k, by in levels.items()}
        for n, p in (("M1", p1), ("M3", p3))
    }
    moved = behaviour.sum(axis=2).cumsum(axis=1)[:, :-1]
    q = cfg.budget.quantile
    ours = {
        "M2b": m1.quantile_from_cdf(moved, cfg.m1.time_grid_s, q),
        "M3": m1.quantile_from_cdf(cdf3, cfg.m1.time_grid_s, q),
        "number of legal moves": test["n_legal"].to_numpy().astype(float),
    }
    out = out_dir / "validation"
    main_cells = budget_table["M2"]["cells"][f"{q:g}"]
    rule_table = rules(models["M1"], models["M2"], test, reference, cfg)
    result: dict[str, Any] = {
        "versions": {m: version_of(out_dir, m) for m in ("m1", "m2", "m2b", "m3")},
        "test_rows": test.height,
        "tolerance": cfg.validation.tolerance,
        "quantile": q,
        "find_curves": overall,
        "budgets": budget_table,
        "success": success_table,
        "rules": rule_table,
        "acceptance": {
            "M2 beats M0 and M1 on held-out games": all(
                overall["M2"]["log_likelihood"] > overall[n]["log_likelihood"]
                and overall["M2"]["integrated_brier"] < overall[n]["integrated_brier"]
                for n in ("averages (as M0)", "M1")
            ),
            "M2 budget coverage: no cell clearly outside the tolerance": all(
                summary(c)["outside"] == 0 for c in main_cells.values()
            ),
            "M2 budget coverage: every class x category and class x rating cell within it": all(
                c["verdict"] == "ok" for k in list(levels)[:2] for c in main_cells[k]
            ),
            "no violation of the built-in rules": not any(
                sum(v.values()) for v in rule_table["one input at a time"].values()
            ),
        },
        "temporal": json.loads((out / TEMPORAL).read_text(encoding="utf-8"))
        if (out / TEMPORAL).exists() else None,
        "thinking_time": ponder_check(folder, out / PONDER, test, ours)
        if (out / PONDER).exists() else None,
        "puzzles": puzzle_check(puzzles, models["M3"], cfg)
        if (puzzles / "human_reference_features.parquet").exists() else None,
    }  # fmt: skip
    write_atomic_json(out / "_report.json", result)
    (out / "_report.md").write_text(markdown(result), encoding="utf-8")
    return result


def markdown(r: dict[str, Any]) -> str:
    q = f"{r['quantile']:g}"
    lines = [
        "# Validation report",
        "",
        f"Test decisions: {r['test_rows']:,}. Models: {', '.join(r['versions'].values())}.",
        "",
        "## Verdict",
        "",
    ]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in r["acceptance"].items()]
    lines += [
        "", "## Finding a move (failures censored)", "",
        "| find curve | log-likelihood | integrated Brier | concordance | calibration error |",
        "|---|---:|---:|---:|---:|",
    ]  # fmt: skip
    lines += [
        f"| {n} | {m['log_likelihood']} | {m['integrated_brier']} | {m['concordance']} "
        f"| {m['calibration_error']} |"
        for n, m in r["find_curves"].items()
    ]
    lines += ["", "## Budgets: share of players who find a move within their own budget", ""]
    qs = list(r["budgets"]["M2"]["coverage"])
    lines += ["| budgets | concordance | " + " | ".join(f"target {float(x):.0%}" for x in qs)
              + " | " + " | ".join(f"cells ok / unclear / outside ({k})"
                                   for k in r["budgets"]["M2"]["cells"][q]) + " |",
              "|---|---:|" + "---:|" * (len(qs) + 3)]  # fmt: skip

    def verdicts(table: list[dict[str, Any]]) -> str:
        c = summary(table)
        return f"{c['ok']} / {c['unclear']} / {c['outside']}"

    for n, b in r["budgets"].items():
        lines.append(
            f"| {n} | {b['concordance']} | "
            + " | ".join(f"{b['coverage'][x][0]:.1%} (se {b['coverage'][x][1]:.1%})" for x in qs)
            + " | " + " | ".join(verdicts(t) for t in b["cells"][q].values()) + " |"
        )  # fmt: skip
    lines += [
        "",
        f"M2 budgets (target {float(q):.0%}), gap in points:",
        "",
        "| class | group | n | gap | se | verdict |",
        "|---|---|---:|---:|---:|---|",
    ]
    for level, table in r["budgets"]["M2"]["cells"][q].items():
        for c in table:
            if level.count(" x ") == 2 and c["verdict"] == "ok":
                continue
            group = " ".join(str(c[k]) for k in ("category", "band") if k in c)
            lines.append(
                f"| {c['tc_class']} | {group} | {c['n']:,} | {100 * c['gap']:+.1f} "
                f"| {100 * c['se']:.1f} | {c['verdict']} |"
            )
    lines += [
        "",
        "## Success probability, predicted against observed",
        "",
        "| model | " + " | ".join(r["success"]["M1"]) + " |",
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {n} | " + " | ".join(verdicts(t) for t in levels.values()) + " |"
              for n, levels in r["success"].items()]  # fmt: skip
    lines += ["", "(cells ok / unclear / outside)", "", "## Rules", ""]
    for name, checks in r["rules"].items():
        lines += [f"- {name}:"] + [f"  - {k}: {v}" for k, v in checks.items()]
    if r["temporal"]:
        parts = {k: v for k, v in r["temporal"].items() if isinstance(v, dict)}
        early, latest = ", ".join(r["temporal"]["trained on"]), r["temporal"]["latest month"]
        lines += ["", f"## Trained on {early} only, tested on {early} and on {latest}", ""]
        lines += ["| | " + " | ".join(parts) + " |", "|---|" + "---:|" * len(parts)]
        lines += [
            f"| {k} | " + " | ".join(str(v[k]) for v in parts.values()) + " |"
            for k in parts["same months"]
        ]
    if r["thinking_time"]:
        names = list(next(iter(r["thinking_time"].values())))
        lines += ["", "## Thinking time: rank correlation with the time taken", "",
                  "| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]  # fmt: skip
        lines += [f"| {tc} | " + " | ".join(str(v[n]) for n in names) + " |"
                  for tc, v in r["thinking_time"].items()]  # fmt: skip
    if r["puzzles"]:
        names = list(next(iter(r["puzzles"].values())))
        lines += ["", "## Difficulty against Lichess puzzle ratings (rank correlation)", "",
                  "| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]  # fmt: skip
        lines += [f"| {k} | " + " | ".join(str(v[n]) for n in names) + " |"
                  for k, v in r["puzzles"].items()]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["temporal", "ponder-requests", "report"])
    p.add_argument("--positions", type=Path, default=settings.interim_dir / "positions")
    p.add_argument("--puzzles", type=Path, help="default: <positions folder>/../puzzle_sample")
    p.add_argument("--out", type=Path, default=settings.processed_dir)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    folder = args.out / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    if args.step == "temporal":
        write_atomic_json(folder / TEMPORAL, temporal(args.positions, args.out, cfg))
        return 0
    if args.step == "ponder-requests":
        requests = ponder_requests(args.positions, cfg)
        write_parquet_atomic(requests, folder / "ponder_requests.parquet")
        log.info("%s requests", f"{requests.height:,}")
        return 0
    puzzles = args.puzzles or args.positions.parent / "puzzle_sample"
    result = report(args.positions, args.out, puzzles, cfg)
    log.info("%s", json.dumps(result["acceptance"]))
    return 0 if all(result["acceptance"].values()) else 1
