import numpy as np
import polars as pl
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyro")

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.models.validate import (
    at_clock,
    at_rating,
    by_cell,
    changed,
    jittered,
    judge,
    m0_budgets,
    summary,
)
from zeitnot.positions.human_moves import RATING_FEATURES


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")


def test_judge() -> None:
    assert judge(-0.049, 0.001, 0.05) == "ok"
    assert judge(0.08, 0.03, 0.05) == "unclear"
    assert judge(-0.08, 0.01, 0.05) == "outside"


def test_cells_are_judged_separately_and_small_ones_skipped(cfg: PipelineConfig) -> None:
    n = [300, 300, 50]
    rows = pl.DataFrame({
        "tc_class": ["blitz"] * 650, "mover_elo": [1500] * 650,
        "category": ["quiet"] * n[0] + ["tactical"] * n[1] + ["endgame"] * n[2],
    })  # fmt: skip
    gap = np.repeat([0.01, 0.2, 0.9], n)
    table = by_cell(rows, ["tc_class", "category"], lambda i: (float(gap[i].mean()), 0.01), cfg)
    assert [(r["category"], r["gap"], r["verdict"]) for r in table] == [
        ("quiet", 0.01, "ok"), ("tactical", 0.2, "outside")
    ]  # fmt: skip
    assert summary(table) == {"cells": 2, "ok": 1, "unclear": 0, "outside": 1}


def test_changing_the_player_and_the_clock() -> None:
    rows = pl.DataFrame({
        "game_id": ["b", "a"], "ply": [10, 12], "mover_elo": [900, 1000],
        **{f: [0.1, 0.2] for f in RATING_FEATURES},
        "base_s": [180, 600], "increment_s": [2, 5], "own_clk_before_s": [50.0, 60.0],
        "opp_clk_s": [55.0, 65.0],
    })  # fmt: skip
    ref = pl.DataFrame({
        "game_id": ["a", "b"], "ply": [12, 10],
        **{f"{f}_{r}": [r / 1e4, r / 1e4 + 0.5] for f in RATING_FEATURES for r in (1100, 2100)},
    })  # fmt: skip
    out = at_rating(rows, ref, 2100)
    assert out["mover_elo"].to_list() == [2100, 2100]
    assert out["human_p_best"].to_list() == pytest.approx([0.71, 0.21])
    clock = at_clock(rows, 300, 200)
    assert clock.schema == rows.schema
    assert clock.row(0)[-4:] == (300, 0, 200.0, 200.0)


def test_changed_counts_the_wrong_direction() -> None:
    r = changed(np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.5, 0.8, 1.0, 1.2]), up=False)
    assert r == {"wrong_share": 0.25, "typical_size": 0.2, "median_ratio": 0.9}


def test_m0_budgets_use_the_nearest_rating(cfg: PipelineConfig) -> None:
    table = pl.DataFrame({
        "tc_class": ["blitz"] * 2, "category": ["quiet"] * 2, "rating": [400, 450],
        "budget_s": [9.0, 8.0], "budget_strict_s": [5.0, 4.0],
    })  # fmt: skip
    rows = pl.DataFrame({
        "tc_class": ["blitz"] * 2, "category": ["quiet"] * 2, "mover_elo": [440, 300],
    })  # fmt: skip
    b = m0_budgets(table, rows, cfg)
    assert b[cfg.budget.quantile].tolist() == [8.0, 9.0]
    assert b[cfg.budget.strict_quantile].tolist() == [4.0, 5.0]


def test_jitter_stays_within_the_recorded_second() -> None:
    t = np.full(1000, 3.0)
    x = jittered(t, 0)
    assert x.min() >= 2.5 and x.max() <= 3.5 and x.std() > 0.2
