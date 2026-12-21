from pathlib import Path

import numpy as np
import polars as pl
import pytest

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.models.dataset import FEATURES, split_expr
from zeitnot.models.m1 import (
    M1,
    auc,
    coverage,
    fit,
    group_cdf,
    monotonicity_violations,
    quantile_from_cdf,
    success_metrics,
    time_metrics,
    with_times,
)


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    cfg = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
    small = {"max_rounds": 250, "threads": 2, "min_data_in_leaf": 20, "num_leaves": 15}
    return cfg.model_copy(update={"m1": cfg.m1.model_copy(update=small)})


def table(n: int, seed: int) -> pl.DataFrame:
    """Hard positions (low human_p_acceptable) take longer and fail more often."""
    rng = np.random.default_rng(seed)
    data = {f: rng.random(n) for f in FEATURES}
    data["mover_elo"] = rng.uniform(600, 2600, n)
    data["own_clk_before_s"] = rng.uniform(10, 600, n)
    data["base_s"] = rng.choice([180, 300, 600], n)
    ease = data["human_p_acceptable"]
    data["y"] = rng.random(n) < 0.15 + 0.7 * ease
    mean = 1.0 + 1.5 * (1 - ease) + 0.3 * np.log(data["own_clk_before_s"] / 100)
    data["time_spent_s"] = np.maximum(1, np.exp(rng.normal(mean, 0.6))).round()
    return pl.DataFrame(data).with_columns(
        pl.lit("blitz").alias("tc_class"), pl.lit("quiet").alias("category")
    )


@pytest.fixture(scope="module")
def model(cfg: PipelineConfig) -> M1:
    return fit(table(6000, 0), table(2000, 1), cfg)


def test_quantiles_invert_the_curve() -> None:
    grid = [1.0, 4.0, 16.0]
    cdf = np.array([[0.2, 0.4, 0.8], [0.6, 0.7, 0.9], [0.1, 0.2, 0.3]])
    b = quantile_from_cdf(cdf, grid, 0.5)
    assert b[0] == pytest.approx(4 * 4**0.25)  # a quarter of the way from 4 to 16 in log time
    assert b[1] == pytest.approx(0.5 / 0.6)  # reached before the first grid time
    assert b[2] == 16.0  # never reached
    assert quantile_from_cdf(cdf[:1], grid, 0.4)[0] == pytest.approx(4.0)


def test_each_row_is_asked_at_every_time() -> None:
    x = with_times(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), [1.0, np.e])
    assert x[:, 0].tolist() == [1, 1, 3, 3]
    assert x[:, 2] == pytest.approx([0, 1, 0, 1])


def test_metrics_by_hand() -> None:
    y = np.array([True, False, True, False])
    assert auc(np.array([0.9, 0.1, 0.8, 0.2]), y) == 1.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    assert success_metrics(np.full(4, 0.5), y)["calibration_error"] == 0.0
    assert success_metrics(np.full(4, 0.7), y)["calibration_error"] == pytest.approx(0.2)
    # Recorded 3 s means anywhere in 2.5-3.5 s.
    assert coverage(np.array([3.0, 3.0]), np.array([3.0, 9.0])) == pytest.approx(0.75)


def test_model_learns_the_pattern(model: M1, cfg: PipelineConfig) -> None:
    test = table(3000, 2)
    y = test["y"].to_numpy()
    assert auc(model.p_success(test), y) > 0.65
    easy = test.with_columns(pl.lit(0.95).alias("human_p_acceptable"))
    hard = test.with_columns(pl.lit(0.05).alias("human_p_acceptable"))
    assert model.time_quantile(hard, 0.5).mean() > 1.5 * model.time_quantile(easy, 0.5).mean()
    solved = test.filter("y")
    m = time_metrics(model.time_cdf(solved), solved["time_spent_s"].to_numpy(), cfg)
    assert m["coverage_0.5"] == pytest.approx(0.5, abs=0.05)
    assert m["coverage_0.3"] == pytest.approx(0.3, abs=0.05)
    baseline = group_cdf(table(6000, 0), solved, cfg.m1.time_grid_s)
    base = time_metrics(baseline, solved["time_spent_s"].to_numpy(), cfg)
    assert m["integrated_brier"] < base["integrated_brier"]


def test_monotone_by_construction(model: M1, cfg: PipelineConfig) -> None:
    test = table(1000, 3)
    assert set(monotonicity_violations(model, test, cfg).values()) == {0}
    assert (np.diff(model.time_cdf(test), axis=1) >= 0).all()


def test_the_violation_check_can_fail(cfg: PipelineConfig) -> None:
    free = fit(table(3000, 0), table(1000, 1), cfg, constrained=False)
    assert sum(monotonicity_violations(free, table(1000, 3), cfg).values()) > 0


def test_save_and_load(model: M1, tmp_path: Path) -> None:
    model.save(tmp_path)
    test = table(50, 4)
    again = M1.load(tmp_path)
    assert np.allclose(again.p_success(test), model.p_success(test))
    assert np.allclose(again.time_cdf(test), model.time_cdf(test))


def test_split_keeps_games_together(cfg: PipelineConfig) -> None:
    ids = [f"game{i // 3}" for i in range(9000)]
    df = pl.DataFrame({"game_id": ids}).with_columns(split_expr(cfg))
    assert df.group_by("game_id").agg(pl.col("split").n_unique())["split"].max() == 1
    share = dict(df["split"].value_counts(normalize=True).iter_rows())
    assert share["test"] == pytest.approx(0.15, abs=0.02)
    assert share["valid"] == pytest.approx(0.15, abs=0.02)
    # Adding games must not move existing ones.
    assert df.head(30).equals(pl.DataFrame({"game_id": ids[:30]}).with_columns(split_expr(cfg)))
