from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from zeitnot.config import REPO_ROOT, M2Config, PipelineConfig  # noqa: E402
from zeitnot.models.dataset import FEATURES  # noqa: E402
from zeitnot.models.m2 import (  # noqa: E402
    FREE_INPUTS,
    M2,
    ORDERED_INPUTS,
    Scaler,
    SearchNet,
    family_cdf,
    family_quantile,
    fit,
    log_likelihood,
    monotonicity_violations,
)


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")


def truth(ease: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share who would ever find a move, and their median search time."""
    return 0.4 + 0.55 * ease, np.exp(2.6 - 1.4 * ease)


def simulate(n: int, seed: int, *, all_find: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    data = {f: rng.random(n) for f in FEATURES}
    data["mover_elo"] = rng.uniform(600, 2600, n)
    data["own_clk_before_s"] = rng.uniform(10, 600, n)
    data["base_s"] = rng.choice([180.0, 300.0, 600.0], n)
    p, median = truth(data["human_p_acceptable"])
    s = np.where(
        (rng.random(n) < p) | all_find, 0.5 + median * np.exp(rng.normal(0, 0.8, n)), np.inf
    )
    d = 0.5 + 8 * np.exp(rng.normal(0, 0.8, n))  # when patience runs out
    data["y"] = s <= d
    data["time_spent_s"] = np.maximum(1, np.round(np.minimum(s, d)))
    return pl.DataFrame(data)


@pytest.fixture(scope="module")
def cure_cfg(cfg: PipelineConfig) -> M2Config:
    small = {"cure": True, "hidden": 32, "max_epochs": 25, "learning_rate": 0.004}
    return cfg.m2.model_copy(update=small)


@pytest.fixture(scope="module")
def model(cure_cfg: M2Config) -> M2:
    # The share who never find a move is hard to pin down, hence the large sample.
    return fit(simulate(100_000, 10), simulate(25_000, 50), cure_cfg, seed=0)[0]


@pytest.mark.parametrize("family", ["lognormal", "loglogistic", "weibull"])
def test_families(family: str) -> None:
    z = torch.linspace(-3, 1.2, 9, dtype=torch.float64)
    q = family_cdf(z, family)
    assert (q.diff() > 0).all()
    assert [family_quantile(x, family) for x in q.tolist()] == pytest.approx(z.tolist())


def test_likelihood_adds_up_to_one() -> None:
    """Without failures, the finds at every second plus "never" cover all cases."""
    t = torch.arange(1, 20_000, dtype=torch.float64)
    n = torch.ones_like(t)
    args = (0.4 * n, 1.5 * n, 0.9 * n, t)
    finds = log_likelihood(*args, torch.ones_like(t, dtype=torch.bool), "lognormal").exp()
    assert finds.sum().item() == pytest.approx(torch.sigmoid(torch.tensor(0.4)).item(), abs=1e-4)
    failures = log_likelihood(*args, torch.zeros_like(t, dtype=torch.bool), "lognormal").exp()
    assert failures[-1].item() == pytest.approx(1 - finds.sum().item(), abs=1e-4)


def test_recovers_the_true_search_times(model: M2) -> None:
    """The point of the model: right answers although impatient players hide long searches."""
    test = simulate(6_000, 2)
    ease = test["human_p_acceptable"].to_numpy()
    p, median = truth(ease)
    predicted_p = model.parameters(test)[0]
    predicted = model.quantile(test, 0.5) - 0.5
    for part in (ease < 0.3, ease > 0.7):
        assert predicted_p[part].mean() == pytest.approx(p[part].mean(), abs=0.07)
        assert np.median(predicted[part]) == pytest.approx(np.median(median[part]), rel=0.15)
    times = np.array([5.0, 10.0, 20.0])
    z = torch.from_numpy((np.log(times - 0.5) - np.log(median)[:, None]) / 0.8)
    true_curve = p[:, None] * family_cdf(z, "lognormal").numpy()
    for part in (ease < 0.3, ease > 0.7):
        found = model.find_curve(test, times)[part].mean(axis=0)
        assert found == pytest.approx(true_curve[part].mean(axis=0), abs=0.03)
    # Looking at successes only would call the hard positions much quicker than they are.
    hard = test.filter(pl.Series(ease < 0.3) & pl.col("y"))
    assert hard["time_spent_s"].median() < 0.75 * np.median(median[ease < 0.3])


def test_without_cure_part(cure_cfg: M2Config, tmp_path: Path) -> None:
    m2 = cure_cfg.model_copy(update={"cure": False})
    m = fit(simulate(16_000, 0, all_find=True), simulate(4_000, 1, all_find=True), m2, seed=0)[0]
    test = simulate(4_000, 2)
    p, mu, _ = m.parameters(test)
    assert (p == 1).all()
    _, median = truth(test["human_p_acceptable"].to_numpy())
    assert np.median(np.exp(mu) / median) == pytest.approx(1, abs=0.15)
    b = m.quantile(test[:5], 0.3)  # with p = 1 this is the time for 30% of all players
    assert np.diag(m.find_curve(test[:5], b)) == pytest.approx(0.3)
    m.save(tmp_path, m2)
    assert M2.load(tmp_path).quantile(test[:5], 0.3) == pytest.approx(b)


@pytest.mark.parametrize("cure", [True, False])
@pytest.mark.parametrize("seed", range(3))
def test_untrained_networks_are_already_monotone(
    cfg: PipelineConfig, seed: int, cure: bool
) -> None:
    torch.manual_seed(seed)
    rows = simulate(2_000, 3)
    m2 = cfg.m2.model_copy(update={"cure": cure})
    free, ordered = Scaler.fit(rows, FREE_INPUTS), Scaler.fit(rows, ORDERED_INPUTS)
    m = M2(SearchNet(2 * len(FREE_INPUTS), m2), free, ordered, "lognormal")
    for q in (0.3, 0.5):
        assert set(monotonicity_violations(m, rows, q).values()) == {0}


def test_trained_model_is_monotone(model: M2) -> None:
    assert set(monotonicity_violations(model, simulate(2_000, 4), 0.5).values()) == {0}


def test_find_curve_and_quantile_agree(model: M2) -> None:
    rows = simulate(5, 5)
    p, b = model.parameters(rows)[0], model.quantile(rows, 0.3)
    curve = model.find_curve(rows, b)
    assert np.diag(curve) == pytest.approx(0.3 * p, abs=1e-6)


def test_missing_values_and_reload(model: M2, cure_cfg: M2Config, tmp_path: Path) -> None:
    rows = simulate(20, 6).with_columns(pl.lit(None, dtype=pl.Float64).alias("gap_1_2"))
    before = model.quantile(rows, 0.5)
    assert np.isfinite(before).all()
    model.save(tmp_path, cure_cfg)
    assert M2.load(tmp_path).quantile(rows, 0.5) == pytest.approx(before)
