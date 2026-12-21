from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyro")

from zeitnot.config import REPO_ROOT, PipelineConfig  # noqa: E402
from zeitnot.models.m2 import Scaler  # noqa: E402
from zeitnot.models.m3 import (  # noqa: E402
    M3,
    OTHER,
    SLOWING,
    Data,
    _log_interval,
    infer,
    item_features,
    log_likelihood,
    nodes,
    player_rows,
    with_reference,
)

TRUE = {
    "diff_0": -0.5, "diff_w": [0.8, 0.0, -0.4], "disc_0": 0.1, "disc_w": [0.0, 0.2, 0.0],
    "demand_0": 1.6, "demand_w": [0.3, -0.2, 0.0], "sigma_0": -0.3, "sigma_w": [0.0, 0.0, 0.1],
    "ability_ctx": [0.1] * 3 + [0.0] * len(OTHER), "speed_rating": [0.2, 0.0],
    "slowdown": [0.1, 0.05, 0.3], "speed_ctx": [0.1] + [0.0] * (len(OTHER) - 1),
    "sd_ability": 0.8, "sd_speed": 0.4, "rho": -0.5, "link": -0.4,
    "sd_difficulty": 0.6, "sd_demand": 0.3,
}  # fmt: skip


def params() -> dict[str, "torch.Tensor"]:
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in TRUE.items()}


def simulate(players: int, per_player: int, seed: int) -> Data:
    """Decisions from the model itself, written out independently of its code."""
    rng = np.random.default_rng(seed)
    n = players * per_player
    x, slow, other = (rng.normal(size=(n, k)) for k in (3, len(SLOWING), len(OTHER)))
    who = np.repeat(np.arange(players), per_player)
    rating, rapid = rng.normal(0, 1.2, players)[who], rng.random(players)[who] < 0.5
    cov = [[0.64, -0.5 * 0.8 * 0.4], [-0.5 * 0.8 * 0.4, 0.16]]
    u, v = rng.multivariate_normal([0, 0], cov, players)[who].T
    speed = np.where(rapid, 0.0, 0.2) * rating - slow @ [0.1, 0.05, 0.3] - 0.1 * other[:, 0] + v
    mean = 1.6 + 0.3 * x[:, 0] - 0.2 * x[:, 1] - speed
    z = rng.normal(size=n)
    sigma = np.sqrt(np.exp(2 * (-0.3 + 0.1 * x[:, 2])) + 0.3**2)
    t = 0.5 + np.exp(mean + z * sigma)
    ability = rating + 0.1 * slow.sum(axis=1) + u
    difficulty = -0.5 + 0.8 * x[:, 0] - 0.4 * x[:, 2] + rng.normal(0, 0.6, n)
    logit = np.exp(0.1 + 0.2 * x[:, 1]) * (ability - difficulty) - 0.4 * z
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    t = np.maximum(1.0, np.round(t))
    fields = (x, slow, other, rating, rapid, t, y, player_rows(who))
    return Data(*(torch.tensor(f) for f in fields))


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")


def test_player_table() -> None:
    assert player_rows(np.array([7, 3, 7, 9])).tolist() == [[0, 2, -1], [1, -1, -1], [3, -1, -1]]


def test_batches_keep_a_players_decisions_together() -> None:
    d = simulate(50, 2, 0)
    b = d.batch(torch.tensor([4, 4, 9]))
    assert b.t.tolist() == d.t[[8, 9, 8, 9, 18, 19]].tolist()
    assert b.players.tolist() == [[0, 1, -1], [2, 3, -1], [4, 5, -1]]
    grid = nodes(5)
    full = log_likelihood(params(), d, grid)
    assert log_likelihood(params(), b, grid) == pytest.approx(full[[4, 4, 9]])


def test_log_interval_in_the_far_tails() -> None:
    x = torch.tensor([-9.0, 0.0, 9.0], dtype=torch.float64)
    p = _log_interval(x, x + 0.5)
    assert p[0].item() == pytest.approx(_log_interval(-x - 0.5, -x)[0].item())
    assert p[2].item() == pytest.approx(-43.65, abs=0.1)  # log of the upper tail beyond 9


def test_likelihood_against_brute_force() -> None:
    """Quadrature agrees with averaging over many simulated players."""
    d = simulate(4, 3, 1)
    p = params()
    draws = 400_000
    z = torch.randn(2, draws, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    sampled = (z[0], z[1], torch.full((draws,), -np.log(draws), dtype=torch.float64))
    assert log_likelihood(p, d, nodes(9)) == pytest.approx(log_likelihood(p, d, sampled), abs=0.02)


def test_recovers_known_parameters(cfg: PipelineConfig) -> None:
    small = {"steps": 700, "batch_players": 1000, "posterior_samples": 200}
    samples, _ = infer(simulate(6000, 3, 2), cfg.m3.model_copy(update=small), seed=0)
    for name in ("diff_0", "diff_w", "demand_0", "demand_w", "speed_rating",
                 "slowdown", "sd_speed"):  # fmt: skip
        assert samples[name].mean(dim=0).numpy() == pytest.approx(np.array(TRUE[name]), abs=0.06)
    # Only the total spread of a single decision is pinned down, not its two parts.
    total = (torch.exp(2 * samples["sigma_0"]) + samples["sd_demand"] ** 2).sqrt()
    assert total.mean().item() == pytest.approx(np.sqrt(np.exp(-0.6) + 0.09), abs=0.04)
    disc = torch.exp(samples["disc_0"])
    slope = disc / (1 + np.pi / 8 * (disc * samples["sd_difficulty"]) ** 2).sqrt()
    true_slope = np.exp(0.1) / np.sqrt(1 + np.pi / 8 * (np.exp(0.1) * 0.6) ** 2)
    assert slope.mean().item() == pytest.approx(true_slope, abs=0.08)
    # The unexplained difficulty dilutes the link as well.
    true_link = -0.4 * true_slope / np.exp(0.1)
    assert samples["link"].mean().item() == pytest.approx(true_link, abs=0.06)
    assert samples["sd_ability"].mean().item() == pytest.approx(0.8, abs=0.1)
    assert samples["rho"].mean().item() == pytest.approx(-0.5, abs=0.1)


def rows(cfg: PipelineConfig, n: int) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    names = [*item_features(cfg), *SLOWING, *OTHER]
    return pl.DataFrame({c: rng.random(n) for c in names}).with_columns(
        pl.Series("game_id", [f"g{i // 2}" for i in range(n)]),
        pl.Series("ply", [20 + 2 * (i % 2) for i in range(n)]),
        pl.lit("rapid").alias("tc_class"),
        pl.Series("mover_elo", rng.integers(800, 2400, n)),
        pl.Series("time_spent_s", rng.integers(1, 60, n)),
        pl.Series("y", rng.random(n) < 0.6),
        pl.when(pl.int_range(n) % 5 > 0).then(pl.col("gap_1_2")).alias("gap_1_2"),
    )


def test_model_on_table_rows(cfg: PipelineConfig, tmp_path: Path) -> None:
    table = rows(cfg, 200)
    names = item_features(cfg)
    scalers = {k: Scaler.fit(table, v)
               for k, v in (("items", names), ("slowing", SLOWING), ("other", OTHER))}  # fmt: skip
    k = len(names) + 1
    p = params() | {f"{n}_w": torch.zeros(k, dtype=torch.float64)
                    for n in ("diff", "disc", "demand", "sigma")}  # fmt: skip
    p["diff_w"][0] = 0.5
    m = M3({n: v[None] for n, v in p.items()}, scalers, [names.index("gap_1_2")])
    assert m.item_names[-1] == "gap_1_2 missing"
    d = m.data(table)
    assert (d.players[:, :2] >= 0).all() and len(d.players) == 100
    success, cdf = m.predict(table, [1.5, 5.5, 60.5])
    stronger = table.with_columns(pl.col("mover_elo") + 400)
    assert (m.predict(stronger, [1.5])[0] > success).all()
    assert (np.diff(cdf, axis=1) > 0).all()
    assert m.difficulty(stronger) == pytest.approx(m.difficulty(table))
    m.save(tmp_path)
    assert M3.load(tmp_path).predict(table, [1.5])[0] == pytest.approx(success)


def test_reference_features_become_log_odds() -> None:
    table = pl.DataFrame({"game_id": ["a"], "ply": [20]})
    ref = table.with_columns(human_p_best_1100=0.5, human_entropy_1100=1.2)
    out = with_reference(table, ref)
    assert out["human_p_best_1100"][0] == pytest.approx(0)
    assert out["human_entropy_1100"][0] == 1.2
    with pytest.raises(ValueError, match="without human-move features"):
        with_reference(table, ref.with_columns(ply=pl.lit(22, dtype=pl.Int64)))


def test_no_player_differences_are_invented(cfg: PipelineConfig) -> None:
    """Positions vary beyond their features, players do not: do not blame the players."""
    d = simulate(12_000, 1, 3)
    # Every "player" has one decision here except for pairs made of unrelated decisions.
    d.players = torch.arange(12_000).reshape(-1, 2)
    d.players = torch.cat([d.players, torch.full((6000, 1), -1)], dim=1)
    small = {"steps": 700, "batch_players": 1500, "posterior_samples": 200}
    samples, _ = infer(d, cfg.m3.model_copy(update=small), seed=0)
    assert samples["sd_ability"].mean().item() < 0.35
    assert samples["sd_speed"].mean().item() < 0.12
