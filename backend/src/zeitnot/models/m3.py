"""M3: a speed-accuracy item response model (after van der Linden, 2007).

Every position (item) has a difficulty and a time demand, every player an ability and a
speed:

    log(T - 0.5)       ~ Normal(demand - speed, sigma)
    P(acceptable move) = sigmoid(a * (ability - difficulty) + link * z)

where z is how much longer than expected, in units of sigma, the player took. The classic
model has no such link. Here it is needed: a position that is harder than its features
suggest makes players both slower and less successful, and without the link that shows up
as spurious differences between players.

Ability is measured in rating units: (rating - 1500) / 400 + context effects + u. So a
difficulty is itself a rating, the one at which half of the players find a move in an
average context. T is known to the second, so its likelihood is that of an interval.

Positions appear once, so difficulty, demand, a (discrimination) and sigma are regressed
on features of the position ("explanatory" item response model). These features must not
depend on who is playing; the human-move features are therefore taken at fixed ratings.
What the features miss is a random deviation of each position's difficulty and demand.
Without it, a player's deviation (below) would absorb it: for the many players with a
single decision the two look the same, and only repeated players tell them apart.

u and v are what is special about a player's ability and speed in a game, given the
rating. They are correlated and are identified only by players with several decisions from
the same game, which also share the circumstances of that game. They are averaged out by
Gauss-Hermite quadrature instead of being sampled, because a variational approximation of
thousands of barely observed effects would misjudge their spread.

The remaining parameters are fitted by stochastic variational inference with a multivariate
normal posterior. The report compares the estimated player differences with how alike two
decisions of the same player are. The model describes the time players take, not the time
needed to find a move, so it is not a source of budgets.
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

import numpy as np
import polars as pl
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoMultivariateNormal
from pyro.infer.autoguide.initialization import init_to_value

from zeitnot.config import M3Config, PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json
from zeitnot.models.dataset import CONTEXT_FEATURES, POSITION_FEATURES, TRAINING_FILES, load_splits
from zeitnot.models.m1 import M1, success_metrics, time_metrics
from zeitnot.models.m2 import START_S, Scaler
from zeitnot.models.m2b import M2b, group_cells
from zeitnot.models.registry import code_state, record
from zeitnot.positions.human_moves import RATING_FEATURES

log = logging.getLogger(__name__)

MID_RATING, RATING_UNIT = 1500, 400
SLOWING = ["base_s", "increment_s", "own_clk_before_s"]  # more of it can only slow players down
CONTEXT = [c for c in CONTEXT_FEATURES if c not in ("mover_elo", "best_takes_last_moved")]
OTHER = [c for c in CONTEXT if c not in SLOWING]
MAX_DECISIONS = 3  # per player and game, set by the sampling


@dataclass
class Data:
    """Tensors with one row per decision, and the decisions of each player in a game."""

    items: torch.Tensor  # [n, n_items]
    slowing: torch.Tensor  # [n, len(SLOWING)]
    other: torch.Tensor  # [n, len(OTHER)]
    rating: torch.Tensor  # [n]
    rapid: torch.Tensor  # [n]
    t: torch.Tensor
    y: torch.Tensor
    players: torch.Tensor  # [players, MAX_DECISIONS] row numbers, -1 = none

    def batch(self, players: torch.Tensor) -> Data:
        """Rows of the chosen players only, renumbered."""
        rows = self.players[players]
        used = rows >= 0
        number = torch.full_like(rows, -1)
        number[used] = torch.arange(int(used.sum()), device=rows.device)
        pick = rows[used]
        fields = (self.items, self.slowing, self.other, self.rating, self.rapid, self.t, self.y)
        return Data(*(f[pick] for f in fields), number)


def player_rows(player: np.ndarray) -> np.ndarray:
    """Row numbers per player as a padded table; players in order of first appearance."""
    _, first, inverse = np.unique(player, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))[inverse]
    order = np.argsort(rank, kind="stable")
    counts = np.bincount(rank)
    out = np.full((len(counts), max(MAX_DECISIONS, counts.max())), -1)
    slot = np.arange(len(player)) - np.repeat(np.cumsum(counts) - counts, counts)
    out[rank[order], slot] = order
    return out


def nodes(n: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    """Two independent standard normals as a weighted grid: (z1, z2, log weight)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    z1, z2 = np.meshgrid(x, x, indexing="ij")
    logw = np.log(np.outer(w, w))
    return tuple(torch.tensor(a.ravel(), device=device) for a in (z1, z2, logw))


def _log_interval(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """log(Phi(hi) - Phi(lo)), computed in the tail where it is accurate."""
    flip = lo > 0
    a, b = torch.where(flip, -hi, lo), torch.where(flip, -lo, hi)
    # erfc instead of torch.special.ndtr, which is 0 in the far tail.
    tail = torch.erfc(-b / math.sqrt(2)) - torch.erfc(-a / math.sqrt(2))
    return (tail / 2).clamp(min=1e-300).log()


def _dilution(slope: torch.Tensor) -> torch.Tensor:
    """E[sigmoid(x + slope e)] ~ sigmoid(x / _dilution(slope)) for a standard normal e."""
    return torch.sqrt(1 + math.pi / 8 * slope**2)


def _log_time(t: torch.Tensor) -> torch.Tensor:
    return (t - START_S).clamp(min=1e-9).log()


def predictors(p: dict[str, torch.Tensor], d: Data) -> dict[str, torch.Tensor]:
    """Per decision: logit of success and mean and spread of log time for an average player
    (u = v = 0), and the discrimination; all averaged over the unexplained deviations of the
    position (``link`` is defined after this averaging).
    """
    disc = torch.exp(p["disc_0"] + d.items @ p["disc_w"])
    disc = disc / _dilution(disc * p["sd_difficulty"])
    difficulty = p["diff_0"] + d.items @ p["diff_w"]
    ability = d.rating + torch.cat([d.slowing, d.other], 1) @ p["ability_ctx"]
    slope = torch.where(d.rapid, p["speed_rating"][1], p["speed_rating"][0])
    speed = slope * d.rating - d.slowing @ p["slowdown"] - d.other @ p["speed_ctx"]
    return {
        "logit": disc * (ability - difficulty),
        "disc": disc,
        "difficulty": difficulty,
        "log_time": p["demand_0"] + d.items @ p["demand_w"] - speed,
        "sigma": torch.sqrt(
            torch.exp(2 * (p["sigma_0"] + d.items @ p["sigma_w"])) + p["sd_demand"] ** 2
        ),
    }


def _effects(
    p: dict[str, torch.Tensor], grid: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    z1, z2, _ = grid
    rho = p["rho"]
    return p["sd_ability"] * z1, p["sd_speed"] * (rho * z1 + torch.sqrt(1 - rho**2) * z2)


def log_likelihood(
    p: dict[str, torch.Tensor], d: Data, grid: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Per player, averaged over the possible ability and speed deviations."""
    m = predictors(p, d)
    u, v = _effects(p, grid)
    logit = m["logit"][:, None] + m["disc"][:, None] * u
    mean, sigma = m["log_time"][:, None] - v, m["sigma"][:, None]
    logit = logit + p["link"] * (_log_time(d.t)[:, None] - mean) / sigma
    success = torch.nn.functional.logsigmoid(torch.where(d.y[:, None], logit, -logit))
    lo = (_log_time(d.t - 0.5)[:, None] - mean) / sigma
    hi = (_log_time(d.t + 0.5)[:, None] - mean) / sigma
    rows = success + _log_interval(lo, hi)
    padded = torch.cat([rows, torch.zeros_like(rows[:1])])  # row -1 = no decision
    return torch.logsumexp(padded[d.players].sum(dim=1) + grid[2], dim=1)


def with_spreads(p: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Split the variance beyond rating and features between players and positions.

    Single decisions determine the total and repeated players the share, so these are the
    parameters to fit; two separate spreads would be strongly correlated.
    """
    return p | {
        "sd_ability": p["spread_logit"] * p["share_logit"].sqrt(),
        "sd_difficulty": p["spread_logit"] * (1 - p["share_logit"]).sqrt(),
        "sd_speed": p["spread_time"] * p["share_time"].sqrt(),
        "sd_demand": p["spread_time"] * (1 - p["share_time"]).sqrt(),
    }


def model(d: Data, grid: tuple[torch.Tensor, ...], scale: float = 1.0) -> None:
    k, device = d.items.shape[1], d.items.device

    def normal(name: str, sd: float, *shape: int, mean: float = 0.0) -> torch.Tensor:
        loc = torch.full(shape, mean, dtype=torch.float64, device=device)
        return pyro.sample(name, dist.Normal(loc, sd).to_event(len(shape)))

    def positive(name: str, sd: float, *shape: int) -> torch.Tensor:
        s = torch.full(shape, sd, dtype=torch.float64, device=device)
        return pyro.sample(name, dist.HalfNormal(s).to_event(len(shape)))

    one = torch.ones((), dtype=torch.float64, device=device)
    p = {
        "diff_0": normal("diff_0", 2.0), "diff_w": normal("diff_w", 0.5, k),
        "disc_0": normal("disc_0", 1.0), "disc_w": normal("disc_w", 0.2, k),
        "demand_0": normal("demand_0", 2.0), "demand_w": normal("demand_w", 0.5, k),
        "sigma_0": normal("sigma_0", 1.0), "sigma_w": normal("sigma_w", 0.2, k),
        "ability_ctx": normal("ability_ctx", 0.5, len(SLOWING) + len(OTHER)),
        "speed_rating": normal("speed_rating", 0.5, 2),
        "slowdown": positive("slowdown", 0.5, len(SLOWING)),
        "speed_ctx": normal("speed_ctx", 0.5, len(OTHER)),
        "link": normal("link", 0.5),
        "spread_logit": positive("spread_logit", 1.0),
        "spread_time": positive("spread_time", 0.5),
        "share_logit": pyro.sample("share_logit", dist.Uniform(0 * one, one)),
        "share_time": pyro.sample("share_time", dist.Uniform(0 * one, one)),
        "rho": pyro.sample("rho", dist.Uniform(-one, one)),
    }  # fmt: skip
    pyro.factor("data", scale * log_likelihood(with_spreads(p), d, grid).sum())


def infer(d: Data, cfg: M3Config, *, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Posterior samples of every parameter (first dimension) and a training summary."""
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    device = d.items.device
    grid = nodes(cfg.quadrature, device)
    k = d.items.shape[1]

    def full(value: float, *shape: int) -> torch.Tensor:
        return torch.full(shape, value, dtype=torch.float64, device=device)

    start = {
        "diff_0": full(0), "diff_w": full(0, k), "disc_0": full(0), "disc_w": full(0, k),
        "demand_0": full(1.5), "demand_w": full(0, k), "sigma_0": full(0), "sigma_w": full(0, k),
        "ability_ctx": full(0, len(CONTEXT)), "speed_rating": full(0, 2),
        "slowdown": full(0.1, len(SLOWING)), "speed_ctx": full(0, len(OTHER)),
        "link": full(0), "rho": full(0),
        "spread_logit": full(0.7), "spread_time": full(0.4),
        "share_logit": full(0.3), "share_time": full(0.3),
    }  # fmt: skip
    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_value(values=start), init_scale=0.01)
    optimizer = pyro.optim.ClippedAdam(
        {"lr": cfg.learning_rate, "lrd": 0.01 ** (1 / cfg.steps), "clip_norm": 10.0}
    )
    svi = SVI(model, guide, optimizer, Trace_ELBO())
    n = len(d.players)
    size = min(cfg.batch_players, n)
    losses = []
    for _ in range(cfg.steps):
        batch = d.batch(torch.randint(n, (size,), device=device))
        losses.append(svi.step(batch, grid, n / size) / len(d.t))
    with torch.no_grad():
        draws = [guide(d.batch(torch.arange(1, device=device)), grid)
                 for _ in range(cfg.posterior_samples)]  # fmt: skip
    samples = with_spreads({k: torch.stack([s[k] for s in draws]).cpu() for k in start})
    tenth = max(1, cfg.steps // 10)
    history = [
        round(float(np.mean(losses[i : i + tenth])), 4) for i in range(0, len(losses), tenth)
    ]
    return samples, {"loss_per_decision": history}


class M3:
    def __init__(self, samples: dict[str, torch.Tensor], scalers: dict[str, Scaler],
                 flagged: list[int]) -> None:  # fmt: skip
        self.samples, self.scalers, self.flagged = samples, scalers, flagged
        self.mean = {k: v.mean(dim=0) for k, v in samples.items()}

    def data(self, rows: pl.DataFrame, device: str = "cpu") -> Data:
        items = self.scalers["items"](rows, flags=True).double()
        n = items.shape[1] // 2
        x = {k: self.scalers[k](rows, flags=False).double() for k in ("slowing", "other")}
        player = rows.select(pl.struct("game_id", pl.col("ply") % 2).rank("dense")).to_series()
        out = Data(
            torch.cat([items[:, :n], items[:, n:][:, self.flagged]], dim=1),
            x["slowing"],
            x["other"],
            torch.tensor((rows["mover_elo"].to_numpy() - MID_RATING) / RATING_UNIT),
            torch.tensor((rows["tc_class"] == "rapid").to_numpy()),
            torch.tensor(rows["time_spent_s"].to_numpy().astype(float)),
            torch.tensor(rows["y"].to_numpy()),
            torch.tensor(player_rows(player.to_numpy())),
        )
        return Data(*(f.to(device) for f in vars(out).values()))

    @property
    def item_names(self) -> list[str]:
        names = self.scalers["items"].names
        return [*names, *(f"{names[i]} missing" for i in self.flagged)]

    def difficulty(self, rows: pl.DataFrame) -> np.ndarray:
        """Rating at which half of the players find an acceptable move (average context)."""
        return (
            MID_RATING + RATING_UNIT * predictors(self.mean, self.data(rows))["difficulty"]
        ).numpy()

    def predict(self, rows: pl.DataFrame, times: list[float]) -> tuple[np.ndarray, np.ndarray]:
        """P(acceptable move) and P(moved by t), averaged over players of that rating."""
        m = predictors(self.mean, self.data(rows))
        z, _, logw = nodes(9)
        # Ability and the time residual (through the link) both spread the logit.
        sd = torch.sqrt((m["disc"] * self.mean["sd_ability"]) ** 2 + self.mean["link"] ** 2)
        p = torch.sigmoid(m["logit"][:, None] + sd[:, None] * z) @ logw.exp()
        spread = torch.sqrt(m["sigma"] ** 2 + self.mean["sd_speed"] ** 2)
        log_t = _log_time(torch.tensor(times, dtype=torch.float64))
        cdf = torch.special.ndtr((log_t - m["log_time"][:, None]) / spread[:, None])
        return p.numpy(), cdf.numpy()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "posterior.npz", **{k: v.numpy() for k, v in self.samples.items()}
        )
        scalers = {k: vars(s) for k, s in self.scalers.items()}
        write_atomic_json(folder / "model.json", {"scalers": scalers, "flagged": self.flagged})

    @classmethod
    def load(cls, folder: Path) -> M3:
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        with np.load(folder / "posterior.npz") as f:
            samples = {k: torch.tensor(f[k]) for k in f.files}
        return cls(samples, {k: Scaler(**s) for k, s in meta["scalers"].items()}, meta["flagged"])


def with_reference(rows: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """Add the human-move features at fixed ratings; probabilities become log-odds."""
    p = pl.col("^human_p_.*$").clip(1e-3, 1 - 1e-3)
    odds = reference.with_columns((p / (1 - p)).log())
    out = rows.join(odds, on=["game_id", "ply"], how="left", maintain_order="left")
    if out[odds.columns[-1]].null_count():
        raise ValueError("decisions without human-move features at the reference ratings")
    return out


def item_features(cfg: PipelineConfig) -> list[str]:
    fixed = [f"{f}_{r}" for r in cfg.human_moves.reference_ratings for f in RATING_FEATURES]
    return [*POSITION_FEATURES, "best_takes_last_moved", *fixed]


def fit(
    train: pl.DataFrame, cfg: PipelineConfig, *, device: str = "cpu"
) -> tuple[M3, dict[str, Any]]:
    names = item_features(cfg)
    scalers = {k: Scaler.fit(train, v)
               for k, v in (("items", names), ("slowing", SLOWING), ("other", OTHER))}  # fmt: skip
    flagged = [i for i, n in enumerate(names) if train[n].null_count()]
    m = M3({}, scalers, flagged)
    m.samples, info = infer(m.data(train, device), cfg.m3, seed=cfg.seed)
    return M3(m.samples, scalers, flagged), info


# --- evaluation --------------------------------------------------------------


def _interval(x: torch.Tensor, digits: int = 3) -> list[float]:
    """Posterior mean and central 95% interval."""
    q = torch.quantile(x.double(), torch.tensor([0.025, 0.975], dtype=torch.float64))
    return [round(float(v), digits) for v in (x.mean(), *q)]


def structure(m: M3) -> dict[str, Any]:
    """The parameters with a direct meaning."""
    s = m.samples
    out = {
        "ability spread at equal rating (rating points)": _interval(
            RATING_UNIT * s["sd_ability"], 0
        ),
        "speed spread at equal rating (log time)": _interval(s["sd_speed"]),
        "share of unexplained difficulty/ability due to players": _interval(s["share_logit"]),
        "correlation of ability and speed": _interval(s["rho"]),
        "unexplained spread of difficulty (rating points)": _interval(
            RATING_UNIT * s["sd_difficulty"], 0
        ),
        "link: log-odds of success per sd of extra time": _interval(s["link"]),
        "speed gain per 400 points, blitz (log time)": _interval(s["speed_rating"][:, 0]),
        "speed gain per 400 points, rapid (log time)": _interval(s["speed_rating"][:, 1]),
    }
    for i, n in enumerate(SLOWING):
        out[f"slowdown per sd of log {n} (log time)"] = _interval(s["slowdown"][:, i])
    return out


def strongest(m: M3, parameter: str, scale: float = 1.0, n: int = 8) -> list[dict[str, Any]]:
    """Largest coefficients, per standard deviation of the feature."""
    w = m.samples[parameter] * scale
    top = torch.argsort(-w.mean(dim=0).abs())[:n].tolist()
    digits = 0 if scale > 1 else 3
    return [{"feature": m.item_names[i], "effect": _interval(w[:, i], digits)} for i in top]


def success_given_time(m: M3, rows: pl.DataFrame) -> np.ndarray:
    """P(acceptable move) once the time taken is known too."""
    d = m.data(rows)
    q, grid = predictors(m.mean, d), nodes(9)
    u, v = _effects(m.mean, grid)
    z = (_log_time(d.t)[:, None] - q["log_time"][:, None] + v) / q["sigma"][:, None]
    weight = torch.softmax(grid[2] - z**2 / 2, dim=1)
    logit = q["logit"][:, None] + q["disc"][:, None] * u + m.mean["link"] * z
    return (torch.sigmoid(logit) * weight).sum(dim=1).numpy()


def dependence(m: M3, rows: pl.DataFrame) -> dict[str, float]:
    """Success minus prediction for players much slower / faster than expected: with the
    prediction ignoring the time taken, and with it."""
    d = m.data(rows)
    q = predictors(m.mean, d)
    z = ((_log_time(d.t) - q["log_time"]) / q["sigma"]).numpy()
    y = d.y.numpy().astype(float)
    out = {}
    for name, p in (("ignoring time", m.predict(rows, [1.0])[0]),
                    ("given time", success_given_time(m, rows))):  # fmt: skip
        for part, pick in (("slowest quarter", z > np.quantile(z, 0.75)),
                           ("fastest quarter", z < np.quantile(z, 0.25))):  # fmt: skip
            out[f"{name}, {part}"] = round(float((y - p)[pick].mean()), 3)
    return out


def player_check(m: M3, rows: pl.DataFrame) -> dict[str, list[float]]:
    """Covariance of the residuals of two decisions by the same player in a game: observed,
    its standard error, and what the estimated player differences imply. Only pairs carry
    this information, so it is a check on parameters that could also be absorbing misfit."""
    d = m.data(rows)
    pairs = torch.cat([d.players[:, [0, 1]], d.players[:, [0, 2]], d.players[:, [1, 2]]])
    i, j = pairs[(pairs >= 0).all(dim=1)].T
    q, grid = predictors(m.mean, d), nodes(9)
    z, _, logw = nodes(9)
    # Success probability at each ability, averaged over the time residual.
    u, _ = _effects(m.mean, grid)
    ability = u.reshape(9, 9)[:, 0]
    w = logw.exp().reshape(9, 9).sum(dim=1)
    logit = q["logit"][:, None] + q["disc"][:, None] * ability
    link = m.mean["link"] * z.reshape(9, 9)[:, 0]
    at = (torch.sigmoid(logit[:, :, None] + link) * w).sum(dim=2)
    mean = at @ w
    y = d.y.double() - mean
    log_t = _log_time(d.t) - q["log_time"]
    out = {}
    for name, products, implied in (
        ("success", y[i] * y[j], ((at[i] * at[j]) @ w - mean[i] * mean[j]).mean()),
        ("log time", log_t[i] * log_t[j], m.mean["sd_speed"] ** 2),
    ):
        se = products.std() / math.sqrt(len(products))
        out[name] = [round(float(x), 4) for x in (products.mean(), se, implied)]
    return out


def share_ranges(m: M3, rows: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Shares of the unexplained variance due to players that the repeated players support:
    the best value and those within 1.92 log-likelihood units of it (95%), with the other
    parameters held fixed. The variational intervals of these two are too narrow."""
    d = m.data(rows)
    d = d.batch(torch.nonzero((d.players >= 0).sum(dim=1) > 1)[:, 0])
    shares, grid = np.linspace(0.001, 0.601, 61), nodes(7)
    out = {}
    for name in ("share_logit", "share_time"):
        fits = np.array([
            log_likelihood(with_spreads(m.mean | {name: torch.tensor(x)}), d, grid).sum().item()
            for x in shares
        ])  # fmt: skip
        ok = shares[fits > fits.max() - 1.92]
        out[name] = {k: round(float(v), 3) for k, v in (
            ("best", shares[fits.argmax()]), ("low", ok.min()), ("high", ok.max()),
            ("loss_without_players", fits.max() - fits[0]))}  # fmt: skip
    return out


def by_category(m: M3, rows: pl.DataFrame) -> list[dict[str, Any]]:
    q = predictors(m.mean, m.data(rows))
    demand = (m.mean["demand_0"] + m.data(rows).items @ m.mean["demand_w"]).numpy()
    table = rows.select(pl.col("category").cast(pl.String)).with_columns(
        pl.Series("difficulty", MID_RATING + RATING_UNIT * q["difficulty"].numpy()),
        pl.Series("seconds", START_S + np.exp(demand)),
    )
    return (
        table.group_by("category")
        .agg(
            pl.len().alias("n"),
            *(pl.col("difficulty").quantile(x).round(0).alias(f"difficulty_p{round(100 * x)}")
              for x in (0.1, 0.5, 0.9)),
            pl.col("seconds").median().round(1).alias("median_time_s"),
        )
        .sort("difficulty_p50", descending=True)
        .to_dicts()
    )  # fmt: skip


def _markdown(r: dict[str, Any]) -> str:
    def value(v: list[float]) -> str:
        return f"{v[0]:g} ({v[1]:g} to {v[2]:g})"

    lines = [
        "# M3 report",
        "",
        f"- decisions: {r['train_rows']:,} (players in a game: {r['players']:,}, of which "
        f"{r['repeated_players']:,} with several); test: {r['test_rows']:,}; "
        f"fitted in {r['seconds']} s",
        f"- loss per decision over the run: {r['training']['loss_per_decision']}",
        "",
        "| success | log loss | AUC | calibration error |",
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {n} | {m['log_loss']} | {m['auc']} | {m['calibration_error']} |"
              for n, m in r["success"].items()]  # fmt: skip
    qs = [k for k in next(iter(r["time"].values())) if k.startswith("coverage")]
    lines += ["", "| time of all moves | integrated Brier | rank corr | " + " | ".join(qs) + " |",
              "|---|---:|---:|" + "---:|" * len(qs)]  # fmt: skip
    lines += [f"| {n} | {m['integrated_brier']} | {m['rank_corr']} | "
              + " | ".join(str(m[q]) for q in qs) + " |" for n, m in r["time"].items()]  # fmt: skip
    lines += ["", "| parameter | mean (95% interval) |", "|---|---|"]
    lines += [f"| {k} | {value(v)} |" for k, v in r["structure"].items()]
    for title, key in (("difficulty (rating points per sd)", "difficulty"),
                       ("time demand (log time per sd)", "demand")):  # fmt: skip
        lines += ["", f"| {title} | mean (95% interval) |", "|---|---|"]
        lines += [f"| {e['feature']} | {value(e['effect'])} |" for e in r["strongest"][key]]
    lines += ["", "| category | n | difficulty rating: 10% | median | 90% | median time s |",
              "|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    lines += [f"| {c['category']} | {c['n']:,} | {c['difficulty_p10']:.0f} | "
              f"{c['difficulty_p50']:.0f} | {c['difficulty_p90']:.0f} | {c['median_time_s']} |"
              for c in r["categories"]]  # fmt: skip
    lines += ["", "| success minus prediction | |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in r["dependence"].items()]
    lines += ["", "| two decisions of the same player: covariance of | observed | se | implied |",
              "|---|---:|---:|---:|"]  # fmt: skip
    lines += [f"| {k} | " + " | ".join(map(str, v)) + " |" for k, v in r["player_check"].items()]
    lines += ["", "| share of unexplained variance due to players | best | 95% range "
              "| log-likelihood lost without |", "|---|---:|---|---:|"]  # fmt: skip
    names = {"share_logit": "difficulty / ability", "share_time": "time demand / speed"}
    lines += [f"| {names[k]} | {v['best']} | {v['low']} to {v['high']} "
              f"| {v['loss_without_players']} |" for k, v in r["share_ranges"].items()]  # fmt: skip
    return "\n".join(lines) + "\n"


def run(folder: Path, out_dir: Path, cfg: PipelineConfig) -> dict[str, Any]:
    code = code_state()
    splits = load_splits(folder, cfg)
    reference = pl.read_parquet(folder / "human_reference_features.parquet")
    train = with_reference(splits.train_servable, reference)
    test = with_reference(splits.test, reference)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    m, training = fit(train, cfg, device=device)
    seconds = round(time.perf_counter() - t0, 1)
    log.info("fitted on %s in %s s: %s", device, seconds, json.dumps(training))
    m.save(out_dir / "m3")

    times = cfg.m1.time_grid_s
    grid = np.asarray(times)
    p, cdf = m.predict(test, times)
    y, t = test["y"].to_numpy(), test["time_spent_s"].to_numpy()
    averages = group_cells(splits.train_servable, test, grid)
    m2b = M2b.load(out_dir / "m2b").cells(test)

    def moved(cells: np.ndarray) -> np.ndarray:
        return cells.sum(axis=2).cumsum(axis=1)[:, :-1]

    per_player = train.group_by("game_id", pl.col("ply") % 2).len()["len"]
    report = {
        "train_rows": train.height,
        "players": len(per_player),
        "repeated_players": int((per_player > 1).sum()),
        "test_rows": test.height,
        "seconds": seconds,
        "training": training,
        "success": {
            "M3": success_metrics(p, y),
            "M1": success_metrics(M1.load(out_dir / "m1").p_success(test), y),
            "averages": success_metrics(averages[..., 0].sum(axis=1), y),
        },
        "time": {
            "M3": time_metrics(cdf, t, cfg),
            "M2b": time_metrics(moved(m2b), t, cfg),
            "averages": time_metrics(moved(averages), t, cfg),
        },
        "structure": structure(m),
        "strongest": {
            "difficulty": strongest(m, "diff_w", RATING_UNIT),
            "demand": strongest(m, "demand_w"),
        },
        "categories": by_category(m, test),
        "dependence": dependence(m, test),
        "player_check": player_check(m, train),
        "share_ranges": share_ranges(m, train),
        "config": {"m3": cfg.m3.model_dump(), "seed": cfg.seed},
    }
    write_atomic_json(out_dir / "m3" / "_report.json", report)
    (out_dir / "m3" / "_report.md").write_text(_markdown(report), encoding="utf-8")
    names = [*TRAINING_FILES, "human_reference_features"]
    record(
        out_dir,
        "m3",
        code=code,
        positions=folder,
        inputs=[folder / f"{f}.parquet" for f in names],
        cfg=cfg,
        metrics={k: report[k]["M3"] for k in ("success", "time")},
    )
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", type=Path, default=settings.interim_dir / "positions")
    p.add_argument("--out", type=Path, default=settings.processed_dir)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    needed = [args.positions / "human_reference_features.parquet"]
    needed += [args.out / name / "model.json" for name in ("m1", "m2b")]
    for path in needed:
        if not path.exists():
            p.error(f"{path} not found: run the earlier steps first")
    run(args.positions, args.out, cfg)
    return 0
