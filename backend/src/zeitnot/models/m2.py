"""M2: how long a player would need to find an acceptable move (neural survival model).

The player searches. S is the time at which they would find an acceptable move, infinite
if they never would; D is the time at which they decide to move anyway. We observe
T = min(S, D) and whether the move was acceptable (S <= D). So a success at T means S = T,
and a failure at T means only S > T: it is right-censored, not discarded.

    P(S <= t) = p * F((log(t - 0.5) - mu) / sigma)

- p: the share of such players who would ever find a move (the "cure" part of a mixture
  cure model). Optional, and off by default (p = 1): game data ends where players stop
  searching, so it cannot tell "never" from "much later". Fits with and without it are
  equally good, and the estimated p changes with the distribution family. The time by which
  half of all players have found a move is stable, so use the find curve at a given time,
  not p, to judge how findable a move is;
- mu, sigma: location and spread of the log search time (of those who would find one);
- 0.5 s is where time starts: moves recorded as 0 s are not in the data, so the model
  describes non-instant decisions. A recorded second T stands for [T - 0.5, T + 0.5].

p, mu and sigma are outputs of one network. More clock, a longer base time and a larger
increment can only raise p and mu; a higher rating can only raise p and lower mu. This
holds by construction: these inputs pass only through non-negative weights and increasing
functions, while all other inputs enter freely. sigma does not see them, so every quantile
of the search time follows mu. The human-move features depend on the rating as well, so the
rating rule holds only with those fixed.

The key assumption cannot be tested on this data: given the inputs, the moment a player
stops searching says nothing about how close they were to finding a move.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as nnf

from zeitnot.config import M2Config, PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json
from zeitnot.models.dataset import FEATURES, load_splits
from zeitnot.models.m1 import BAND, M1, group_cdf
from zeitnot.models.survival import kaplan_meier, metrics

log = logging.getLogger(__name__)

START_S = 0.5
TIME_INPUTS = ["base_s", "increment_s", "own_clk_before_s"]
RATING_INPUT = "mover_elo"
FREE_INPUTS = [f for f in FEATURES if f not in (*TIME_INPUTS, RATING_INPUT)]
LOG_INPUTS = {  # skewed, non-negative: used as log(1 + x)
    "base_s", "increment_s", "own_clk_before_s", "opp_clk_s", "prev_own_time_s",
    "opp_prev_time_s", "gap_1_2", "gap_1_3", "best_move_first_depth", "best_move_stable_depth",
}  # fmt: skip
ORDERED_INPUTS = [*TIME_INPUTS, RATING_INPUT]


def family_cdf(z: torch.Tensor, family: str) -> torch.Tensor:
    if family == "lognormal":
        return torch.special.ndtr(z)
    if family == "loglogistic":
        return torch.sigmoid(z)
    return -torch.expm1(-torch.exp(z.clamp(max=50)))


def family_quantile(q: float, family: str) -> float:
    if family == "lognormal":
        return float(torch.special.ndtri(torch.tensor(q, dtype=torch.float64)))
    if family == "loglogistic":
        return math.log(q / (1 - q))
    return math.log(-math.log1p(-q))


class OrderedHead(nn.Module):
    """One output, increasing in ``m`` for any values of the free features ``e``."""

    def __init__(self, n_free: int, n_ordered: int, hidden: int) -> None:
        super().__init__()
        self.free = nn.Linear(n_free, hidden)
        self.direct = nn.Linear(n_free, 1)
        self.w_in = nn.Parameter(torch.randn(n_ordered, hidden) * 0.5 - 2.0)
        self.w_out = nn.Parameter(torch.randn(hidden, 1) * 0.5 - 3.0)

    def forward(self, e: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.free(e) + m @ nnf.softplus(self.w_in))
        return (self.direct(e) + h @ nnf.softplus(self.w_out)).squeeze(1)


class SearchNet(nn.Module):
    def __init__(self, n_free: int, cfg: M2Config) -> None:
        super().__init__()
        h = cfg.hidden
        self.body = nn.Sequential(
            nn.Linear(n_free, h), nn.SiLU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, h), nn.SiLU(), nn.Dropout(cfg.dropout),
        )  # fmt: skip
        n = len(ORDERED_INPUTS)
        self.find = OrderedHead(h, n, 32) if cfg.cure else None
        self.location = OrderedHead(h, n, 32)
        self.spread = nn.Linear(h, 1)
        # Rating raises the chance to find a move but lowers the time.
        self.register_buffer("time_signs", torch.tensor([1.0] * len(TIME_INPUTS) + [-1.0]))

    def forward(self, free: torch.Tensor, ordered: torch.Tensor) -> tuple[torch.Tensor, ...]:
        e = self.body(free)
        mu = self.location(e, ordered * self.time_signs)
        p_logit = torch.full_like(mu, math.inf) if self.find is None else self.find(e, ordered)
        sigma = nnf.softplus(self.spread(e).squeeze(1)) + 0.1
        return p_logit.double(), mu.double(), sigma.double()


def _log_t(t: torch.Tensor) -> torch.Tensor:
    return torch.log((t.double() - START_S).clamp(min=1e-9))


def log_likelihood(
    p_logit: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, t: torch.Tensor,
    found: torch.Tensor, family: str,
) -> torch.Tensor:  # fmt: skip
    def cdf(x: torch.Tensor) -> torch.Tensor:
        return family_cdf((_log_t(x) - mu) / sigma, family)

    p = torch.sigmoid(p_logit)
    interval = (cdf(t + 0.5) - cdf(t - 0.5)).clamp(min=1e-12)
    not_yet = (1 - p * cdf(t)).clamp(min=1e-12)
    return torch.where(found, nnf.logsigmoid(p_logit) + interval.log(), not_yet.log())


class Scaler:
    """Log transform of skewed inputs, standardization, and flags for missing values."""

    def __init__(self, names: list[str], mean: list[float], std: list[float]) -> None:
        self.names, self.mean, self.std = names, mean, std

    @staticmethod
    def _raw(rows: pl.DataFrame, names: list[str]) -> np.ndarray:
        x = rows.select(pl.col(names).cast(pl.Float64)).to_numpy().copy()
        for i, n in enumerate(names):
            if n in LOG_INPUTS:
                x[:, i] = np.log1p(np.maximum(x[:, i], 0))
        return x

    @classmethod
    def fit(cls, rows: pl.DataFrame, names: list[str]) -> Scaler:
        x = cls._raw(rows, names)
        std = np.nanstd(x, axis=0)
        return cls(names, np.nanmean(x, axis=0).tolist(), np.where(std > 0, std, 1.0).tolist())

    def __call__(self, rows: pl.DataFrame, *, flags: bool) -> torch.Tensor:
        z = (self._raw(rows, self.names) - np.asarray(self.mean)) / np.asarray(self.std)
        missing = np.isnan(z)
        z = np.where(missing, 0.0, z)
        return torch.from_numpy((np.column_stack([z, missing]) if flags else z).astype(np.float32))


class M2:
    def __init__(self, net: SearchNet, free: Scaler, ordered: Scaler, family: str) -> None:
        self.net, self.free, self.ordered, self.family = net, free, ordered, family
        self.device = next(net.parameters()).device

    def inputs(self, rows: pl.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.free(rows, flags=True).to(self.device),
            self.ordered(rows, flags=False).to(self.device),
        )

    @torch.inference_mode()
    def parameters(self, rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(p, mu, sigma) per decision."""
        self.net.eval()
        p_logit, mu, sigma = self.net(*self.inputs(rows))
        return torch.sigmoid(p_logit).cpu().numpy(), mu.cpu().numpy(), sigma.cpu().numpy()

    def find_curve(self, rows: pl.DataFrame, times: np.ndarray) -> np.ndarray:
        """P(acceptable move found by t) at each time, one row per decision."""
        p, mu, sigma = self.parameters(rows)
        log_t = _log_t(torch.from_numpy(np.asarray(times, dtype=float))).numpy()
        z = torch.from_numpy((log_t[None, :] - mu[:, None]) / sigma[:, None])
        return p[:, None] * family_cdf(z, self.family).numpy()

    def quantile(self, rows: pl.DataFrame, q: float) -> np.ndarray:
        """Time by which a share q of the players has found a move (with a cure part: of
        those who would ever find one)."""
        _, mu, sigma = self.parameters(rows)
        return START_S + np.exp(mu + sigma * family_quantile(q, self.family))

    def save(self, folder: Path, cfg: M2Config) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")
        scalers = {k: vars(s) for k, s in (("free", self.free), ("ordered", self.ordered))}
        write_atomic_json(folder / "model.json", {"config": cfg.model_dump(), **scalers})

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> M2:
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        cfg = M2Config(**meta["config"])
        free, ordered = Scaler(**meta["free"]), Scaler(**meta["ordered"])
        net = SearchNet(2 * len(free.names), cfg)
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        return cls(net.to(device), free, ordered, cfg.family)


def fit(
    train: pl.DataFrame, valid: pl.DataFrame, cfg: M2Config, *, seed: int, device: str = "cpu",
) -> tuple[M2, dict[str, Any]]:  # fmt: skip
    torch.manual_seed(seed)
    free, ordered = Scaler.fit(train, FREE_INPUTS), Scaler.fit(train, ORDERED_INPUTS)
    model = M2(SearchNet(2 * len(FREE_INPUTS), cfg).to(device), free, ordered, cfg.family)
    net = model.net

    def tensors(rows: pl.DataFrame) -> tuple[torch.Tensor, ...]:
        t = torch.tensor(rows["time_spent_s"].to_numpy(), device=device)
        return *model.inputs(rows), t, torch.tensor(rows["y"].to_numpy(), device=device)

    data, held_out = tensors(train), tensors(valid)

    def loss(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        x, m, t, found = batch
        return -log_likelihood(*net(x, m), t, found, cfg.family).mean()

    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    best, best_epoch, state = math.inf, 0, None
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        order = torch.randperm(len(train), device=device)
        for i in range(0, len(order), cfg.batch_size):
            pick = order[i : i + cfg.batch_size]
            optimizer.zero_grad()
            loss(tuple(d[pick] for d in data)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            value = loss(held_out).item()
        history.append(round(value, 4))
        if value < best - 1e-5:
            best, best_epoch = value, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            break
    assert state is not None, "training never produced a finite validation loss"
    net.load_state_dict(state)
    return model, {"best_epoch": best_epoch, "valid_nll": round(best, 4), "history": history}


# --- evaluation --------------------------------------------------------------


def group_km(train: pl.DataFrame, rows: pl.DataFrame, grid: np.ndarray) -> np.ndarray:
    """Baseline: the Kaplan-Meier curve of the class x category x rating band."""
    keys = ["tc_class", "category", "band"]

    def banded(df: pl.DataFrame) -> pl.DataFrame:
        band = (pl.col("mover_elo") // BAND * BAND).alias("band")
        return df.with_columns(pl.col("category").cast(pl.String), band)

    def curve(g: pl.DataFrame) -> np.ndarray:
        return kaplan_meier(g["time_spent_s"].to_numpy(), g["y"].to_numpy(), grid)

    source = banded(train)
    table = {k: curve(g) for k, g in source.group_by(keys)}
    fallback = {k[0]: curve(g) for k, g in source.group_by(["tc_class"])}
    return np.stack([table.get(k, fallback[k[0]]) for k in banded(rows).select(keys).iter_rows()])


def monotonicity_violations(model: M2, rows: pl.DataFrame, q: float) -> dict[str, int]:
    changes = {
        "more_clock": pl.col("own_clk_before_s") * 2,
        "longer_base": pl.col("base_s") * 2,
        "more_increment": pl.col("increment_s") + 5,
        "higher_rating": pl.col("mover_elo") + 300,
    }
    p, b = model.parameters(rows)[0], model.quantile(rows, q)
    out = {}
    for name, change in changes.items():
        moved = rows.with_columns(change)
        longer = model.quantile(moved, q) - b
        wrong = longer > 1e-6 * b if name == "higher_rating" else longer < -1e-6 * b
        out[name] = int(wrong.sum() + (model.parameters(moved)[0] < p - 1e-6).sum())
    return out


def by_group(model: M2, test: pl.DataFrame, cfg: PipelineConfig) -> list[dict[str, Any]]:
    """Predicted vs. Kaplan-Meier find shares, and the spread of the predicted times."""
    times = np.array([4.5, 10.5, 20.5])
    curves = model.find_curve(test, times)
    b = model.quantile(test, cfg.budget.quantile)
    p = model.parameters(test)[0]
    rows = test.with_row_index("i").with_columns(
        pl.col("category").cast(pl.String), (pl.col("mover_elo") // BAND * BAND).alias("band")
    )
    out = []
    for group in ("category", "band"):
        for (tc, name), g in rows.sort("tc_class", group).group_by(
            "tc_class", group, maintain_order=True
        ):
            i = g["i"].to_numpy()
            km = kaplan_meier(g["time_spent_s"].to_numpy(), g["y"].to_numpy(), times)
            out.append({
                "tc_class": tc, "group": name, "n": len(i),
                "predicted": curves[i].mean(axis=0).round(3).tolist(),
                "kaplan_meier": km.round(3).tolist(),
                "p": round(float(p[i].mean()), 3),
                "time_p10_p50_p90": np.quantile(b[i], [0.1, 0.5, 0.9]).round(1).tolist(),
            })  # fmt: skip
    return out


def _markdown(r: dict[str, Any]) -> str:
    lines = [
        "# M2 report",
        "",
        f"- family: {r['family']}; cure part: {r['config']['m2']['cure']}; "
        f"best epoch {r['training']['best_epoch']}; "
        f"test decisions (servable positions): {r['test_rows']:,}",
        f"- monotonicity violations: {r['violations']}",
        "",
        "| find curve | log-likelihood | concordance | calibration error |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {n} | {m['log_likelihood']} | {m['concordance']} | {m['calibration_error']} |"
        for n, m in r["models"].items()
    ]
    lines += [
        "",
        'Shares are "found by 4 / 10 / 20 s"; time = median time to find '
        "a move (10th / 50th / 90th percentile over positions).",
        "",
        "| class | group | n | predicted | Kaplan-Meier | mean p | time s |",
        "|---|---|---:|---|---|---:|---|",
    ]

    def shares(v: list[float]) -> str:
        return " / ".join(f"{x:.0%}" for x in v)

    lines += [
        f"| {g['tc_class']} | {g['group']} | {g['n']:,} | {shares(g['predicted'])} | "
        f"{shares(g['kaplan_meier'])} | {g['p']:.0%} | "
        + " / ".join(str(x) for x in g["time_p10_p50_p90"]) + " |"
        for g in r["groups"]
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def run(folder: Path, out_dir: Path, cfg: PipelineConfig) -> dict[str, Any]:
    splits = load_splits(folder, cfg)
    train, valid, test = splits.train, splits.valid, splits.test
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model, training = fit(train, valid, cfg.m2, seed=cfg.seed, device=device)
    training["seconds"] = round(time.perf_counter() - t0, 1)
    log.info("fitted on %s: %s", device, json.dumps(training))
    model.save(out_dir / "m2", cfg.m2)

    grid = np.asarray(cfg.m1.time_grid_s)
    t, found = test["time_spent_s"].to_numpy(), test["y"].to_numpy()
    curves = {
        "M2": model.find_curve(test, grid),
        "averages (Kaplan-Meier by category, rating, class)": group_km(
            splits.train_servable, test, grid
        ),
        "averages, successes only": group_cdf(splits.train_servable, test, cfg.m1.time_grid_s),
    }
    if (out_dir / "m1" / "model.json").exists():
        m1 = M1.load(out_dir / "m1")
        curves["M1 (success x time of successes)"] = m1.p_success(test)[:, None] * m1.time_cdf(test)
    report = {
        "family": cfg.m2.family,
        "training": training,
        "test_rows": test.height,
        "violations": monotonicity_violations(model, test, cfg.budget.quantile),
        "models": {n: metrics(c, t, found, grid) for n, c in curves.items()},
        "groups": by_group(model, test, cfg),
        "config": {"m2": cfg.m2.model_dump(), "split": cfg.split.model_dump(), "seed": cfg.seed},
    }
    write_atomic_json(out_dir / "m2" / "_report.json", report)
    (out_dir / "m2" / "_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    cfg = settings.load_pipeline()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", type=Path, default=settings.interim_dir / "positions")
    p.add_argument("--out", type=Path, default=settings.processed_dir)
    p.add_argument("--family", choices=["lognormal", "loglogistic", "weibull"])
    p.add_argument("--cure", action="store_true", help="also estimate who would never find a move")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    m2 = {"family": args.family or cfg.m2.family, "cure": args.cure or cfg.m2.cure}
    cfg = cfg.model_copy(update={"m2": cfg.m2.model_copy(update=m2)})
    report = run(args.positions, args.out, cfg)
    return 1 if any(report["violations"].values()) else 0
