"""M2b: what players do and when (competing risks), and how much M2 depends on its assumption.

Every decision ends in one of two ways: an acceptable or an unacceptable move, at some
time. A network gives the probability of each ending in each interval of a time grid, so

    F_good(t) = P(moved by t with an acceptable move)

follows by adding up. Nothing is censored and nothing is assumed about players who gave
up: this describes behaviour. It does not say how long finding a move takes, because
players who moved too early are simply counted as failures.

From these probabilities follow the rates at which searching players find a move (h_good)
and give up (h_bad). To get from there to "found by t if everybody kept searching", one
number has to be assumed: the speed at which players who gave up would have found a move
afterwards, relative to those still searching.

    speed 1: they were like everybody else - the assumption of M2
    speed 0: they never would have - the result is F_good itself

``find_curve`` computes the curve for any speed. The data cannot tell which is right, so
the spread of the budgets over plausible speeds is their uncertainty from this source.

There are no monotonicity rules here: this model is for comparison, not for budgets.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from zeitnot.config import M2bConfig, PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json
from zeitnot.models.dataset import FEATURES, TRAINING_FILES, load_splits
from zeitnot.models.m1 import BAND, GROUP, M1, quantile_from_cdf
from zeitnot.models.m2 import M2, Scaler
from zeitnot.models.networks import train_network
from zeitnot.models.registry import code_state, record
from zeitnot.models.survival import calibration, metrics

log = logging.getLogger(__name__)


def ending(t: np.ndarray, good: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Index of the ending: 2 * interval + (0 if acceptable else 1). The last interval is
    everything after the grid."""
    return 2 * np.searchsorted(grid, t) + ~good


def find_curve(cells: np.ndarray, speed: float) -> np.ndarray:
    """P(acceptable move found by t) at the grid times if nobody stopped searching.

    ``cells`` has shape (decisions, intervals, 2) with the probability of a good / bad
    ending per interval. Within an interval both rates are taken as constant. Players are
    searching (a), have given up without having found a move (b), or have found one:

        a' = -(good + bad) a        b' = bad a - speed * good b
    """
    a = np.ones(len(cells))
    b = np.zeros(len(cells))
    out = np.empty((len(cells), cells.shape[1] - 1))
    for k in range(out.shape[1]):
        ends = cells[:, k].sum(axis=1)
        share = np.clip(ends / np.maximum(a, 1e-12), 0, 1 - 1e-9)
        total = -np.log1p(-share)  # rate x interval length
        good = total * cells[:, k, 0] / np.maximum(ends, 1e-12)
        bad = total - good
        later = speed * good
        # (exp(-later) - exp(-total)) / (total - later), stable where the two are close
        # and where one is very large
        d = np.maximum(np.abs(total - later), 1e-12)
        mixed = np.exp(-np.minimum(total, later)) * -np.expm1(-d) / d
        b = b * np.exp(-later) + a * bad * mixed
        a = a * np.exp(-total)
        out[:, k] = 1 - a - b
    return out


class M2b:
    def __init__(self, net: nn.Module, scaler: Scaler, grid: list[float]) -> None:
        self.net, self.scaler, self.grid = net, scaler, grid

    @staticmethod
    def build(cfg: M2bConfig, n_features: int, n_times: int) -> nn.Module:
        h = cfg.hidden
        return nn.Sequential(
            nn.Linear(2 * n_features, h), nn.SiLU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, h), nn.SiLU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, 2 * (n_times + 1)),
        )  # fmt: skip

    @torch.inference_mode()
    def cells(self, rows: pl.DataFrame) -> np.ndarray:
        """P(ending) per decision, interval and kind (acceptable, unacceptable)."""
        self.net.eval()
        x = self.scaler(rows, flags=True).to(next(self.net.parameters()).device)
        p = torch.softmax(self.net(x).double(), dim=1).cpu().numpy()
        return p.reshape(len(p), -1, 2)

    def save(self, folder: Path, cfg: M2bConfig) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")
        meta = {"config": cfg.model_dump(), "scaler": vars(self.scaler), "grid": self.grid}
        write_atomic_json(folder / "model.json", meta)

    @classmethod
    def load(cls, folder: Path) -> M2b:
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        scaler = Scaler(**meta["scaler"])
        net = cls.build(M2bConfig(**meta["config"]), len(scaler.names), len(meta["grid"]))
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        return cls(net, scaler, meta["grid"])


def fit(
    train: pl.DataFrame, valid: pl.DataFrame, cfg: M2bConfig, grid: list[float],
    *, seed: int, device: str = "cpu",
) -> tuple[M2b, dict[str, Any]]:  # fmt: skip
    torch.manual_seed(seed)
    scaler = Scaler.fit(train, FEATURES)
    net = M2b.build(cfg, len(FEATURES), len(grid)).to(device)

    def tensors(rows: pl.DataFrame) -> tuple[torch.Tensor, ...]:
        label = ending(rows["time_spent_s"].to_numpy(), rows["y"].to_numpy(), np.asarray(grid))
        return scaler(rows, flags=True).to(device), torch.tensor(label, device=device)

    def loss(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return nn.functional.cross_entropy(net(batch[0]), batch[1])

    return M2b(net, scaler, grid), train_network(net, tensors(train), tensors(valid), loss, cfg)


# --- evaluation --------------------------------------------------------------


def _banded(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(
        pl.col("category").cast(pl.String), (pl.col("mover_elo") // BAND * BAND).alias("band")
    )


def group_cells(train: pl.DataFrame, rows: pl.DataFrame, grid: np.ndarray) -> np.ndarray:
    """Baseline: the observed shares of the class x category x rating band."""
    n = 2 * (len(grid) + 1)

    def shares(g: pl.DataFrame) -> np.ndarray:
        label = ending(g["time_spent_s"].to_numpy(), g["y"].to_numpy(), grid)
        return (np.bincount(label, minlength=n) + 1 / n) / (len(label) + 1)

    source = _banded(train)
    table = {k: shares(g) for k, g in source.group_by(GROUP)}
    fallback = {k[0]: shares(g) for k, g in source.group_by("tc_class")}
    keys = _banded(rows).select(GROUP).iter_rows()
    return np.stack([table.get(k, fallback[k[0]]) for k in keys]).reshape(-1, n // 2, 2)


def behaviour_metrics(
    curves: np.ndarray, t: np.ndarray, event: np.ndarray, grid: np.ndarray
) -> dict[str, float]:
    """Accuracy of P(moved by t with this kind of move) against what happened."""
    actual = (t[:, None] <= grid) & event[:, None]
    brier = ((curves - actual) ** 2).mean(axis=0)
    # Decisions ending the other way never have this event: put them beyond the grid.
    gaps = calibration(curves, np.where(event, t, np.inf), event, grid)
    log_grid = np.log(grid)
    return {
        "integrated_brier": round(
            float(np.trapezoid(brier, log_grid) / (log_grid[-1] - log_grid[0])), 4
        ),
        "calibration_error": round(float(np.mean(list(gaps.values()))), 4),
    }


def sensitivity(
    cells: np.ndarray, m2: np.ndarray, test: pl.DataFrame, cfg: PipelineConfig
) -> list[dict[str, Any]]:
    """Median budget over positions, per assumed speed of the players who gave up."""
    q, grid = cfg.budget.quantile, cfg.m1.time_grid_s
    keys = _banded(test).select("tc_class", "category").with_row_index("i")
    budgets, reached = {}, {}
    for speed in cfg.m2b.giveup_speeds:
        curve = find_curve(cells, speed)
        budgets[speed] = quantile_from_cdf(curve, grid, q)
        reached[speed] = curve[:, -1] >= q
    out = []
    for (tc, cat), g in keys.sort("tc_class", "category").group_by(
        "tc_class", "category", maintain_order=True
    ):
        i = g["i"].to_numpy()
        out.append({
            "tc_class": tc, "category": cat, "n": len(i),
            "m2": round(float(np.median(m2[i])), 1),
            "budget": {f"{s:g}": round(float(np.median(b[i])), 1) for s, b in budgets.items()},
            "never_reached": {f"{s:g}": round(float(1 - r[i].mean()), 3)
                              for s, r in reached.items()},
        })  # fmt: skip
    return out


def _markdown(r: dict[str, Any]) -> str:
    lines = [
        "# M2b report",
        "",
        f"- best epoch {r['training']['best_epoch']}; test decisions (servable positions): "
        f"{r['test_rows']:,}",
        "",
        "What players do: P(moved by t with an acceptable / unacceptable move).",
        "",
        "| model | log-likelihood | good: Brier | good: calibration | bad: Brier "
        "| bad: calibration |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in r["behaviour"].items():
        bad = m.get("bad", {"integrated_brier": "-", "calibration_error": "-"})
        lines.append(
            f"| {name} | {m.get('log_likelihood', '-')} | {m['good']['integrated_brier']} "
            f"| {m['good']['calibration_error']} | {bad['integrated_brier']} "
            f"| {bad['calibration_error']} |"
        )
    lines += [
        "",
        "Finding a move if nobody stopped searching (failures censored):",
        "",
        "| find curve | log-likelihood | concordance | calibration error |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {n} | {m['log_likelihood']} | {m['concordance']} | {m['calibration_error']} |"
        for n, m in r["search"].items()
    ]
    speeds = list(r["sensitivity"][0]["budget"])
    lines += [
        "",
        f"Median budget in seconds (time by which {r['quantile']:.0%} have found a move) if "
        "players who gave up would have found one at a given speed relative to those still "
        "searching. In brackets: positions where that share is never reached within the grid.",
        "",
        "| class | category | n | M2 | " + " | ".join(f"speed {s}" for s in speeds) + " |",
        "|---|---|---:|---:|" + "---:|" * len(speeds),
    ]
    lines += [
        f"| {g['tc_class']} | {g['category']} | {g['n']:,} | {g['m2']} | "
        + " | ".join(f"{g['budget'][s]} ({g['never_reached'][s]:.0%})" for s in speeds)
        + " |"
        for g in r["sensitivity"]
    ]
    return "\n".join(lines) + "\n"


def run(folder: Path, out_dir: Path, cfg: PipelineConfig) -> dict[str, Any]:
    code = code_state()
    splits = load_splits(folder, cfg)
    test = splits.test
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = np.asarray(cfg.m1.time_grid_s)
    model, training = fit(
        splits.train, splits.valid, cfg.m2b, cfg.m1.time_grid_s, seed=cfg.seed, device=device
    )
    log.info("fitted on %s: %s", device, json.dumps(training))
    model.save(out_dir / "m2b", cfg.m2b)

    t, good = test["time_spent_s"].to_numpy(), test["y"].to_numpy()
    label = ending(t, good, grid)
    cells = model.cells(test)
    behaviour: dict[str, Any] = {}
    for name, c in {
        "M2b": cells,
        "averages (category, rating, class)": group_cells(splits.train_servable, test, grid),
    }.items():
        p = c.reshape(len(c), -1)[np.arange(len(c)), label]
        cum = c.cumsum(axis=1)[:, :-1]
        behaviour[name] = {
            "log_likelihood": round(float(np.log(p).mean()), 4),
            "good": behaviour_metrics(cum[..., 0], t, good, grid),
            "bad": behaviour_metrics(cum[..., 1], t, ~good, grid),
        }
    m1 = M1.load(out_dir / "m1")
    m1_curve = m1.p_success(test)[:, None] * m1.time_cdf(test)
    behaviour["M1"] = {"good": behaviour_metrics(m1_curve, t, good, grid)}
    m2 = M2.load(out_dir / "m2")
    report = {
        "training": training,
        "test_rows": test.height,
        "quantile": cfg.budget.quantile,
        "behaviour": behaviour,
        "search": {
            "M2": metrics(m2.find_curve(test, grid), t, good, grid),
            "M2b at speed 1": metrics(find_curve(cells, 1.0), t, good, grid),
        },
        "sensitivity": sensitivity(cells, m2.quantile(test, cfg.budget.quantile), test, cfg),
        "config": {"m2b": cfg.m2b.model_dump(), "seed": cfg.seed},
    }
    write_atomic_json(out_dir / "m2b" / "_report.json", report)
    (out_dir / "m2b" / "_report.md").write_text(_markdown(report), encoding="utf-8")
    record(
        out_dir,
        "m2b",
        code=code,
        positions=folder,
        inputs=[folder / f"{f}.parquet" for f in TRAINING_FILES],
        cfg=cfg,
        metrics=behaviour["M2b"],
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
    for name in ("m1", "m2"):
        if not (args.out / name / "model.json").exists():
            p.error(f"{args.out / name} not found: train {name.upper()} first")
    run(args.positions, args.out, cfg)
    return 0
