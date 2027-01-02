"""How strong the user is, measured from attempts: accuracy rating, pace, placement session.

**Accuracy rating.** For every position we know which share of players finds a good move, at
each rating. An attempt is therefore evidence about the rating: the chance of its outcome
for a 1000, a 1500, a 2000... Multiplying these chances over all attempts with a broad
starting belief gives a probability for every rating; the mean is the rating and the
quantiles its range. Chess rating formulas (Elo, Glicko) assume that 100 points change the
odds as much as they do between two opponents, but finding a good move depends far less on
the rating: on held-out games Glicko-2 claimed an error of 70 points and was off by 250-300.

**Pace.** The time by which the user finds a good move half of the time, in units of the
time by which half of the players at the user's rating do (the budget). Attempts without a
good move are censored, as in the budgets, so giving up early does not look like speed.

**Placement session.** A fixed number of positions, each chosen because its outcome says
much about the rating given the answers so far. Random positions need about four times as
many answers for the same certainty.

Everything is derived from the stored attempts on request, so nothing can get out of step.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from zeitnot.api.budgets import CATEGORY_MODELS, budgets_at, stored_ratings
from zeitnot.api.deps import Cfg, CurrentUser, Db
from zeitnot.api.schemas import LevelOut, MeasuredPace, MeasuredRating, PlacementOut, ServedPosition
from zeitnot.api.selection import unseen
from zeitnot.api.tables import Attempt, Position, PositionBudget, Serving, UserSettings
from zeitnot.config import PipelineConfig

router = APIRouter(prefix="/api")

PLACEMENT = "placement"  # Serving.mode
STEP = 25  # rating points between the ratings considered
# The range shown. In theory it holds the true value 90% of the time; the solve rates are
# not perfect, and on held-out games it was 77-95%.
LOW_Q, HIGH_Q = 0.05, 0.95
# An attempt ended by the clock arrives with a time this close to its end.
TIMEOUT_TOLERANCE_S = 0.25
# Nobody is certain to fail or succeed (slips, lucky guesses): one attempt never decides.
P_MIN, P_MAX = 0.01, 0.99


# --- accuracy rating ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Belief:
    """Probability of each rating."""

    ratings: np.ndarray
    p: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.ratings @ self.p)

    def quantile(self, q: float) -> float:
        return float(np.interp(q, np.cumsum(self.p) - self.p / 2, self.ratings))


def solve_curves(ratings: np.ndarray, grid: Sequence[int], rates: np.ndarray) -> np.ndarray:
    """Chance to find a good move, [positions, ratings], from the values stored on the grid."""
    hi = np.clip(np.searchsorted(grid, ratings), 1, len(grid) - 1)
    at = np.asarray(grid, dtype=float)
    w = np.clip((ratings - at[hi - 1]) / (at[hi] - at[hi - 1]), 0, 1)
    return np.clip((1 - w) * rates[:, hi - 1] + w * rates[:, hi], P_MIN, P_MAX)


def belief(
    grid: Sequence[int], rates: np.ndarray, good: np.ndarray, reached: np.ndarray,
    cfg: PipelineConfig,
) -> Belief:  # fmt: skip
    """Attempts oldest first. ``good``: a good move was found. ``reached``: which share of
    finds the time allowed covers; 1 unless the clock ended the attempt."""
    c = cfg.level
    ratings = np.arange(grid[0], grid[-1] + 1, STEP, dtype=float)
    log_p = -0.5 * ((ratings - cfg.trainer.default_rating) / c.prior_sd) ** 2
    if len(good):
        p = solve_curves(ratings, grid, rates)
        evidence = np.where(good[:, None], np.log(p), np.log(1 - reached[:, None] * p))
        # Old attempts fade, because the user improves.
        log_p += 0.5 ** (np.arange(len(good))[::-1] / c.half_life) @ evidence
    p = np.exp(log_p - log_p.max())
    return Belief(ratings, p / p.sum())


def _timed_out(a: Attempt, cfg: PipelineConfig) -> bool:
    """The clock ended the attempt, as opposed to the user giving up."""
    over = a.time_ms / 1000 - (a.budget_s + cfg.budget.grace_s)
    return a.move_uci is None and abs(over) <= TIMEOUT_TOLERANCE_S


def current_belief(db: Session, user_id: int, cfg: PipelineConfig) -> tuple[Belief, int]:
    """The belief after all attempts, and how many there were."""
    model = cfg.trainer.budget_model
    rows = db.execute(
        select(Attempt, PositionBudget.solve_rate)
        .join(
            PositionBudget,
            (PositionBudget.position_id == Attempt.position_id)
            & (PositionBudget.tc_class == Attempt.tc_class)
            & (PositionBudget.model == model),
        )
        .where(Attempt.user_id == user_id)
        .order_by(Attempt.id.desc())
        .limit(10 * cfg.level.half_life)  # older ones weigh less than 0.1%
    ).all()[::-1]
    grid = stored_ratings(db, model)
    share = {"median": cfg.budget.quantile, "strict": cfg.budget.strict_quantile}
    found = belief(
        grid,
        np.array([rate for _, rate in rows], dtype=float).reshape(len(rows), len(grid)),
        np.array([a.acceptable for a, _ in rows], dtype=bool),
        np.array([share[a.strictness] if _timed_out(a, cfg) else 1.0 for a, _ in rows]),
        cfg,
    )
    return found, len(rows)


# --- pace --------------------------------------------------------------------


def median_find_ratio(ratio: np.ndarray, found: np.ndarray) -> float | None:
    """Kaplan-Meier median of time / typical time; None if fewer than half would be found."""
    order = np.lexsort((~found, ratio))  # finds before failures at equal times
    ratio, found = ratio[order], found[order]
    left = np.cumprod(1 - found / (len(ratio) - np.arange(len(ratio))))
    reached = np.flatnonzero(left <= 0.5 + 1e-9)
    return float(ratio[reached[0]]) if len(reached) else None


def pace(
    db: Session, user_id: int, rating: int, tc_class: str, cfg: PipelineConfig
) -> MeasuredPace:  # fmt: skip
    model = cfg.trainer.budget_model
    c = cfg.level
    rows = db.execute(
        select(Attempt.time_ms, Attempt.acceptable, PositionBudget.budget_s)
        .join(
            PositionBudget,
            (PositionBudget.position_id == Attempt.position_id)
            & (PositionBudget.tc_class == Attempt.tc_class)
            & (PositionBudget.model == model),
        )
        .where(Attempt.user_id == user_id, Attempt.tc_class == tc_class)
        .order_by(Attempt.id.desc())
        .limit(c.pace_attempts)
    ).all()
    out = MeasuredPace(attempts=len(rows), needed=c.pace_min_attempts, ratio=None, low=None,
                       high=None)  # fmt: skip
    if len(rows) < c.pace_min_attempts:
        return out
    grid = stored_ratings(db, model)
    ratio = np.array([ms / 1000 / np.interp(rating, grid, budget) for ms, _, budget in rows])
    found = np.array([good for _, good, _ in rows], dtype=bool)
    out.ratio = median_find_ratio(ratio, found)
    if out.ratio is None:
        return out
    # The range: the same number for attempts redrawn from these ones. Draws in which half
    # is never reached count as very slow.
    rng = np.random.default_rng(cfg.seed)
    draws = rng.integers(0, len(rows), (c.pace_resamples, len(rows)))
    again = [median_find_ratio(ratio[i], found[i]) for i in draws]
    low, high = np.quantile(
        [np.inf if x is None else x for x in again], [LOW_Q, HIGH_Q], method="nearest"
    )
    out.low = float(low)
    out.high = float(high) if np.isfinite(high) else None
    return out


# --- placement session -------------------------------------------------------


def placement(db: Session, user_id: int, cfg: PipelineConfig) -> PlacementOut:
    """Sessions follow one another: every ``placement_positions`` answers complete one."""
    answered = (
        db.scalar(
            select(func.count())
            .select_from(Attempt)
            .where(Attempt.user_id == user_id, Attempt.mode == PLACEMENT)
        )
        or 0
    )
    size = cfg.level.placement_positions
    return PlacementOut(size=size, done=answered % size, completed=answered // size)


def information(curves: np.ndarray, now: Belief) -> np.ndarray:
    """Expected Fisher information about the rating in one attempt at each position: high if
    the chance of success rises steeply around the ratings that are still likely."""
    slope = np.gradient(curves, now.ratings, axis=1)
    return (slope**2 / (curves * (1 - curves))) @ now.p


def pick_informative(
    db: Session, rng: random.Random, *, user_id: int, tc_class: str, now: Belief,
    cfg: PipelineConfig,
) -> Position | None:  # fmt: skip
    """One of the most informative unseen positions among a random batch of those from games
    near the current estimate. Not simply the best one: sessions should differ."""
    c = cfg.level
    model = cfg.trainer.budget_model
    half_width = cfg.target.source_rating_window
    widest = cfg.filter.max_elo - cfg.filter.min_elo
    while True:
        ids = db.scalars(
            select(Position.id)
            .where(
                Position.active,
                Position.source_rating.between(now.mean - half_width, now.mean + half_width),
                unseen(user_id),
            )
            .order_by(Position.id)
        ).all()
        if len(ids) >= c.placement_candidates or half_width >= widest:
            break
        half_width += cfg.target.source_rating_window
    batch = rng.sample(ids, min(len(ids), c.placement_candidates))
    rows = db.execute(
        select(PositionBudget.position_id, PositionBudget.solve_rate)
        .where(
            PositionBudget.model == model,
            PositionBudget.tc_class == tc_class,
            PositionBudget.position_id.in_(batch),
        )
        .order_by(PositionBudget.position_id)
    ).all()
    if not rows:
        return None
    curves = solve_curves(
        now.ratings, stored_ratings(db, model), np.array([rate for _, rate in rows])
    )
    best = np.argsort(-information(curves, now), kind="stable")[: c.placement_choose_from]
    return db.get_one(Position, rows[rng.choice(best.tolist())].position_id)


# --- endpoints ---------------------------------------------------------------


def _check_model(db: Session, cfg: PipelineConfig) -> None:
    model = cfg.trainer.budget_model
    if model in CATEGORY_MODELS or not stored_ratings(db, model):
        raise HTTPException(503, "Ratings need budgets per position: run scripts/load_app_db.py")


@router.get("/level")
def read_level(db: Db, user: CurrentUser, cfg: Cfg) -> LevelOut:
    _check_model(db, cfg)
    now, attempts = current_belief(db, user.id, cfg)
    grid = cfg.budget.rating_grid
    typical_for = max(grid.min, min(grid.max, user.rating))
    return LevelOut(
        entered_rating=user.rating,
        accuracy=MeasuredRating(
            rating=round(now.mean),
            low=round(now.quantile(LOW_Q)),
            high=round(now.quantile(HIGH_Q)),
            attempts=attempts,
        )
        if attempts
        else None,
        pace={
            tc: pace(db, user.id, typical_for, tc, cfg) for tc in cfg.time_controls.supported
        },
        placement=placement(db, user.id, cfg),
    )  # fmt: skip


@router.post("/placement/next")
def next_placement(request: Request, db: Db, user: CurrentUser, cfg: Cfg) -> ServedPosition:
    """Serve a position of the placement session; it is answered like any other attempt."""
    _check_model(db, cfg)
    settings = db.get_one(UserSettings, user.id)
    tc_class = settings.default_class
    now, _ = current_belief(db, user.id, cfg)
    position = pick_informative(
        db, request.app.state.rng, user_id=user.id, tc_class=tc_class, now=now, cfg=cfg
    )
    if position is None:
        raise HTTPException(404, "No unseen positions left")
    # The budget is that of the level measured so far: the entered rating may be far off.
    target = 10 * round(now.mean / 10)
    budget = budgets_at(db, cfg.trainer.budget_model, position, target)[tc_class]
    serving = Serving(
        user_id=user.id,
        position_id=position.id,
        tc_class=tc_class,
        target_rating=target,
        budget_model=cfg.trainer.budget_model,
        strictness="median",
        budget_s=budget.budget_s,
        mode=PLACEMENT,
        propensity=0.0,  # not known for this rule
    )
    db.add(serving)
    db.commit()
    return ServedPosition(
        serving_id=serving.id,
        fen=position.fen,
        prev_fen=position.prev_fen,
        opp_prev_uci=position.opp_prev_uci,
        move_number=position.move_number,
        side=position.side,
        tc_class=tc_class,
        target_rating=target,
        strictness="median",
        budget_s=serving.budget_s,
        grace_s=cfg.budget.grace_s,
        continue_after_budget=True,  # an attempt cut off by the clock says less
    )
