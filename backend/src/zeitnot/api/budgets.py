"""Budget lookup: precomputed on a rating grid, interpolated linearly in between."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from zeitnot.api.tables import (
    CategoryBudget,
    Position,
    PositionBudget,
    PositionMoves,
    StoredGrid,
    User,
    UserSettings,
)
from zeitnot.config import PipelineConfig

CATEGORY_MODELS = {"m0"}  # models with one budget per category instead of per position
HUMAN_GRID = "human"


@dataclass(frozen=True, slots=True)
class Budget:
    budget_s: float
    budget_strict_s: float
    solve_rate: float
    sparse: bool  # rests on few observations

    def seconds(self, strictness: str) -> float:
        return self.budget_strict_s if strictness == "strict" else self.budget_s


def target_rating(user: User, settings: UserSettings, cfg: PipelineConfig) -> int:
    """Rating + offset, kept inside the range the budgets cover."""
    grid = cfg.budget.rating_grid
    return max(grid.min, min(grid.max, user.rating + settings.target_offset))


def within_budget(move_uci: str | None, time_ms: int, budget_s: float, cfg: PipelineConfig) -> bool:
    return move_uci is not None and time_ms / 1000 <= budget_s + cfg.budget.grace_s


def _at(rows: list[CategoryBudget], rating: int) -> Budget:
    """``rows`` sorted by rating; outside the grid the nearest end applies."""
    if rating <= rows[0].rating:
        lo = hi = rows[0]
    elif rating >= rows[-1].rating:
        lo = hi = rows[-1]
    else:
        lo, hi = next((a, b) for a, b in pairwise(rows) if a.rating <= rating <= b.rating)
    w = 0.0 if lo is hi else (rating - lo.rating) / (hi.rating - lo.rating)

    def mix(a: float, b: float) -> float:
        return (1 - w) * a + w * b

    return Budget(
        budget_s=mix(lo.budget_s, hi.budget_s),
        budget_strict_s=mix(lo.budget_strict_s, hi.budget_strict_s),
        solve_rate=mix(lo.p_inf, hi.p_inf),
        sparse=(w < 1 and lo.sparse) or (w > 0 and hi.sparse),
    )


def category_budgets(session: Session, model: str, category: str, rating: int) -> dict[str, Budget]:
    """Budget per time-control class for one category at one rating."""
    by_class: dict[str, list[CategoryBudget]] = defaultdict(list)
    for row in session.scalars(
        select(CategoryBudget)
        .where(CategoryBudget.model == model, CategoryBudget.category == category)
        .order_by(CategoryBudget.rating)
    ):
        by_class[row.tc_class].append(row)
    return {tc_class: _at(rows, rating) for tc_class, rows in by_class.items()}


def stored_ratings(session: Session, name: str) -> list[int]:
    grid = session.get(StoredGrid, name)
    return grid.ratings if grid else []


def budgets_loaded(session: Session, model: str) -> bool:
    if model in CATEGORY_MODELS:
        query = select(CategoryBudget.rating).where(CategoryBudget.model == model).limit(1)
        return session.scalar(query) is not None
    return bool(stored_ratings(session, model))


def budgets_at(session: Session, model: str, position: Position, rating: int) -> dict[str, Budget]:
    """Budget per time-control class for one position at one rating."""
    if model in CATEGORY_MODELS:
        return category_budgets(session, model, position.category, rating)
    ratings = stored_ratings(session, model)
    human = stored_ratings(session, HUMAN_GRID)
    rows = session.scalars(
        select(PositionBudget).where(
            PositionBudget.model == model, PositionBudget.position_id == position.id
        )
    )

    def at(values: list[float]) -> float:
        return float(np.interp(rating, ratings, values))

    return {
        row.tc_class: Budget(
            budget_s=at(row.budget_s),
            budget_strict_s=at(row.budget_strict_s),
            solve_rate=at(row.solve_rate),
            # Outside the ratings of the human-move model the estimate is an extrapolation.
            sparse=bool(human) and not human[0] <= rating <= human[-1],
        )
        for row in rows
    }


def human_shares(session: Session, position_id: str, rating: int) -> dict[str, float]:
    """Share of players of this rating per move, most popular first."""
    row = session.get(PositionMoves, position_id)
    if row is None:
        return {}
    ratings = stored_ratings(session, HUMAN_GRID)
    shares = {uci: float(np.interp(rating, ratings, p)) for uci, p in row.shares.items()}
    return dict(sorted(shares.items(), key=lambda x: -x[1]))
