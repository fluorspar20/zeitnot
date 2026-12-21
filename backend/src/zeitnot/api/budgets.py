"""Budget lookup: precomputed on a rating grid, interpolated linearly in between."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

from sqlalchemy import select
from sqlalchemy.orm import Session

from zeitnot.api.tables import CategoryBudget


@dataclass(frozen=True, slots=True)
class Budget:
    budget_s: float
    budget_strict_s: float
    p_inf: float
    sparse: bool  # rests on few observations

    def seconds(self, strictness: str) -> float:
        return self.budget_strict_s if strictness == "strict" else self.budget_s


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
        p_inf=mix(lo.p_inf, hi.p_inf),
        sparse=(w < 1 and lo.sparse) or (w > 0 and hi.sparse),
    )


def budgets_at(session: Session, model: str, category: str, rating: int) -> dict[str, Budget]:
    """Budget per time-control class for one category at one rating."""
    by_class: dict[str, list[CategoryBudget]] = defaultdict(list)
    for row in session.scalars(
        select(CategoryBudget)
        .where(CategoryBudget.model == model, CategoryBudget.category == category)
        .order_by(CategoryBudget.rating)
    ):
        by_class[row.tc_class].append(row)
    return {tc_class: _at(rows, rating) for tc_class, rows in by_class.items()}
