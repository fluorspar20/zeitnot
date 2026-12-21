"""Which position to serve next, and with what probability it was picked.

The rule: draw a category with probability proportional to the user's mix, then a
position uniformly among the unseen ones of that category whose source game was played
near the target rating. Categories with nothing left are skipped and the mix
renormalized.

The probability is logged with every serving. A later selection policy can then be
evaluated on this data by reweighting outcomes with 1 / probability, which is impossible
to reconstruct afterwards because the unseen set changes with every serving.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

from sqlalchemy import ColumnElement, and_, exists, func, select
from sqlalchemy.orm import Session

from zeitnot.api.tables import Position, Serving


@dataclass(frozen=True, slots=True)
class Pick:
    position: Position
    propensity: float


def _candidates(user_id: int, category: str, target: int, half_width: int) -> ColumnElement[bool]:
    seen = exists().where(Serving.user_id == user_id, Serving.position_id == Position.id)
    return and_(
        Position.active,
        Position.category == category,
        Position.source_rating.between(target - half_width, target + half_width),
        ~seen,
    )


def pick_position(
    session: Session,
    rng: random.Random,
    *,
    user_id: int,
    target: int,
    mix: Mapping[str, float],
    window: int,
    min_candidates: int,
    max_half_width: int,
) -> Pick | None:
    """Draw the next position, or None if the user has seen everything in their mix."""
    pools: dict[str, tuple[ColumnElement[bool], int]] = {}
    for category, weight in mix.items():
        if weight <= 0:
            continue
        half_width = window
        while True:
            where = _candidates(user_id, category, target, half_width)
            n = session.scalar(select(func.count()).select_from(Position).where(where)) or 0
            if n >= min_candidates or half_width >= max_half_width:
                break
            half_width += window
        if n:
            pools[category] = (where, n)
    if not pools:
        return None

    names = list(pools)
    weights = [mix[c] for c in names]
    category = rng.choices(names, weights=weights)[0]
    where, n = pools[category]
    position = session.scalars(
        select(Position)
        .where(where)
        .order_by(Position.source_rating, Position.id)
        .offset(rng.randrange(n))
        .limit(1)
    ).one()
    return Pick(position, mix[category] / sum(weights) / n)
