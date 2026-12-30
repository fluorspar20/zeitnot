"""Which position to serve next, and with what probability it was picked.

The rule: draw a category with probability proportional to the user's mix, then a
position uniformly among the unseen ones of that category whose source game was played
near the target rating and that are neither too easy nor too hard for it (share of players
who find a good move; only with budgets per position). Categories with nothing left are
skipped and the mix renormalized.

The probability is logged with every serving. A later selection policy can then be
evaluated on this data by reweighting outcomes with 1 / probability, which is impossible
to reconstruct afterwards because the unseen set changes with every serving.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

from sqlalchemy import ColumnElement, and_, exists, select
from sqlalchemy.orm import Session

from zeitnot.api.budgets import CATEGORY_MODELS
from zeitnot.api.tables import DrillItem, Position, PositionBudget, Serving


@dataclass(frozen=True, slots=True)
class Pick:
    position: Position
    propensity: float


def _suitable(model: str, tc_class: str, target: int) -> ColumnElement[bool]:
    return exists().where(
        PositionBudget.model == model,
        PositionBudget.position_id == Position.id,
        PositionBudget.tc_class == tc_class,
        PositionBudget.eligible_from <= target,
        PositionBudget.eligible_to >= target,
    )


def unseen(user_id: int) -> ColumnElement[bool]:
    """Neither in the Trainer nor in the drill, which shows the answer as well."""
    trained = exists().where(Serving.user_id == user_id, Serving.position_id == Position.id)
    drilled = exists().where(DrillItem.user_id == user_id, DrillItem.position_id == Position.id)
    return and_(~trained, ~drilled)


def _candidates(user_id: int, category: str, target: int, half_width: int) -> ColumnElement[bool]:
    return and_(
        Position.active,
        Position.category == category,
        Position.source_rating.between(target - half_width, target + half_width),
        unseen(user_id),
    )


def pick_position(
    session: Session,
    rng: random.Random,
    *,
    user_id: int,
    target: int,
    tc_class: str,
    model: str,
    mix: Mapping[str, float],
    window: int,
    min_candidates: int,
    max_half_width: int,
) -> Pick | None:
    """Draw the next position, or None if the user has seen everything in their mix."""

    def candidates(category: str, half_width: int) -> ColumnElement[bool]:
        where = _candidates(user_id, category, target, half_width)
        if model in CATEGORY_MODELS:
            return where
        return and_(where, _suitable(model, tc_class, target))

    def left(category: str) -> bool:
        query = select(Position.id).where(candidates(category, max_half_width)).limit(1)
        return session.scalar(query) is not None

    names = [c for c, weight in mix.items() if weight > 0 and left(c)]
    if not names:
        return None
    weights = [mix[c] for c in names]
    category = rng.choices(names, weights=weights)[0]

    half_width = window
    while True:
        ids = session.scalars(
            select(Position.id)
            .where(candidates(category, half_width))
            .order_by(Position.source_rating, Position.id)
        ).all()
        if len(ids) >= min_candidates or half_width >= max_half_width:
            break
        half_width += window
    position = session.get_one(Position, rng.choice(ids))
    return Pick(position, mix[category] / sum(weights) / len(ids))
