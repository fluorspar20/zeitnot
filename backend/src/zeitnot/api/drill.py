"""Think or move? A position is shown for a few seconds; does it deserve time?

Only clear cases are used, judged for players at the user's own rating (not the target):

- *critical*: only one or two moves are good (as in the Time Review), and many go wrong;
- *calm*: neither sharp nor difficult, few go wrong.

Positions in between have no fair answer and are never shown. Both kinds are equally likely,
although calm positions are far more common in games: otherwise "move fast" would be a good
guess every time. The two hit rates are therefore reported separately.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from zeitnot.api.budgets import CATEGORY_MODELS, stored_ratings
from zeitnot.api.deps import Cfg, CurrentUser, Db
from zeitnot.api.grading import lines_out
from zeitnot.api.review import SHARP
from zeitnot.api.schemas import (
    DrillAnswerIn,
    DrillPosition,
    DrillResultOut,
    DrillStats,
    HitRate,
)
from zeitnot.api.selection import unseen
from zeitnot.api.tables import DrillItem, Position, PositionBudget, UserSettings
from zeitnot.config import PipelineConfig
from zeitnot.positions.categories import TRAINABLE

router = APIRouter(prefix="/api")

BATCH = 200  # positions whose error rate is looked up at once


def _suitable(critical: bool, error_rate: float, cfg: PipelineConfig) -> bool:
    if critical:
        return error_rate >= cfg.drill.critical_min_error
    return error_rate <= cfg.drill.calm_max_error


def pick(
    db: Session, rng: random.Random, *, user_id: int, rating: int, tc_class: str,
    critical: bool, cfg: PipelineConfig,
) -> tuple[Position, float] | None:  # fmt: skip
    """A random unseen position of this kind and the share of players who go wrong in it.
    Source games near the user's rating come first; the window widens only if none is left."""
    model = cfg.trainer.budget_model
    ratings = stored_ratings(db, model)
    categories = [c for c in TRAINABLE if (c in SHARP) == critical]
    inner = -1
    widest = cfg.filter.max_elo - cfg.filter.min_elo
    while inner < widest:
        outer = max(inner, 0) + cfg.target.source_rating_window
        ids = db.scalars(
            select(Position.id)
            .where(
                Position.active,
                Position.category.in_(categories),
                Position.source_rating.between(rating - outer, rating + outer),
                ~Position.source_rating.between(rating - inner, rating + inner),
                unseen(user_id),
            )
            .order_by(Position.id)
        ).all()
        order = rng.sample(ids, len(ids))
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            rows = db.execute(
                select(PositionBudget.position_id, PositionBudget.solve_rate).where(
                    PositionBudget.model == model,
                    PositionBudget.tc_class == tc_class,
                    PositionBudget.position_id.in_(batch),
                )
            )
            errors = {pid: 1 - float(np.interp(rating, ratings, rate)) for pid, rate in rows}
            for pid in batch:
                if pid in errors and _suitable(critical, errors[pid], cfg):
                    return db.get_one(Position, pid), errors[pid]
        inner = outer
    return None


def stats(db: Session, user_id: int, rating: int, cfg: PipelineConfig) -> DrillStats:
    rows = db.execute(
        select(DrillItem.critical, DrillItem.said_critical)
        .where(DrillItem.user_id == user_id, DrillItem.answered_at.is_not(None))
        .order_by(DrillItem.id.desc())
        .limit(cfg.drill.recent)
    ).all()

    def rate(critical: bool) -> HitRate:
        said = [r.said_critical == critical for r in rows if r.critical == critical]
        return HitRate(correct=sum(said), shown=len(said))

    return DrillStats(
        critical=rate(True),
        calm=rate(False),
        recent=cfg.drill.recent,
        show_s=cfg.drill.show_s,
        rating=rating,
        critical_min_error=cfg.drill.critical_min_error,
        calm_max_error=cfg.drill.calm_max_error,
    )


@router.get("/criticality")
def read_stats(db: Db, user: CurrentUser, cfg: Cfg) -> DrillStats:
    return stats(db, user.id, user.rating, cfg)


@router.post("/criticality/next")
def next_item(request: Request, db: Db, user: CurrentUser, cfg: Cfg) -> DrillPosition:
    model = cfg.trainer.budget_model
    if model in CATEGORY_MODELS or not stored_ratings(db, model):
        raise HTTPException(503, "The drill needs budgets per position: run scripts/load_app_db.py")
    rng: random.Random = request.app.state.rng
    tc_class = db.get_one(UserSettings, user.id).default_class
    # Not "the other kind if one runs out": the answer would then be known.
    critical = rng.random() < 0.5
    found = pick(
        db, rng, user_id=user.id, rating=user.rating, tc_class=tc_class, critical=critical,
        cfg=cfg,
    )  # fmt: skip
    if found is None:
        raise HTTPException(404, "No unseen positions left for the drill at your rating")
    position, error_rate = found
    item = DrillItem(
        user_id=user.id,
        position_id=position.id,
        rating=user.rating,
        tc_class=tc_class,
        critical=critical,
        error_rate=error_rate,
    )
    db.add(item)
    db.commit()
    return DrillPosition(
        drill_id=item.id,
        fen=position.fen,
        prev_fen=position.prev_fen,
        opp_prev_uci=position.opp_prev_uci,
        move_number=position.move_number,
        side=position.side,
        tc_class=tc_class,
        show_s=cfg.drill.show_s,
    )


@router.post("/criticality/answers")
def answer_item(body: DrillAnswerIn, db: Db, user: CurrentUser, cfg: Cfg) -> DrillResultOut:
    item = db.get(DrillItem, body.drill_id)
    if item is None or item.user_id != user.id:
        raise HTTPException(404, "Unknown position")
    db.execute(  # only the first answer counts
        update(DrillItem)
        .where(DrillItem.id == item.id, DrillItem.answered_at.is_(None))
        .values(
            answered_at=datetime.now(UTC),
            said_critical=body.critical,
            time_ms=body.time_ms,
        )
    )
    db.commit()
    db.refresh(item)
    if (item.said_critical, item.time_ms) != (body.critical, body.time_ms):
        raise HTTPException(409, "This position has already been answered")
    position = db.get_one(Position, item.position_id)
    return DrillResultOut(
        drill_id=item.id,
        correct=item.said_critical == item.critical,
        critical=item.critical,
        error_rate=item.error_rate,
        rating=item.rating,
        category=position.category,
        lines=lines_out(position.fen, position.lines, cfg.acceptability),
        stats=stats(db, user.id, user.rating, cfg),
    )
