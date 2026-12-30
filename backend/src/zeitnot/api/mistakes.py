"""My Mistakes: weak moves from the user's own games, trained again with spaced repetition.

A card is a position, not a move: the same opening mistake in five games is one card. Cards
are collected in the background when a game has been analysed, and can be added by hand in
the Time Review. The clock runs as in the Trainer, but the budget is the average for the kind
of position (model M0), because budgets for the exact position exist only for the pool.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import chess
from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import Select, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from zeitnot.api.budgets import category_budgets, target_rating, within_budget
from zeitnot.api.deps import Cfg, CurrentUser, Db, utc
from zeitnot.api.grading import (
    EngineUnavailableError,
    IllegalMoveError,
    MoveEvaluator,
    grade_move,
    lines_out,
    verdict,
)
from zeitnot.api.review import categories, labeled_moves
from zeitnot.api.schemas import (
    AttemptIn,
    ClassBudget,
    MistakeGame,
    MistakeIn,
    MistakeOut,
    MistakeQueue,
    MistakeResultOut,
    NextMistakeIn,
    ServedPosition,
)
from zeitnot.api.srs import START_EASE, Grade, Schedule, next_schedule
from zeitnot.api.tables import Game, GameMove, Mistake, MistakeReview, UserSettings
from zeitnot.config import PipelineConfig
from zeitnot.positions.categories import TRAINABLE
from zeitnot.positions.sampling import position_phase

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

BUDGET_MODEL = "m0"


def now() -> datetime:
    return datetime.now(UTC)


# --- collecting --------------------------------------------------------------


def cards(
    game: Game, rows: list[GameMove], cfg: PipelineConfig, added_by: str = "analysis"
) -> list[Mistake]:
    """Cards for those of the moves that can be trained: there was a decision to make, and
    an opponent's move to show before it."""
    kinds = dict(
        zip([r.ply for r in rows], categories(game.moves, labeled_moves(game, rows), cfg),
            strict=True)
    )  # fmt: skip
    out = []
    board = chess.Board()
    prev_fen = board.fen()
    for ply, uci in enumerate(game.moves, start=1):
        category = kinds.get(ply)
        if ply > 1 and category in TRAINABLE:
            out.append(
                Mistake(
                    user_id=game.user_id,
                    game_id=game.id,
                    ply=ply,
                    position_key=board.epd(),
                    fen=board.fen(),
                    prev_fen=prev_fen,
                    category=category,
                    phase=position_phase(board, ply, cfg.sampling.phase),
                    added_by=added_by,
                    status="active",
                    ease=START_EASE,
                    interval_days=0,
                    repetitions=0,
                )
            )
        prev_fen = board.fen()
        board.push_uci(uci)
    return out


def collect(db: Session, game: Game, cfg: PipelineConfig) -> None:
    """Add the game's mistakes, except in positions the user already has a card for
    (including removed ones)."""
    rows = db.scalars(
        select(GameMove).where(
            GameMove.game_id == game.id, GameMove.loss_win_pct >= cfg.mistakes.min_loss_win_pct
        )
    ).all()
    new = {c.position_key: c for c in cards(game, list(rows), cfg)}
    known = db.scalars(
        select(Mistake.position_key).where(
            Mistake.user_id == game.user_id, Mistake.position_key.in_(list(new))
        )
    ).all()
    db.add_all(c for key, c in new.items() if key not in known)


# --- the queue ---------------------------------------------------------------


def _active(user_id: int) -> Select[tuple[Mistake]]:
    return select(Mistake).where(Mistake.user_id == user_id, Mistake.status == "active")


def _recent(at: datetime, cfg: PipelineConfig) -> datetime:
    """Start of "today". Users' time zones are unknown, so a day is a practice session and
    the hours around it: it ends early enough to practice again the next morning."""
    return at - timedelta(days=1) + timedelta(hours=cfg.mistakes.early_h)


def queue(db: Session, user_id: int, cfg: PipelineConfig) -> MistakeQueue:
    at = now()
    active = _active(user_id).subquery()

    def count(*where: object) -> int:
        return db.scalar(select(func.count()).select_from(active).where(*where)) or 0  # type: ignore[arg-type]

    waiting = count(active.c.introduced_at.is_(None))
    # Removed cards count too: removing one must not make room for another today.
    today = (
        db.scalar(
            select(func.count()).where(
                Mistake.user_id == user_id, Mistake.introduced_at > _recent(at, cfg)
            )
        )
        or 0
    )
    upcoming = db.scalar(select(func.min(active.c.due_at)).where(active.c.due_at > at))
    return MistakeQueue(
        due=count(active.c.due_at <= at),
        new=min(waiting, max(0, cfg.mistakes.new_per_day - today)),
        new_waiting=waiting,
        total=count(),
        next_due_at=utc(upcoming) if upcoming else None,
        min_loss=cfg.mistakes.min_loss_win_pct,
        new_per_day=cfg.mistakes.new_per_day,
    )


def _next_card(db: Session, user_id: int, extra: bool, cfg: PipelineConfig) -> Mistake | None:
    """Reviews first, the longest overdue leading; then new cards: chosen by hand, then from
    the newest games."""
    due = db.scalars(
        _active(user_id).where(Mistake.due_at <= now()).order_by(Mistake.due_at, Mistake.id)
    ).first()
    if due is not None:
        return due
    if not extra and queue(db, user_id, cfg).new == 0:
        return None
    return db.scalars(
        _active(user_id)
        .join(Game, Game.id == Mistake.game_id)
        .where(Mistake.introduced_at.is_(None))
        .order_by((Mistake.added_by == "user").desc(), Game.played_at.desc(), Mistake.ply)
    ).first()


@router.get("/mistakes")
def read_queue(db: Db, user: CurrentUser, cfg: Cfg) -> MistakeQueue:
    return queue(db, user.id, cfg)


@router.post("/mistakes/next")
def next_mistake(body: NextMistakeIn, db: Db, user: CurrentUser, cfg: Cfg) -> ServedPosition:
    card = _next_card(db, user.id, body.extra, cfg)
    if card is None:
        raise HTTPException(404, "Nothing is due right now")
    game = db.get_one(Game, card.game_id)
    settings = db.get_one(UserSettings, user.id)
    target = target_rating(user, settings, cfg)
    budget = category_budgets(db, BUDGET_MODEL, card.category, target).get(game.tc_class)
    if budget is None:
        raise HTTPException(503, "No budgets loaded: run scripts/load_app_db.py first")
    review = MistakeReview(
        mistake_id=card.id,
        user_id=user.id,
        tc_class=game.tc_class,
        target_rating=target,
        budget_model=BUDGET_MODEL,
        strictness=settings.strictness,
        budget_s=budget.seconds(settings.strictness),
    )
    db.add(review)
    db.commit()
    return ServedPosition(
        serving_id=review.id,
        fen=card.fen,
        prev_fen=card.prev_fen,
        opp_prev_uci=game.moves[card.ply - 2],
        move_number=(card.ply + 1) // 2,
        side=game.side,
        tc_class=game.tc_class,
        target_rating=target,
        strictness=review.strictness,
        budget_s=review.budget_s,
        grace_s=cfg.budget.grace_s,
        continue_after_budget=settings.continue_after_budget,
    )


@router.post("/mistakes/reviews")
def answer_mistake(
    body: AttemptIn, request: Request, db: Db, user: CurrentUser, cfg: Cfg
) -> MistakeResultOut:
    review = db.get(MistakeReview, body.serving_id)
    if review is None or review.user_id != user.id:
        raise HTTPException(404, "Unknown serving")
    card = db.get_one(Mistake, review.mistake_id)
    move = db.get_one(GameMove, (card.game_id, card.ply))
    evaluator: MoveEvaluator = request.app.state.evaluator
    # The move from the game keeps the evaluation it was collected for: a new search could
    # disagree with it.
    played = db.get_one(Game, card.game_id).moves[card.ply - 1]
    known = [*move.lines, {"uci": played, "win_pct": move.played_win_pct}]
    grade = None
    if body.move_uci is not None:
        try:
            grade = grade_move(card.fen, body.move_uci, known, evaluator, cfg.acceptability)
        except IllegalMoveError as e:
            raise HTTPException(422, str(e)) from e
        except EngineUnavailableError as e:
            raise HTTPException(503, str(e)) from e
    move_uci = grade.move_uci if grade else None
    good = grade is not None and grade.acceptable
    within = within_budget(move_uci, body.time_ms, review.budget_s, cfg)
    result: Grade = "again" if not good else "good" if within else "hard"
    at = now()
    # Only the first answer counts, also if the same request arrives twice at once.
    first = db.execute(
        update(MistakeReview)
        .where(MistakeReview.id == review.id, MistakeReview.answered_at.is_(None))
        .values(
            answered_at=at,
            time_ms=body.time_ms,
            move_uci=move_uci,
            played_win_pct=grade.played_win_pct if grade else None,
            loss_win_pct=grade.loss_win_pct if grade else None,
            acceptable=good,
            is_best=grade is not None and grade.is_best,
            within_budget=within,
            graded_by=grade.graded_by if grade else None,
            grade=result,
        )
    )
    db.refresh(card)
    if first.rowcount and (card.due_at is None or utc(card.due_at) <= at):  # type: ignore[attr-defined]
        # Not for a card answered ahead of time, e.g. in a second tab.
        s = next_schedule(Schedule(card.ease, card.interval_days, card.repetitions), result)
        card.ease, card.interval_days, card.repetitions = s.ease, s.interval_days, s.repetitions
        card.introduced_at = card.introduced_at or at
        card.due_at = at + timedelta(days=s.interval_days) - timedelta(hours=cfg.mistakes.early_h)
    db.commit()
    db.refresh(review)
    if (review.move_uci, review.time_ms) != (move_uci, body.time_ms):
        raise HTTPException(409, "This position has already been answered")
    return _result_out(db, review, card, move, cfg)


def _result_out(
    db: Session, r: MistakeReview, card: Mistake, move: GameMove, cfg: PipelineConfig
) -> MistakeResultOut:
    game = db.get_one(Game, card.game_id)
    board = chess.Board(card.fen)

    def san(uci: str) -> str:
        return board.san(chess.Move.from_uci(uci))

    budgets = {}
    for tc_class, b in category_budgets(db, r.budget_model, card.category, r.target_rating).items():
        seconds = r.budget_s if tc_class == r.tc_class else b.seconds(r.strictness)
        budgets[tc_class] = ClassBudget(
            budget_s=seconds,
            within=within_budget(r.move_uci, r.time_ms or 0, seconds, cfg),
            solve_rate=b.solve_rate,
            sparse=b.sparse,
        )
    played = game.moves[card.ply - 1]
    return MistakeResultOut(
        attempt_id=r.id,
        verdict=verdict(r.move_uci, bool(r.is_best), bool(r.acceptable)),
        move_uci=r.move_uci,
        move_san=san(r.move_uci) if r.move_uci else None,
        played_win_pct=r.played_win_pct,
        loss_win_pct=r.loss_win_pct,
        acceptable=bool(r.acceptable),
        is_best=bool(r.is_best),
        graded_by=r.graded_by,
        time_ms=r.time_ms or 0,
        tc_class=r.tc_class,
        target_rating=r.target_rating,
        within_budget=bool(r.within_budget),
        budgets={c: budgets[c] for c in cfg.time_controls.supported if c in budgets},
        category=card.category,
        phase=card.phase,
        lines=lines_out(card.fen, move.lines, cfg.acceptability),
        mistake_id=card.id,
        next_in_days=card.interval_days,
        game=MistakeGame(
            url=game.url,
            opponent=game.opponent,
            played_at=utc(game.played_at),
            move_uci=played,
            move_san=san(played),
            think_s=game.think_s[card.ply - 1],
            loss_win_pct=move.loss_win_pct,
        ),
        queue=queue(db, r.user_id, cfg),
    )


# --- by hand -----------------------------------------------------------------


@router.post("/mistakes")
def add_mistake(body: MistakeIn, db: Db, user: CurrentUser, cfg: Cfg) -> MistakeOut:
    """Practice a position from the user's game, whatever was played there."""
    game = db.get(Game, body.game_id)
    row = db.get(GameMove, (body.game_id, body.ply))
    if game is None or game.user_id != user.id or row is None:
        raise HTTPException(404, "Unknown move")
    new = cards(game, [row], cfg, added_by="user")
    if not new:
        raise HTTPException(422, "There is nothing to decide in this position")
    (card,) = new
    same = select(Mistake).where(
        Mistake.user_id == user.id, Mistake.position_key == card.position_key
    )
    stored = db.scalars(same).first()
    if stored is None:
        db.add(card)
        try:
            db.commit()
            return MistakeOut(id=card.id)
        except IntegrityError:  # collected in the background just now
            db.rollback()
            stored = db.scalars(same).one()
    stored.status = "active"
    stored.added_by = "user"
    db.commit()
    return MistakeOut(id=stored.id)


@router.delete("/mistakes/{mistake_id}", status_code=204)
def remove_mistake(mistake_id: int, db: Db, user: CurrentUser) -> None:
    """Stop showing a card. It is kept, so that the next import does not bring it back."""
    card = db.get(Mistake, mistake_id)
    if card is None or card.user_id != user.id:
        raise HTTPException(404, "Unknown mistake")
    card.status = "removed"
    db.commit()
