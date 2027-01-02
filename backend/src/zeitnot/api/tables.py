"""App database tables (SQLAlchemy ORM). Change them only together with an Alembic migration."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar

from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, UniqueConstraint, false
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {
        dict[str, Any]: JSON,
        list[dict[str, Any]]: JSON,
        list[int]: JSON,
        list[float]: JSON,
        list[str]: JSON,
    }


class User(Base):
    """Single user in v1, but every user-owned row carries user_id."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    rating: Mapped[int]  # Lichess scale; entered by the user or the default
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class UserSettings(Base):
    __tablename__ = "user_settings"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    target_offset: Mapped[int]
    default_class: Mapped[str] = mapped_column(String(20))
    strictness: Mapped[str] = mapped_column(String(10))  # "median" | "strict"
    category_mix: Mapped[dict[str, Any]]  # category -> relative weight
    continue_after_budget: Mapped[bool]
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )


class Position(Base):
    """A servable position from the offline pool. Never deleted (attempts refer to it)."""

    __tablename__ = "positions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    fen: Mapped[str] = mapped_column(String(100))
    prev_fen: Mapped[str] = mapped_column(String(100))  # before the opponent's last move
    opp_prev_uci: Mapped[str] = mapped_column(String(5))
    category: Mapped[str] = mapped_column(String(20))
    phase: Mapped[str] = mapped_column(String(12))
    move_number: Mapped[int]
    side: Mapped[str] = mapped_column(String(1))
    best_uci: Mapped[str] = mapped_column(String(5))
    best_win_pct: Mapped[float]
    lines: Mapped[list[dict[str, Any]]]  # engine candidates: uci, cp, mate, win_pct
    n_acceptable_lines: Mapped[int]
    gap_1_2: Mapped[float | None]
    source_game_id: Mapped[str] = mapped_column(String(16))
    source_month: Mapped[str] = mapped_column(String(7))
    source_tc_class: Mapped[str] = mapped_column(String(20))
    source_rating: Mapped[int]
    active: Mapped[bool] = mapped_column(default=True)

    __table_args__ = (Index("ix_positions_serving", "active", "category", "source_rating", "id"),)


class CategoryBudget(Base):
    """Budgets that depend on the category, not the individual position (model M0)."""

    __tablename__ = "category_budgets"

    model: Mapped[str] = mapped_column(String(20), primary_key=True)
    tc_class: Mapped[str] = mapped_column(String(20), primary_key=True)
    category: Mapped[str] = mapped_column(String(20), primary_key=True)
    rating: Mapped[int] = mapped_column(primary_key=True)
    budget_s: Mapped[float]
    budget_strict_s: Mapped[float]
    p_inf: Mapped[float]
    sparse: Mapped[bool]


class StoredGrid(Base):
    """The ratings that lists of per-rating values refer to, per source (e.g. "m2")."""

    __tablename__ = "rating_grids"

    name: Mapped[str] = mapped_column(String(20), primary_key=True)
    ratings: Mapped[list[int]]


class BudgetLoad(Base):
    """When which version of a model's budgets was loaded. Together with the time of a
    serving this tells which registered version its budget came from."""

    __tablename__ = "budget_loads"

    id: Mapped[int] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column(String(20))
    version: Mapped[str | None] = mapped_column(String(40))  # null: not a registry file
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class PositionBudget(Base):
    """Budgets of a single position; the lists run over the model's rating grid.

    Solve rates never fall with rating, so the ratings for which a position is neither too
    hard nor too easy form one range. It is empty (from > to) for unsuitable positions.
    """

    __tablename__ = "position_budgets"

    model: Mapped[str] = mapped_column(String(20), primary_key=True)
    position_id: Mapped[str] = mapped_column(ForeignKey("positions.id"), primary_key=True)
    tc_class: Mapped[str] = mapped_column(String(20), primary_key=True)
    budget_s: Mapped[list[float]]
    budget_strict_s: Mapped[list[float]]
    solve_rate: Mapped[list[float]]
    eligible_from: Mapped[int]
    eligible_to: Mapped[int]

    # Covers the filter for the next position, so that it never reads the long rows.
    __table_args__ = (
        Index(
            "ix_position_budgets_eligible",
            "model", "tc_class", "position_id", "eligible_from", "eligible_to",
        ),
    )  # fmt: skip


class PositionMoves(Base):
    """What humans play in a position: move -> share per rating of the "human" grid."""

    __tablename__ = "position_moves"

    position_id: Mapped[str] = mapped_column(ForeignKey("positions.id"), primary_key=True)
    shares: Mapped[dict[str, Any]]


class Serving(Base):
    """A position handed to the user, with the terms of the attempt fixed at that moment.

    The selection probability can only be computed when the position is drawn, and the
    budget must not change if settings are edited mid-attempt, so the server records both
    here instead of trusting the client to send them back. A serving without an attempt
    is a position the user saw and abandoned.
    """

    __tablename__ = "servings"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    position_id: Mapped[str] = mapped_column(ForeignKey("positions.id"))
    tc_class: Mapped[str] = mapped_column(String(20))
    target_rating: Mapped[int]
    budget_model: Mapped[str] = mapped_column(String(20))
    strictness: Mapped[str] = mapped_column(String(10))
    budget_s: Mapped[float]
    mode: Mapped[str] = mapped_column(String(20))
    # Probability that the serving rule picked this position; 0 if the rule has no known one
    # (mode "placement"), so leave those out when reweighting by 1 / propensity.
    propensity: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    __table_args__ = (Index("ix_servings_seen", "user_id", "position_id"),)


class Attempt(Base):
    """The outcome of a serving. The serving's terms are copied so analysis needs no join.

    ``move_uci`` and the grading columns are null when time ran out without a move.
    """

    __tablename__ = "attempts"

    id: Mapped[int] = mapped_column(primary_key=True)
    serving_id: Mapped[int] = mapped_column(ForeignKey("servings.id"), unique=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    position_id: Mapped[str] = mapped_column(ForeignKey("positions.id"), index=True)
    tc_class: Mapped[str] = mapped_column(String(20))
    target_rating: Mapped[int]
    budget_model: Mapped[str] = mapped_column(String(20))
    strictness: Mapped[str] = mapped_column(String(10))
    budget_s: Mapped[float]
    time_ms: Mapped[int]
    move_uci: Mapped[str | None] = mapped_column(String(5))
    played_win_pct: Mapped[float | None]
    loss_win_pct: Mapped[float | None]
    acceptable: Mapped[bool]
    is_best: Mapped[bool]
    within_budget: Mapped[bool]
    graded_by: Mapped[str | None] = mapped_column(String(10))  # "lines" | "engine"
    mode: Mapped[str] = mapped_column(String(20))
    propensity: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class GameAccount(Base):
    """A player name on a chess site whose games a user has imported."""

    __tablename__ = "game_accounts"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    site: Mapped[str] = mapped_column(String(20))
    username: Mapped[str] = mapped_column(String(30))  # lower case
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    __table_args__ = (UniqueConstraint("user_id", "site", "username", name="uq_game_accounts"),)


class GameImport(Base):
    """One run of the import, for showing its progress and outcome."""

    __tablename__ = "game_imports"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    site: Mapped[str] = mapped_column(String(20))
    username: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(10))  # "running" | "done" | "failed"
    message: Mapped[str | None] = mapped_column(String(200))
    checked: Mapped[int]  # games looked at
    added: Mapped[int]
    skipped: Mapped[dict[str, Any]]  # reason -> number of games
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Game(Base):
    """An imported game from the user's side of the board.

    Thinking times are stored because the rule for deriving them from the clocks differs
    between sites. Ratings are the site's own and shown only.
    """

    __tablename__ = "games"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    account_id: Mapped[int] = mapped_column(ForeignKey("game_accounts.id"))
    site_game_id: Mapped[str] = mapped_column(String(100))
    url: Mapped[str] = mapped_column(String(200))
    played_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    base_s: Mapped[int]
    increment_s: Mapped[int]
    tc_class: Mapped[str] = mapped_column(String(20))  # our classes (Lichess convention)
    rated: Mapped[bool]
    side: Mapped[str] = mapped_column(String(1))
    rating: Mapped[int]
    opponent: Mapped[str] = mapped_column(String(30))
    opponent_rating: Mapped[int]
    outcome: Mapped[str] = mapped_column(String(5))  # "win" | "loss" | "draw"
    ending: Mapped[str] = mapped_column(String(30))
    moves: Mapped[list[str]]  # UCI, from the normal starting position
    clocks: Mapped[list[float]]
    think_s: Mapped[list[float]]
    status: Mapped[str] = mapped_column(String(10))  # analysis: "pending" | "done" | "failed"
    mistakes_collected: Mapped[bool] = mapped_column(default=False, server_default=false())

    __table_args__ = (
        UniqueConstraint("account_id", "site_game_id", name="uq_games_site"),
        Index("ix_games_user", "user_id", "played_at"),
        Index("ix_games_status", "status", "played_at"),
    )


class GameMove(Base):
    """Engine label of one of the user's moves, win% from the user's point of view."""

    __tablename__ = "game_moves"

    game_id: Mapped[int] = mapped_column(ForeignKey("games.id"), primary_key=True)
    ply: Mapped[int] = mapped_column(primary_key=True)  # from 1
    lines: Mapped[list[dict[str, Any]]]  # best first: uci, cp, mate, win_pct
    best_win_pct: Mapped[float]
    played_win_pct: Mapped[float]
    loss_win_pct: Mapped[float]


class Mistake(Base):
    """A position from the user's games to train again: a card for spaced repetition.

    One card per position, however many games it occurred in; ``game_id`` and ``ply`` name
    the first of them seen, whose engine lines are used.
    """

    __tablename__ = "mistakes"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    game_id: Mapped[int] = mapped_column(ForeignKey("games.id"), index=True)
    ply: Mapped[int]  # from 1
    position_key: Mapped[str] = mapped_column(String(100))  # FEN without the move counters
    fen: Mapped[str] = mapped_column(String(100))
    prev_fen: Mapped[str] = mapped_column(String(100))  # before the opponent's last move
    category: Mapped[str] = mapped_column(String(20))
    phase: Mapped[str] = mapped_column(String(12))
    added_by: Mapped[str] = mapped_column(String(10))  # "analysis" | "user"
    status: Mapped[str] = mapped_column(String(10))  # "active" | "removed"
    ease: Mapped[float]
    interval_days: Mapped[int]
    repetitions: Mapped[int]
    introduced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # null: new
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # null: new
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    __table_args__ = (
        UniqueConstraint("user_id", "position_key", name="uq_mistakes_position"),
        Index("ix_mistakes_due", "user_id", "status", "due_at"),
    )


class MistakeReview(Base):
    """A card shown to the user, with its terms fixed then; answered or abandoned (nulls)."""

    __tablename__ = "mistake_reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    mistake_id: Mapped[int] = mapped_column(ForeignKey("mistakes.id"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    tc_class: Mapped[str] = mapped_column(String(20))
    target_rating: Mapped[int]
    budget_model: Mapped[str] = mapped_column(String(20))
    strictness: Mapped[str] = mapped_column(String(10))
    budget_s: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    time_ms: Mapped[int | None]
    move_uci: Mapped[str | None] = mapped_column(String(5))
    played_win_pct: Mapped[float | None]
    loss_win_pct: Mapped[float | None]
    acceptable: Mapped[bool | None]
    is_best: Mapped[bool | None]
    within_budget: Mapped[bool | None]
    graded_by: Mapped[str | None] = mapped_column(String(10))
    grade: Mapped[str | None] = mapped_column(String(10))  # "again" | "hard" | "good"


class DrillItem(Base):
    """A position shown in the drill "Think or move?", with the right answer fixed then.
    Without an answer (nulls) the user left; the position still counts as seen."""

    __tablename__ = "drill_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    position_id: Mapped[str] = mapped_column(ForeignKey("positions.id"))
    rating: Mapped[int]  # the user's own: whose errors count
    tc_class: Mapped[str] = mapped_column(String(20))
    critical: Mapped[bool]
    error_rate: Mapped[float]  # share of players at this rating without a good move
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    said_critical: Mapped[bool | None]
    time_ms: Mapped[int | None]

    __table_args__ = (Index("ix_drill_items_seen", "user_id", "position_id"),)
