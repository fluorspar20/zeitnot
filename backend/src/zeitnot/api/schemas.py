"""Request and response bodies of the API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from zeitnot.positions.categories import TRAINABLE

Verdict = Literal["best", "acceptable", "inaccurate", "no-move"]
Strictness = Literal["median", "strict"]
Weight = Annotated[float, Field(ge=0, allow_inf_nan=False)]
MAX_TIME_MS = 24 * 3600 * 1000  # sanity bound


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SettingsIn(_In):
    rating: int  # Lichess scale
    target_offset: int
    default_class: str
    strictness: Strictness
    category_mix: dict[str, Weight]  # relative weights; missing categories are off
    continue_after_budget: bool

    @field_validator("category_mix")
    @classmethod
    def _mix(cls, mix: dict[str, float]) -> dict[str, float]:
        if unknown := set(mix) - set(TRAINABLE):
            raise ValueError(f"unknown categories: {sorted(unknown)}")
        if not any(mix.values()):
            raise ValueError("at least one category needs a positive weight")
        return {c: mix.get(c, 0.0) for c in TRAINABLE}


class SettingsLimits(BaseModel):
    """What the settings form may offer."""

    rating_min: int
    rating_max: int
    target_offset_max: int
    target_min: int  # the target is kept inside the range the budgets cover
    target_max: int
    classes: list[str]
    categories: list[str]


class SettingsOut(BaseModel):
    rating: int
    target_offset: int
    target_rating: int
    default_class: str
    strictness: Strictness
    category_mix: dict[str, float]
    continue_after_budget: bool
    limits: SettingsLimits


class NextIn(_In):
    tc_class: str | None = None  # default: the class in the settings


class ServedPosition(BaseModel):
    """What the user may see before moving: nothing about the category or the engine lines."""

    serving_id: int
    fen: str
    prev_fen: str  # before the opponent's last move, to animate it
    opp_prev_uci: str
    move_number: int
    side: Literal["w", "b"]
    tc_class: str
    target_rating: int
    strictness: Strictness
    budget_s: float
    grace_s: float
    continue_after_budget: bool


class AttemptIn(_In):
    serving_id: int
    move_uci: str | None = None  # null: time ran out without a move
    time_ms: int = Field(ge=0, le=MAX_TIME_MS)


class Line(BaseModel):
    uci: str
    san: str
    cp: int | None
    mate: int | None
    win_pct: float
    acceptable: bool


class AnalysisIn(_In):
    fen: str = Field(max_length=100)
    level: int = Field(default=0, ge=0)  # 0 = quickest; ask for the next while not `final`


class AnalysisLine(BaseModel):
    """Scores from White's point of view (unlike `Line`: the side to move alternates here)."""

    uci: str
    san: str
    cp: int | None
    mate: int | None
    white_win_pct: float
    continuation: list[str]  # SAN, after the first move


class AnalysisOut(BaseModel):
    level: int
    final: bool  # there is no deeper level
    depth: int
    lines: list[AnalysisLine]  # best first; empty if the game is over


class HumanMove(BaseModel):
    uci: str
    san: str
    share: float  # of target-rated players, predicted
    acceptable: bool | None  # null: not among the engine's lines, and those are all good


class ClassBudget(BaseModel):
    budget_s: float
    within: bool  # a move was made in this budget (plus the grace period)
    solve_rate: float  # share of target-rated players who find an acceptable move
    sparse: bool  # budget rests on little data


class ResultOut(BaseModel):
    """What is shown after an answer, wherever the position came from."""

    attempt_id: int
    verdict: Verdict
    move_uci: str | None
    move_san: str | None
    played_win_pct: float | None
    loss_win_pct: float | None
    acceptable: bool
    is_best: bool
    graded_by: Literal["lines", "engine"] | None
    time_ms: int
    tc_class: str
    target_rating: int
    within_budget: bool
    budgets: dict[str, ClassBudget]  # per time-control class
    category: str
    phase: str
    lines: list[Line]


class AttemptOut(ResultOut):
    human_moves: list[HumanMove]  # what target-rated players play, most popular first
    source_url: str  # the source game on Lichess, at this position
    source_rating: int
    source_tc_class: str


# --- the user's own games ----------------------------------------------------


class ImportIn(_In):
    username: str = Field(max_length=100)


class ImportOut(BaseModel):
    username: str
    status: Literal["running", "done", "failed"]
    message: str | None  # why it failed
    checked: int  # games looked at
    added: int  # new ones stored
    skipped: dict[str, int]  # reason -> games left out


class AccountOut(BaseModel):
    id: int
    site: str
    username: str


class GameOut(BaseModel):
    id: int
    url: str
    played_at: datetime
    base_s: int
    increment_s: int
    tc_class: str
    rated: bool
    side: Literal["w", "b"]
    rating: int  # the site's own scale, not Lichess
    opponent: str
    opponent_rating: int
    outcome: Literal["win", "loss", "draw"]
    ending: str  # the site's code
    moves: int  # the user's
    clock_left_s: float  # after the user's last move
    longest_think_s: float
    longest_think_move: int  # move number
    status: Literal["pending", "done", "failed"]
    weak_moves: int | None  # moves that lost more than the accepted win%; null until analysed


class GamesOut(BaseModel):
    accounts: list[AccountOut]
    last_import: ImportOut | None
    max_games: int  # per import
    total: int
    pending: int  # still to be analysed
    engine_available: bool
    games: list[GameOut]  # newest first


class MoveReview(BaseModel):
    """One of the user's moves; win% from the user's point of view."""

    category: str
    critical: bool
    typical_s: float  # half of the players at the user's rating find a good move by then
    weak: bool
    verdict: Literal["time-trouble", "rushed", "long-think"] | None
    best_win_pct: float
    played_win_pct: float
    loss_win_pct: float
    lines: list[Line]
    can_practice: bool  # there was something to decide
    mistake_id: int | None  # its card in My Mistakes


class ReviewMove(BaseModel):
    ply: int  # from 1
    uci: str
    san: str
    fen: str  # before the move
    think_s: float
    clock_s: float  # after the move
    review: MoveReview | None  # null for the opponent's moves and until analysed


class ReviewSummary(BaseModel):
    think_s: float
    critical: int
    critical_good: int
    critical_think_s: float
    rushed: int
    rushed_loss: float
    long_thinks: int
    long_extra_s: float
    low_clock_moves: int
    low_clock_loss: float


class ReviewOut(BaseModel):
    game: GameOut
    rating: int  # the user's Lichess-scale rating the typical times are for
    long_think_factor: float
    low_clock_s: float
    moves: list[ReviewMove]
    end_fen: str
    summary: ReviewSummary | None  # null until analysed


# --- my mistakes -------------------------------------------------------------


class MistakeQueue(BaseModel):
    due: int  # to repeat now
    new: int  # never shown, within today's limit
    new_waiting: int  # never shown, all of them
    total: int
    next_due_at: datetime | None  # the next one after those due now
    min_loss: float  # points of winning chance a collected move lost at least
    new_per_day: int


class NextMistakeIn(_In):
    extra: bool = False  # new ones beyond today's limit


class MistakeIn(_In):
    game_id: int
    ply: int


class MistakeOut(BaseModel):
    id: int


class MistakeGame(BaseModel):
    """What happened in the user's game."""

    url: str
    opponent: str
    played_at: datetime
    move_uci: str
    move_san: str
    think_s: float
    loss_win_pct: float


class MistakeResultOut(ResultOut):
    mistake_id: int
    next_in_days: int
    game: MistakeGame
    queue: MistakeQueue


# --- level: ratings measured from attempts -----------------------------------


class MeasuredRating(BaseModel):
    rating: int  # Lichess scale
    low: int  # the true rating lies in low..high about 4 times out of 5
    high: int
    attempts: int


class MeasuredPace(BaseModel):
    """Time needed for a good move, relative to players at the user's rating (1 = the same)."""

    attempts: int  # the latest ones, which count
    needed: int  # attempts before a pace is shown
    ratio: float | None  # null: too few attempts, or too few good moves
    low: float | None
    high: float | None  # null although there is a ratio: no upper limit


class PlacementOut(BaseModel):
    size: int  # positions per session
    done: int  # in the unfinished session; 0 if there is none
    completed: int  # sessions


class LevelOut(BaseModel):
    entered_rating: int  # the one in the settings, which decides the target
    accuracy: MeasuredRating | None  # null without attempts
    pace: dict[str, MeasuredPace]  # per time-control class
    placement: PlacementOut


# --- think or move? ----------------------------------------------------------


class DrillPosition(BaseModel):
    drill_id: int
    fen: str
    prev_fen: str
    opp_prev_uci: str
    move_number: int
    side: Literal["w", "b"]
    tc_class: str
    show_s: float  # the board is hidden after this time


class DrillAnswerIn(_In):
    drill_id: int
    critical: bool  # "slow down"
    time_ms: int = Field(ge=0, le=MAX_TIME_MS)


class HitRate(BaseModel):
    correct: int
    shown: int


class DrillStats(BaseModel):
    """Over the latest `recent` answers."""

    critical: HitRate
    calm: HitRate
    recent: int
    show_s: float
    rating: int  # whose mistakes decide what is critical
    critical_min_error: float
    calm_max_error: float


class DrillResultOut(BaseModel):
    drill_id: int
    correct: bool
    critical: bool
    error_rate: float
    rating: int
    category: str
    lines: list[Line]
    stats: DrillStats
