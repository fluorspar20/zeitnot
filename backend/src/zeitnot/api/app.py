"""The Trainer API.

Endpoints are plain functions (not ``async``): FastAPI runs them in a thread pool, so a
grading search does not block other requests.
"""

from __future__ import annotations

import logging
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import chess
from fastapi import APIRouter, FastAPI, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from zeitnot.api.analysis import AnalysedLine, Analyser, StockfishAnalyser, SupersededError
from zeitnot.api.budgets import budgets_at, budgets_loaded, human_shares
from zeitnot.api.db import make_engine, session_factory
from zeitnot.api.deps import Cfg, CurrentUser, Db
from zeitnot.api.game_analysis import GameAnalyst, MoveLabeler, StockfishLabeler
from zeitnot.api.games import router as games_router
from zeitnot.api.grading import (
    EngineUnavailableError,
    IllegalMoveError,
    MoveEvaluator,
    StockfishEvaluator,
    grade_move,
)
from zeitnot.api.importer import GameImporter, GameSource
from zeitnot.api.schemas import (
    AnalysisIn,
    AnalysisLine,
    AnalysisOut,
    AttemptIn,
    AttemptOut,
    ClassBudget,
    HumanMove,
    Line,
    NextIn,
    ServedPosition,
    SettingsIn,
    SettingsLimits,
    SettingsOut,
)
from zeitnot.api.selection import pick_position
from zeitnot.api.tables import Attempt, Position, Serving, User, UserSettings
from zeitnot.config import PipelineConfig, get_settings
from zeitnot.data.chesscom import ChessComClient
from zeitnot.engine.stockfish import StockfishNotFoundError, find_stockfish
from zeitnot.positions.categories import TRAINABLE

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


# --- settings ----------------------------------------------------------------


def target_rating(user: User, settings: UserSettings, cfg: PipelineConfig) -> int:
    """Rating + offset, kept inside the range the budgets cover."""
    grid = cfg.budget.rating_grid
    return max(grid.min, min(grid.max, user.rating + settings.target_offset))


def _settings_out(user: User, settings: UserSettings, cfg: PipelineConfig) -> SettingsOut:
    return SettingsOut(
        rating=user.rating,
        target_offset=settings.target_offset,
        target_rating=target_rating(user, settings, cfg),
        default_class=settings.default_class,
        strictness=settings.strictness,
        category_mix=settings.category_mix,
        continue_after_budget=settings.continue_after_budget,
        limits=SettingsLimits(
            rating_min=cfg.filter.min_elo,
            rating_max=cfg.filter.max_elo,
            target_offset_max=cfg.trainer.max_target_offset,
            target_min=cfg.budget.rating_grid.min,
            target_max=cfg.budget.rating_grid.max,
            classes=list(cfg.time_controls.supported),
            categories=TRAINABLE,
        ),
    )


def _check_class(tc_class: str, cfg: PipelineConfig) -> None:
    if tc_class not in cfg.time_controls.supported:
        raise HTTPException(422, f"unsupported time-control class {tc_class!r}")


@router.get("/settings")
def read_settings(db: Db, user: CurrentUser, cfg: Cfg) -> SettingsOut:
    return _settings_out(user, db.get_one(UserSettings, user.id), cfg)


@router.put("/settings")
def write_settings(body: SettingsIn, db: Db, user: CurrentUser, cfg: Cfg) -> SettingsOut:
    _check_class(body.default_class, cfg)
    if not cfg.filter.min_elo <= body.rating <= cfg.filter.max_elo:
        raise HTTPException(
            422, f"rating must be between {cfg.filter.min_elo} and {cfg.filter.max_elo}"
        )
    if not 0 <= body.target_offset <= cfg.trainer.max_target_offset:
        raise HTTPException(
            422, f"target_offset must be between 0 and {cfg.trainer.max_target_offset}"
        )
    settings = db.get_one(UserSettings, user.id)
    user.rating = body.rating
    for name, value in body.model_dump(exclude={"rating"}).items():
        setattr(settings, name, value)
    db.commit()
    return _settings_out(user, settings, cfg)


# --- trainer -----------------------------------------------------------------


@router.post("/positions/next")
def next_position(
    body: NextIn, request: Request, db: Db, user: CurrentUser, cfg: Cfg
) -> ServedPosition:
    """Draw a position and record the serving. POST, because every call has that effect."""
    settings = db.get_one(UserSettings, user.id)
    tc_class = body.tc_class or settings.default_class
    _check_class(tc_class, cfg)
    if not budgets_loaded(db, cfg.trainer.budget_model):
        raise HTTPException(503, "No budgets loaded: run scripts/load_app_db.py first")
    target = target_rating(user, settings, cfg)
    pick = pick_position(
        db,
        request.app.state.rng,
        user_id=user.id,
        target=target,
        tc_class=tc_class,
        model=cfg.trainer.budget_model,
        mix=settings.category_mix,
        window=cfg.target.source_rating_window,
        min_candidates=cfg.trainer.min_candidates,
        max_half_width=cfg.filter.max_elo - cfg.filter.min_elo,
    )
    if pick is None:
        raise HTTPException(
            404, "No unseen positions left for this category mix at your target rating"
        )
    position = pick.position
    budget = budgets_at(db, cfg.trainer.budget_model, position, target).get(tc_class)
    if budget is None:
        raise HTTPException(503, f"No budget for {position.category} in {tc_class}")
    serving = Serving(
        user_id=user.id,
        position_id=position.id,
        tc_class=tc_class,
        target_rating=target,
        budget_model=cfg.trainer.budget_model,
        strictness=settings.strictness,
        budget_s=budget.seconds(settings.strictness),
        mode="mix",
        propensity=pick.propensity,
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
        strictness=serving.strictness,
        budget_s=serving.budget_s,
        grace_s=cfg.budget.grace_s,
        continue_after_budget=settings.continue_after_budget,
    )


def _within(move_uci: str | None, time_ms: int, budget_s: float, cfg: PipelineConfig) -> bool:
    return move_uci is not None and time_ms / 1000 <= budget_s + cfg.budget.grace_s


def _find_attempt(db: Session, serving_id: int) -> Attempt | None:
    return db.scalars(select(Attempt).where(Attempt.serving_id == serving_id)).first()


def _replay(attempt: Attempt, body: AttemptIn, move_uci: str | None) -> Attempt:
    """A resent request gets the stored result; a different answer is refused."""
    if (attempt.move_uci, attempt.time_ms) != (move_uci, body.time_ms):
        raise HTTPException(409, "This position has already been answered")
    return attempt


@router.post("/attempts")
def submit_attempt(
    body: AttemptIn, request: Request, db: Db, user: CurrentUser, cfg: Cfg
) -> AttemptOut:
    serving = db.get(Serving, body.serving_id)
    if serving is None or serving.user_id != user.id:
        raise HTTPException(404, "Unknown serving")
    position = db.get_one(Position, serving.position_id)

    grade = None
    if body.move_uci is not None:
        evaluator: MoveEvaluator = request.app.state.evaluator
        try:
            grade = grade_move(
                position.fen, body.move_uci, position.lines, evaluator, cfg.acceptability
            )
        except IllegalMoveError as e:
            raise HTTPException(422, str(e)) from e
        except EngineUnavailableError as e:
            raise HTTPException(503, str(e)) from e
    move_uci = grade.move_uci if grade else None

    attempt = _find_attempt(db, serving.id)
    if attempt is not None:
        return _attempt_out(db, _replay(attempt, body, move_uci), position, cfg)
    attempt = Attempt(
        serving_id=serving.id,
        user_id=user.id,
        position_id=position.id,
        tc_class=serving.tc_class,
        target_rating=serving.target_rating,
        budget_model=serving.budget_model,
        strictness=serving.strictness,
        budget_s=serving.budget_s,
        time_ms=body.time_ms,
        move_uci=move_uci,
        played_win_pct=grade.played_win_pct if grade else None,
        loss_win_pct=grade.loss_win_pct if grade else None,
        acceptable=grade is not None and grade.acceptable,
        is_best=grade is not None and grade.is_best,
        within_budget=_within(move_uci, body.time_ms, serving.budget_s, cfg),
        graded_by=grade.graded_by if grade else None,
        mode=serving.mode,
        propensity=serving.propensity,
    )
    db.add(attempt)
    try:
        db.commit()
    except IntegrityError:  # the same request arrived twice at once; the other one won
        db.rollback()
        stored = _find_attempt(db, body.serving_id)
        if stored is None:
            raise
        attempt = _replay(stored, body, move_uci)
    return _attempt_out(db, attempt, position, cfg)


def _verdict(attempt: Attempt) -> str:
    if attempt.move_uci is None:
        return "no-move"
    if attempt.is_best:
        return "best"
    return "acceptable" if attempt.acceptable else "inaccurate"


def _human_moves(
    db: Session, attempt: Attempt, position: Position, cfg: PipelineConfig
) -> list[HumanMove]:
    """The most popular moves at the target rating, and always the user's own if known."""
    board = chess.Board(position.fen)
    best = position.lines[0]["win_pct"]
    tau = cfg.acceptability.tau_win_pct
    good = {x["uci"]: best - x["win_pct"] <= tau for x in position.lines}
    # Lines are sorted, so if the last one is not good enough, no unlisted move is.
    unlisted = None if all(good.values()) else False
    if attempt.move_uci:
        good[attempt.move_uci] = attempt.acceptable
    shares = human_shares(db, position.id, attempt.target_rating)
    shown = list(shares)[: cfg.trainer.human_moves_shown]
    if attempt.move_uci in shares and attempt.move_uci not in shown:
        shown.append(attempt.move_uci)
    return [
        HumanMove(
            uci=uci,
            san=board.san(chess.Move.from_uci(uci)),
            share=shares[uci],
            acceptable=good.get(uci, unlisted),
        )
        for uci in shown
    ]


def _attempt_out(
    db: Session, attempt: Attempt, position: Position, cfg: PipelineConfig
) -> AttemptOut:
    board = chess.Board(position.fen)

    def san(uci: str) -> str:
        return board.san(chess.Move.from_uci(uci))

    budgets = {}
    table = budgets_at(db, attempt.budget_model, position, attempt.target_rating)
    for tc_class in cfg.time_controls.supported:
        if (b := table.get(tc_class)) is None:
            continue
        # The class being trained keeps the budget the user was shown.
        served = tc_class == attempt.tc_class
        seconds = attempt.budget_s if served else b.seconds(attempt.strictness)
        budgets[tc_class] = ClassBudget(
            budget_s=seconds,
            within=_within(attempt.move_uci, attempt.time_ms, seconds, cfg),
            solve_rate=b.solve_rate,
            sparse=b.sparse,
        )
    best = position.lines[0]["win_pct"]
    ply = 2 * (position.move_number - 1) + (position.side == "b")
    return AttemptOut(
        attempt_id=attempt.id,
        verdict=_verdict(attempt),
        move_uci=attempt.move_uci,
        move_san=san(attempt.move_uci) if attempt.move_uci else None,
        played_win_pct=attempt.played_win_pct,
        loss_win_pct=attempt.loss_win_pct,
        acceptable=attempt.acceptable,
        is_best=attempt.is_best,
        graded_by=attempt.graded_by,
        time_ms=attempt.time_ms,
        tc_class=attempt.tc_class,
        target_rating=attempt.target_rating,
        within_budget=attempt.within_budget,
        budgets=budgets,
        category=position.category,
        phase=position.phase,
        lines=[
            Line(
                **line,
                san=san(line["uci"]),
                acceptable=best - line["win_pct"] <= cfg.acceptability.tau_win_pct,
            )
            for line in position.lines
        ],
        human_moves=_human_moves(db, attempt, position, cfg),
        source_url=f"https://lichess.org/{position.source_game_id}#{ply}",
        source_rating=position.source_rating,
        source_tc_class=position.source_tc_class,
    )


# --- analysis ----------------------------------------------------------------


def _analysis_board(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise HTTPException(422, "Not a valid position") from e
    if not board.is_valid():  # Stockfish can crash on impossible positions
        raise HTTPException(422, "Not a valid position")
    return board


def _analysis_line(board: chess.Board, line: AnalysedLine, pv_moves: int) -> AnalysisLine:
    board = board.copy(stack=False)
    sans = []
    for move in line.pv[:pv_moves]:
        sans.append(board.san(move))
        board.push(move)
    return AnalysisLine(
        uci=line.pv[0].uci(),
        san=sans[0],
        cp=line.cp,
        mate=line.mate,
        white_win_pct=line.white_win_pct,
        continuation=sans[1:],
    )


@router.post("/analysis")
def analyse_position(
    body: AnalysisIn, request: Request, user: CurrentUser, cfg: Cfg
) -> AnalysisOut:
    """Evaluate a position. Stores nothing; a newer request of the same user stops this one."""
    levels = len(cfg.analysis.nodes)
    if body.level >= levels:
        raise HTTPException(422, f"level must be below {levels}")
    board = _analysis_board(body.fen)
    if not any(board.legal_moves):
        return AnalysisOut(level=body.level, final=True, depth=0, lines=[])
    analyser: Analyser = request.app.state.analyser
    try:
        lines = analyser.analyse(user.id, board, body.level)
    except SupersededError as e:
        raise HTTPException(409, str(e)) from e
    except EngineUnavailableError as e:
        raise HTTPException(503, str(e)) from e
    return AnalysisOut(
        level=body.level,
        final=body.level == levels - 1,
        depth=lines[0].depth,
        lines=[_analysis_line(board, line, cfg.analysis.pv_moves) for line in lines],
    )


# --- application -------------------------------------------------------------


def create_app(
    *,
    url: str | None = None,
    cfg: PipelineConfig | None = None,
    evaluator: MoveEvaluator | None = None,
    analyser: Analyser | None = None,
    rng: random.Random | None = None,
    source: GameSource | None = None,
    labeler: MoveLabeler | None = None,
) -> FastAPI:
    """Build the app; the arguments replace the defaults in tests."""
    settings = get_settings()
    cfg = cfg or settings.load_pipeline()
    try:
        path = find_stockfish(settings)
    except StockfishNotFoundError as e:
        log.warning("%s; no analysis, and only the stored engine lines can be graded", e)
        path = None
    evaluator = evaluator or StockfishEvaluator(path, cfg.engine, cfg.acceptability)
    analyser = analyser or StockfishAnalyser(path, cfg.engine, cfg.analysis, cfg.acceptability)
    engine = make_engine(url or str(settings.database_url))
    factory = session_factory(engine)
    if labeler is None and path is not None:
        labeler = StockfishLabeler(path, cfg)
    analyst = GameAnalyst(factory, cfg, labeler) if labeler else None
    importer = GameImporter(
        factory,
        cfg,
        source or ChessComClient(cfg.games),
        on_added=analyst.wake if analyst else lambda: None,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        importer.recover()
        if analyst:
            analyst.start()  # continues with games left over from the last run
        yield
        importer.close()
        if analyst:
            analyst.close()
        evaluator.close()
        analyser.close()
        engine.dispose()

    app = FastAPI(title="Zeitnot", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.sessions = factory
    app.state.evaluator = evaluator
    app.state.analyser = analyser
    app.state.rng = rng or random.Random()  # unseeded: a restart must not repeat the same draws
    app.state.importer = importer
    app.state.analyst = analyst
    app.include_router(router)
    app.include_router(games_router)
    return app
