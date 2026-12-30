"""Endpoints for the user's own games: import, overview, removal."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import delete, func, select, update

from zeitnot.api.deps import Cfg, CurrentUser, Db
from zeitnot.api.importer import GameImporter, ImportRunningError
from zeitnot.api.schemas import AccountOut, GameOut, GamesOut, ImportIn, ImportOut
from zeitnot.api.tables import Game, GameAccount, GameImport, GameMove
from zeitnot.data.chesscom import valid_username

router = APIRouter(prefix="/api")


def _utc(t: datetime) -> datetime:
    """SQLite drops the time zone; without it a browser would read local time."""
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _import_out(job: GameImport) -> ImportOut:
    return ImportOut(
        username=job.username,
        status=job.status,
        message=job.message,
        checked=job.checked,
        added=job.added,
        skipped=job.skipped,
    )


@router.post("/games/import", status_code=202)
def import_games(body: ImportIn, request: Request, user: CurrentUser) -> ImportOut:
    """Start fetching the newest finished games of a Chess.com player in the background."""
    username = body.username.strip()
    if not valid_username(username):
        raise HTTPException(422, "This is not a Chess.com username")
    importer: GameImporter = request.app.state.importer
    try:
        return _import_out(importer.start(user.id, username))
    except ImportRunningError as e:
        raise HTTPException(409, str(e)) from e


def _game_out(game: Game, weak_moves: int) -> GameOut:
    first = 0 if game.side == "w" else 1
    think = game.think_s[first::2]
    longest = max(range(len(think)), key=think.__getitem__)
    return GameOut(
        id=game.id,
        url=game.url,
        played_at=_utc(game.played_at),
        base_s=game.base_s,
        increment_s=game.increment_s,
        tc_class=game.tc_class,
        rated=game.rated,
        side=game.side,
        rating=game.rating,
        opponent=game.opponent,
        opponent_rating=game.opponent_rating,
        outcome=game.outcome,
        ending=game.ending,
        moves=len(think),
        clock_left_s=game.clocks[first::2][-1],
        longest_think_s=think[longest],
        longest_think_move=longest + 1,
        status=game.status,
        weak_moves=weak_moves if game.status == "done" else None,
    )


@router.get("/games")
def list_games(request: Request, db: Db, user: CurrentUser, cfg: Cfg) -> GamesOut:
    tau = cfg.acceptability.tau_win_pct
    # The import and the analysis go on between these queries. Reading them in the order
    # opposite to the work means that "done" is only ever said about rows seen below it.
    job = db.scalars(
        select(GameImport)
        .where(GameImport.user_id == user.id)
        .order_by(GameImport.id.desc())
        .limit(1)
    ).first()
    count_rows = db.execute(
        select(Game.status, func.count()).where(Game.user_id == user.id).group_by(Game.status)
    )
    counts = {status: n for status, n in count_rows}
    games = db.scalars(
        select(Game)
        .where(Game.user_id == user.id)
        .order_by(Game.played_at.desc(), Game.id)
        .limit(cfg.games.list_limit)
    ).all()
    weak_rows = db.execute(
        select(GameMove.game_id, func.count())
        .join(Game, Game.id == GameMove.game_id)
        .where(Game.user_id == user.id, GameMove.loss_win_pct > tau)
        .group_by(GameMove.game_id)
    )
    weak = {game_id: n for game_id, n in weak_rows}
    accounts = db.scalars(
        select(GameAccount).where(GameAccount.user_id == user.id).order_by(GameAccount.id)
    )
    return GamesOut(
        accounts=[AccountOut(id=a.id, site=a.site, username=a.username) for a in accounts],
        last_import=_import_out(job) if job else None,
        max_games=cfg.games.max_games,
        total=sum(counts.values()),
        pending=counts.get("pending", 0),
        engine_available=request.app.state.analyst is not None,
        games=[_game_out(g, weak.get(g.id, 0)) for g in games],
    )


@router.delete("/accounts/{account_id}", status_code=204)
def remove_account(account_id: int, db: Db, user: CurrentUser) -> None:
    """Forget a player name together with all its games and their analysis."""
    account = db.get(GameAccount, account_id)
    if account is None or account.user_id != user.id:
        raise HTTPException(404, "Unknown account")
    running = select(GameImport.id).where(
        GameImport.user_id == user.id,
        GameImport.username == account.username,
        GameImport.status == "running",
    )
    if db.scalar(running) is not None:
        raise HTTPException(409, "Wait until the import has finished")
    games = select(Game.id).where(Game.account_id == account.id)
    # Marking the games first takes the write lock, so the analysis cannot add moves between.
    db.execute(update(Game).where(Game.account_id == account.id).values(status="removed"))
    db.execute(delete(GameMove).where(GameMove.game_id.in_(games)))
    db.execute(delete(Game).where(Game.account_id == account.id))
    db.execute(
        delete(GameImport).where(
            GameImport.user_id == user.id, GameImport.username == account.username
        )
    )
    db.delete(account)
    db.commit()
