"""Background import of a player's games.

All imports share one thread: the sites ask for serial requests, whoever they are for.
Games are stored month by month, so the first ones can be shown and analysed early.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from zeitnot.api.tables import Game, GameAccount, GameImport
from zeitnot.config import PipelineConfig
from zeitnot.data.chesscom import SITE, ImportFailedError, parse_game

log = logging.getLogger(__name__)


class ImportRunningError(RuntimeError):
    pass


class GameSource(Protocol):
    def months(self, username: str) -> list[tuple[str, str]]: ...

    def games(self, username: str, year: str, month: str) -> list[dict[str, Any]]: ...


class GameImporter:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        cfg: PipelineConfig,
        source: GameSource,
        on_added: Callable[[], None],
    ) -> None:
        self._sessions = sessions
        self._cfg = cfg
        self._source = source
        self._on_added = on_added
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="game-import")

    def recover(self) -> None:
        """Imports that were running when the app stopped will not continue."""
        with self._sessions.begin() as db:
            db.execute(
                update(GameImport)
                .where(GameImport.status == "running")
                .values(status="failed", message="Interrupted. Start the import again.")
            )

    def start(self, user_id: int, username: str) -> GameImport:
        with self._lock, self._sessions.begin() as db:
            running = select(GameImport.id).where(
                GameImport.user_id == user_id, GameImport.status == "running"
            )
            if db.scalar(running) is not None:
                raise ImportRunningError("An import is already running")
            job = GameImport(
                user_id=user_id, site=SITE, username=username.lower(), status="running",
                checked=0, added=0, skipped={},
            )  # fmt: skip
            db.add(job)
            db.flush()
        self._pool.submit(self._run, job.id)
        return job

    def _run(self, job_id: int) -> None:
        try:
            self._import(job_id)
            result = {"status": "done", "message": None}
        except ImportFailedError as e:
            result = {"status": "failed", "message": str(e)}
        except Exception:
            log.exception("import %d failed", job_id)
            result = {"status": "failed", "message": "The import failed unexpectedly."}
        with self._sessions.begin() as db:
            db.execute(
                update(GameImport)
                .where(GameImport.id == job_id)
                .values(**result, finished_at=datetime.now(UTC))
            )

    def _import(self, job_id: int) -> None:
        with self._sessions() as db:
            job = db.get_one(GameImport, job_id)
        limits = self._cfg.games
        kept = 0  # suitable games seen, new or not: the newest `max_games` are wanted
        for year, month in self._source.months(job.username)[: limits.max_months]:
            if self._stop.is_set():
                raise ImportFailedError("Interrupted. Start the import again.")
            raw_games = self._source.games(job.username, year, month)
            games, skipped, checked = [], Counter[str](), 0
            for raw in raw_games:
                if kept == limits.max_games:
                    break
                checked += 1
                game = parse_game(raw, job.username, self._cfg.time_controls, limits.min_plies)
                if isinstance(game, str):
                    skipped[game] += 1
                else:
                    games.append(game)
                    kept += 1
            with self._sessions.begin() as db:
                account = self._account(db, job)
                known = set(
                    db.scalars(select(Game.site_game_id).where(Game.account_id == account.id))
                )
                new = [g for g in games if g.site_game_id not in known]
                db.add_all(
                    Game(user_id=job.user_id, account_id=account.id, status="pending", **asdict(g))
                    for g in new
                )
                row = db.get_one(GameImport, job_id)
                row.checked += checked
                row.added += len(new)
                row.skipped = dict(Counter(row.skipped) + skipped)
            if new:
                self._on_added()
            if kept == limits.max_games:
                return

    @staticmethod
    def _account(db: Session, job: GameImport) -> GameAccount:
        account = db.scalars(
            select(GameAccount).where(
                GameAccount.user_id == job.user_id,
                GameAccount.site == job.site,
                GameAccount.username == job.username,
            )
        ).first()
        if account is None:
            account = GameAccount(user_id=job.user_id, site=job.site, username=job.username)
            db.add(account)
            db.flush()
        return account

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
