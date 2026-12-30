"""Background engine analysis of imported games, newest first.

Every move of the user is labeled exactly like the training data (same function, same node
budget, cleared hash), so "a good move" means the same here as in the Trainer. The
opponent's moves need no search of their own: their effect is the difference between the
evaluation after one of the user's moves and before the next.

The moves of one game are spread over several single-thread engines, so the newest game is
ready first. Results are stored per game; an interrupted game is analysed again.
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import chess
import chess.engine
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from zeitnot.api.mistakes import collect
from zeitnot.api.tables import Game, GameMove
from zeitnot.config import PipelineConfig
from zeitnot.engine.stockfish import new_engine
from zeitnot.positions.labeling import label_position

log = logging.getLogger(__name__)


class MoveLabeler(Protocol):
    """Labels one position and the move played in it; must be safe to call from threads."""

    def label(self, fen: str, played_uci: str) -> dict[str, Any]: ...

    def release(self) -> None:
        """Nothing to do for now: free the engines."""


class StockfishLabeler:
    def __init__(self, path: Path, cfg: PipelineConfig) -> None:
        self._path = path
        self._cfg = cfg
        self._idle: queue.SimpleQueue[chess.engine.SimpleEngine] = queue.SimpleQueue()

    def label(self, fen: str, played_uci: str) -> dict[str, Any]:
        for attempt in (1, 2):
            try:
                engine = self._idle.get_nowait()
            except queue.Empty:
                engine = new_engine(self._path, self._cfg.engine)
            try:
                label = label_position(
                    engine, fen, [played_uci], self._cfg.engine, self._cfg.acceptability
                )
            except (chess.engine.EngineError, OSError) as e:
                engine.close()
                if attempt == 2:
                    raise
                log.warning("engine failed, trying again: %r", e)
            except BaseException:
                engine.close()
                raise
            else:
                self._idle.put(engine)
                return label
        raise AssertionError("unreachable")

    def release(self) -> None:
        while True:
            try:
                self._idle.get_nowait().close()
            except queue.Empty:
                return


def user_positions(moves: list[str], side: str) -> list[tuple[int, str, str]]:
    """(ply, FEN before the move, move) for every move of one side; plies count from 1."""
    board = chess.Board()
    out = []
    for ply, uci in enumerate(moves, start=1):
        if (ply % 2 == 1) == (side == "w"):
            out.append((ply, board.fen(), uci))
        board.push_uci(uci)
    return out


class GameAnalyst:
    def __init__(
        self, sessions: sessionmaker[Session], cfg: PipelineConfig, labeler: MoveLabeler
    ) -> None:
        self._sessions = sessions
        self._cfg = cfg
        self._workers = cfg.games.workers
        self._labeler = labeler
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="game-analysis", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def wake(self) -> None:
        """New games may be waiting."""
        self._wake.set()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join()

    def _loop(self) -> None:
        with ThreadPoolExecutor(self._workers, thread_name_prefix="game-analysis") as pool:
            while not self._stop.is_set():
                self._wake.clear()  # before looking, so that no wake-up can be missed
                try:
                    busy = self._collect_next() or self._analyse_next(pool)
                except Exception:
                    log.exception("game analysis failed")
                    busy = False  # e.g. the database is locked: wait before trying again
                    self._wake.wait(5)
                    continue
                if not busy:
                    self._labeler.release()
                    self._wake.wait()
        self._labeler.release()

    def _collect_next(self) -> bool:
        """Turn the mistakes of one analysed game into cards (My Mistakes)."""
        with self._sessions.begin() as db:
            game = db.scalars(
                select(Game)
                .where(Game.status == "done", Game.mistakes_collected.is_(False))
                .order_by(Game.played_at.desc(), Game.id)  # the newest game keeps the card
                .limit(1)
            ).first()
            if game is None:
                return False
            game.mistakes_collected = True
            with db.no_autoflush:
                try:
                    collect(db, game, self._cfg)
                except (ValueError, KeyError, IndexError):  # one bad game must not stop the rest
                    log.exception("could not collect the mistakes of game %d", game.id)
        return True

    def _analyse_next(self, pool: ThreadPoolExecutor) -> bool:
        with self._sessions() as db:
            game = db.scalars(
                select(Game)
                .where(Game.status == "pending")
                .order_by(Game.played_at.desc(), Game.id)
                .limit(1)
            ).first()
        if game is None:
            return False
        positions = user_positions(game.moves, game.side)
        rows: list[GameMove] | None
        try:
            labels = list(pool.map(self._label, positions))
            if any(x is None for x in labels):
                return False  # shutting down; the game stays pending
            rows = [
                GameMove(
                    game_id=game.id,
                    ply=ply,
                    lines=label["lines"],
                    best_win_pct=label["best_win_pct"],
                    played_win_pct=label["played"][0]["win_pct"],
                    loss_win_pct=label["played"][0]["loss_win_pct"],
                )
                for (ply, _, _), label in zip(positions, labels, strict=True)
                if label is not None
            ]
        except Exception:
            log.exception("could not analyse game %d", game.id)
            rows = None
        with self._sessions.begin() as db:
            stored = db.get(Game, game.id)
            if stored is not None:  # its account may have been removed meanwhile
                stored.status = "failed" if rows is None else "done"
                db.add_all(rows or [])
        return True

    def _label(self, position: tuple[int, str, str]) -> dict[str, Any] | None:
        if self._stop.is_set():
            return None
        return self._labeler.label(position[1], position[2])
