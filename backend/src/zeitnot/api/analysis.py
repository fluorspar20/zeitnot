"""Free analysis of any position, for the board shown after an attempt.

The client asks for one level after another (each a larger node budget), so the first
evaluation appears at once and then improves. The hash is kept between searches, so a
deeper level continues from what the previous one found.

This engine is separate from the one that grades moves: grading must stay reproducible
(it clears the hash) and must not wait for an analysis.
"""

from __future__ import annotations

import itertools
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chess
import chess.engine

from zeitnot.api.grading import EngineUnavailableError
from zeitnot.config import AcceptabilityConfig, AnalysisConfig, EngineConfig
from zeitnot.engine.stockfish import new_engine
from zeitnot.engine.winpct import win_pct

log = logging.getLogger(__name__)


class SupersededError(RuntimeError):
    """The same user has asked for another analysis since."""


@dataclass(frozen=True, slots=True)
class AnalysedLine:
    """One engine line; scores from White's point of view, not clipped."""

    cp: int | None  # None if there is a forced mate
    mate: int | None  # moves to mate, negative if Black mates
    white_win_pct: float
    depth: int
    pv: list[chess.Move]


class Analyser(Protocol):
    def analyse(self, owner: int, board: chess.Board, level: int) -> list[AnalysedLine]: ...

    def close(self) -> None: ...


class StockfishAnalyser:
    """One engine process shared by all users; searches run one at a time.

    A new request stops the same user's earlier one, so stepping quickly through moves
    never queues up searches nobody is waiting for. Other users' searches are not touched.
    """

    def __init__(
        self,
        path: Path | None,
        engine_cfg: EngineConfig,
        cfg: AnalysisConfig,
        acc: AcceptabilityConfig,
    ) -> None:
        self._path = path
        self._engine_cfg = engine_cfg
        self._cfg = cfg
        self._acc = acc
        self._engine: chess.engine.SimpleEngine | None = None  # guarded by _search_lock
        self._search_lock = threading.Lock()
        self._state_lock = threading.Lock()  # guards the fields below; never held for long
        self._tickets = itertools.count()
        self._latest: dict[int, int] = {}  # user -> ticket of the newest request
        self._running: tuple[int, chess.engine.SimpleAnalysisResult] | None = None

    def analyse(self, owner: int, board: chess.Board, level: int) -> list[AnalysedLine]:
        if self._path is None:
            raise EngineUnavailableError("Stockfish is not installed")
        with self._state_lock:
            ticket = next(self._tickets)
            self._latest[owner] = ticket
            if self._running is not None and self._running[0] == owner:
                self._running[1].stop()
        with self._search_lock:
            for attempt in (1, 2):
                self._check_current(owner, ticket)
                try:
                    return self._search(owner, ticket, board, self._cfg.nodes[level])
                except (chess.engine.EngineError, OSError) as e:
                    log.warning("analysis engine failed (try %d): %r", attempt, e)
                    self._discard()
        raise EngineUnavailableError("Stockfish failed to analyse the position")

    def _check_current(self, owner: int, ticket: int) -> None:
        with self._state_lock:
            if self._latest[owner] != ticket:
                raise SupersededError("Replaced by a newer analysis")

    def _search(
        self, owner: int, ticket: int, board: chess.Board, nodes: int
    ) -> list[AnalysedLine]:
        assert self._path is not None
        if self._engine is None:
            self._engine = new_engine(self._path, self._engine_cfg)
        with self._engine.analysis(
            board,
            chess.engine.Limit(nodes=nodes),
            multipv=min(self._cfg.lines, board.legal_moves.count()),
        ) as analysis:
            with self._state_lock:
                self._running = (owner, analysis)
                # A newer request may have come before there was anything to stop.
                if self._latest[owner] != ticket:
                    analysis.stop()
            try:
                analysis.wait()
            finally:
                with self._state_lock:
                    self._running = None
            infos = analysis.multipv
        self._check_current(owner, ticket)  # a stopped search is not worth showing
        lines = []
        for info in infos:
            score = info["score"].white()
            lines.append(
                AnalysedLine(
                    cp=score.score(),
                    mate=score.mate(),
                    white_win_pct=win_pct(score, self._acc),
                    depth=info.get("depth", 0),
                    pv=info["pv"],
                )
            )
        return lines

    def _discard(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def close(self) -> None:
        with self._state_lock:
            if self._running is not None:
                self._running[1].stop()
        with self._search_lock:
            self._discard()
