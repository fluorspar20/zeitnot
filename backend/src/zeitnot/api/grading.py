"""Grading a move: from the stored engine lines if possible, else with a live search.

The live search uses the same node budget as the labels of the training data, but starts
with an empty hash, while the labels searched the played move right after the multi-PV
search. Evaluations therefore differ slightly: about 93-95% of verdicts agree, and both
agree equally often with a much deeper search. The rest are moves close to the threshold.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import chess
import chess.engine

from zeitnot.api.schemas import Line, Verdict
from zeitnot.config import AcceptabilityConfig, EngineConfig
from zeitnot.engine.stockfish import new_engine
from zeitnot.engine.winpct import is_acceptable, move_loss, win_pct

log = logging.getLogger(__name__)


class IllegalMoveError(ValueError):
    pass


class EngineUnavailableError(RuntimeError):
    pass


class MoveEvaluator(Protocol):
    def win_pct(self, board: chess.Board, move: chess.Move) -> float: ...

    def close(self) -> None: ...


class StockfishEvaluator:
    """One long-lived engine process, started on first use and shared under a lock."""

    def __init__(
        self, path: Path | None, engine_cfg: EngineConfig, acc: AcceptabilityConfig
    ) -> None:
        self._path = path
        self._engine_cfg = engine_cfg
        self._acc = acc
        self._engine: chess.engine.SimpleEngine | None = None
        self._lock = threading.Lock()

    def _search(self, board: chess.Board, move: chess.Move) -> float:
        if self._path is None:
            raise EngineUnavailableError("Stockfish is not installed")
        if self._engine is None:
            self._engine = new_engine(self._path, self._engine_cfg)
        info = self._engine.analyse(
            board,
            chess.engine.Limit(nodes=self._engine_cfg.played_move_nodes),
            root_moves=[move],
            game=object(),  # new game: clears the hash, so the verdict is reproducible
        )
        return win_pct(info["score"].pov(board.turn), self._acc)

    def win_pct(self, board: chess.Board, move: chess.Move) -> float:
        with self._lock:
            for attempt in (1, 2):
                try:
                    return self._search(board, move)
                except (chess.engine.EngineError, OSError) as e:
                    log.warning("engine failed (try %d): %r", attempt, e)
                    self._discard()
            raise EngineUnavailableError("Stockfish failed to evaluate the move")

    def _discard(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def close(self) -> None:
        with self._lock:
            self._discard()


@dataclass(frozen=True, slots=True)
class Grade:
    move_uci: str
    played_win_pct: float
    loss_win_pct: float
    acceptable: bool
    is_best: bool
    graded_by: str  # "lines" | "engine"


def parse_move(board: chess.Board, uci: str) -> chess.Move:
    try:
        move = board.parse_uci(uci)
    except ValueError as e:
        raise IllegalMoveError(f"illegal move {uci!r}") from e
    if not move:  # UCI's null move "0000" parses without an error
        raise IllegalMoveError("passing is not a move")
    return move


def grade_move(
    fen: str,
    uci: str,
    lines: list[dict[str, Any]],
    evaluator: MoveEvaluator,
    acc: AcceptabilityConfig,
) -> Grade:
    """Grade a move against the stored lines (sorted best first)."""
    board = chess.Board(fen)
    move = parse_move(board, uci)
    best = lines[0]
    stored = next((line for line in lines if line["uci"] == move.uci()), None)
    played = stored["win_pct"] if stored else evaluator.win_pct(board, move)
    loss = move_loss(best["win_pct"], played)
    return Grade(
        move_uci=move.uci(),
        played_win_pct=played,
        loss_win_pct=loss,
        acceptable=is_acceptable(loss, acc),
        is_best=move.uci() == best["uci"],
        graded_by="lines" if stored else "engine",
    )


def verdict(move_uci: str | None, is_best: bool, acceptable: bool) -> Verdict:
    if move_uci is None:
        return "no-move"
    if is_best:
        return "best"
    return "acceptable" if acceptable else "inaccurate"


def lines_out(fen: str, lines: list[dict[str, Any]], acc: AcceptabilityConfig) -> list[Line]:
    """Stored engine lines (best first) for display."""
    board = chess.Board(fen)
    best = lines[0]["win_pct"]
    return [
        Line(
            **line,
            san=board.san(chess.Move.from_uci(line["uci"])),
            acceptable=is_acceptable(best - line["win_pct"], acc),
        )
        for line in lines
    ]
