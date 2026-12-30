"""Time Review: how a player spent the clock in one game, compared with what mattered.

A position is *critical* if the game is still open and only one or two moves are good (the
Trainer's tactical, defensive and only-move categories). The yardstick for thinking time is
the category budget of model M0 at the user's own rating: the time by which half of those
players find a good move in that kind of position. It needs no human-move model, so it is
available for any position, but it is an average over a kind of position.

Each move gets at most one verdict:

- ``time-trouble``: a weak move with hardly any clock left. Being quick was no choice there.
- ``rushed``: a weak move in a critical position, played faster than the yardstick.
- ``long-think``: several times the yardstick in a position that was not critical. Half of
  all players take longer than a median, so merely exceeding it is normal.

All of this is hindsight: during the game nobody is told that a position is calm.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import chess
import polars as pl

from zeitnot.api.tables import Game, GameMove
from zeitnot.config import PipelineConfig
from zeitnot.engine.winpct import is_acceptable
from zeitnot.positions.categories import category_expr
from zeitnot.positions.sampling import position_phase

SHARP = {"tactical", "defensive", "only-move"}
Verdict = Literal["time-trouble", "rushed", "long-think"]


@dataclass(frozen=True, slots=True)
class LabeledMove:
    """One of the user's moves with its engine label."""

    ply: int  # from 1
    think_s: float
    clock_before_s: float
    lines: list[dict[str, Any]]
    best_win_pct: float
    loss_win_pct: float


@dataclass(frozen=True, slots=True)
class ReviewedMove:
    ply: int
    category: str
    critical: bool
    typical_s: float
    weak: bool
    low_clock: bool
    verdict: Verdict | None


@dataclass(frozen=True, slots=True)
class Summary:
    think_s: float
    critical: int
    critical_good: int  # critical positions in which a good move was played
    critical_think_s: float
    rushed: int
    rushed_loss: float  # winning chance lost by them, in points
    long_thinks: int
    long_extra_s: float  # their time beyond the yardstick
    low_clock_moves: int
    low_clock_loss: float  # lost by weak moves in time trouble


def clocks_before(clocks: list[float], base_s: float) -> list[float]:
    """The mover's clock when each position appeared."""
    return [clocks[i - 2] if i >= 2 else float(base_s) for i in range(len(clocks))]


def labeled_moves(game: Game, rows: Iterable[GameMove]) -> list[LabeledMove]:
    before = clocks_before(game.clocks, game.base_s)
    return [
        LabeledMove(
            ply=m.ply,
            think_s=game.think_s[m.ply - 1],
            clock_before_s=before[m.ply - 1],
            lines=m.lines,
            best_win_pct=m.best_win_pct,
            loss_win_pct=m.loss_win_pct,
        )
        for m in rows
    ]


def categories(moves: list[str], labeled: list[LabeledMove], cfg: PipelineConfig) -> list[str]:
    """The same rules as for the Trainer's positions."""
    board = chess.Board()
    boards = [board]
    captures = [False]  # did the move before this position capture?
    for uci in moves:
        move = chess.Move.from_uci(uci)
        captures.append(board.is_capture(move))
        board = board.copy(stack=False)
        board.push(move)
        boards.append(board)
    rows = []
    for m in labeled:
        i = m.ply - 1
        rows.append(
            {
                "n_acceptable_lines": sum(
                    is_acceptable(m.best_win_pct - x["win_pct"], cfg.acceptability) for x in m.lines
                ),
                "n_legal_moves": boards[i].legal_moves.count(),
                "best_win_pct": m.best_win_pct,
                "phase": position_phase(boards[i], m.ply, cfg.sampling.phase),
                "opp_prev_was_capture": captures[i],
                "opp_prev_uci": moves[i - 1] if i else None,
                "best_uci": m.lines[0]["uci"],
            }
        )
    if not rows:
        return []
    frame = pl.DataFrame(rows, schema_overrides={"opp_prev_uci": pl.String})
    return frame.select(category_expr(cfg.categories).cast(pl.String)).to_series().to_list()


def review(
    moves: list[str],
    labeled: list[LabeledMove],
    tc_class: str,
    typical: dict[str, float],
    cfg: PipelineConfig,
) -> list[ReviewedMove]:
    """``typical``: seconds per trainable category. Positions without a decision (a forced
    move or an obvious recapture) have no budget; the class minimum stands in."""
    least = cfg.budget.clip_s[tc_class].min  # type: ignore[index]
    decisive = cfg.sampling.decisive_win_pct
    low_clock_s = cfg.clock.low_clock_s[tc_class]  # type: ignore[index]
    out = []
    for m, category in zip(labeled, categories(moves, labeled, cfg), strict=True):
        is_open = 100 - decisive < m.best_win_pct < decisive
        critical = is_open and category in SHARP
        typical_s = typical.get(category, least)
        weak = not is_acceptable(m.loss_win_pct, cfg.acceptability)
        low_clock = m.clock_before_s < low_clock_s
        verdict: Verdict | None = None
        if weak and low_clock:
            verdict = "time-trouble"
        elif weak and critical and m.think_s < typical_s:
            verdict = "rushed"
        elif not critical and m.think_s > cfg.review.long_think_factor * typical_s:
            verdict = "long-think"
        out.append(ReviewedMove(m.ply, category, critical, typical_s, weak, low_clock, verdict))
    return out


def summarize(labeled: list[LabeledMove], reviewed: list[ReviewedMove]) -> Summary:
    pairs = list(zip(labeled, reviewed, strict=True))
    critical = [(m, r) for m, r in pairs if r.critical]

    def having(verdict: Verdict) -> list[tuple[LabeledMove, ReviewedMove]]:
        return [(m, r) for m, r in pairs if r.verdict == verdict]

    return Summary(
        think_s=sum(m.think_s for m in labeled),
        critical=len(critical),
        critical_good=sum(not r.weak for _, r in critical),
        critical_think_s=sum(m.think_s for m, _ in critical),
        rushed=len(having("rushed")),
        rushed_loss=sum(m.loss_win_pct for m, _ in having("rushed")),
        long_thinks=len(having("long-think")),
        long_extra_s=sum(m.think_s - r.typical_s for m, r in having("long-think")),
        low_clock_moves=sum(r.low_clock for r in reviewed),
        low_clock_loss=sum(m.loss_win_pct for m, _ in having("time-trouble")),
    )
