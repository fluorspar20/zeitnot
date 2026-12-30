"""Finished games of one player from Chess.com's public API.

Checked against the documentation and real samples (2026-12-30):

- ``/player/{name}/games/archives`` lists the months with games, oldest first;
  ``/player/{name}/games/{YYYY}/{MM}`` holds the games that ended in that month, oldest
  first. Live games appear only once finished. The data may lag by 12 to 24 hours.
- Requests must be made one after another; parallel ones can be answered with 429.
- ``time_control`` is ``"600"`` without an increment, ``"180+2"`` with one and
  ``"1/259200"`` for daily games.
- ``%clk`` is the mover's clock after the move, increment included, in tenths of a second.
  Unlike on Lichess the clock already runs before each side's first move, so every move
  has a thinking time. There is no berserk, and clocks are never topped up.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import chess
import chess.pgn

from zeitnot.config import GamesConfig, TcClass, TimeControlConfig
from zeitnot.data.clocks import TimeControl, read_clocks

log = logging.getLogger(__name__)

SITE = "chess.com"
API = "https://api.chess.com/pub"
_USERNAME = re.compile(r"[A-Za-z0-9_-]{2,30}")
_TC = re.compile(r"(\d+)(?:\+(\d+))?")
_MONTH = re.compile(r"/games/(\d{4})/(\d{2})$")
_START = chess.STARTING_FEN.split()[0]


class ImportFailedError(RuntimeError):
    """The message is meant for the user."""


class PlayerNotFoundError(ImportFailedError):
    pass


def valid_username(name: str) -> bool:
    return _USERNAME.fullmatch(name) is not None


# --- client ------------------------------------------------------------------


class ChessComClient:
    """Plain, serial requests. Callers must not use one client from several threads."""

    def __init__(self, cfg: GamesConfig, sleep: Callable[[float], None] = time.sleep) -> None:
        self._cfg = cfg
        self._sleep = sleep

    def _get(self, path: str) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{API}{path}",
            headers={"User-Agent": self._cfg.user_agent, "Accept-Encoding": "gzip"},
        )
        for attempt in range(self._cfg.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self._cfg.timeout_s) as r:
                    body = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    return json.loads(body)
            except urllib.error.HTTPError as e:
                if e.code in (404, 410):
                    raise PlayerNotFoundError("Chess.com has no player with this name") from e
                if e.code != 429 and e.code < 500:
                    raise ImportFailedError(f"Chess.com refused the request ({e.code})") from e
                log.warning("chess.com answered %d (try %d)", e.code, attempt + 1)
            except (OSError, ValueError, EOFError) as e:  # network, or an unreadable answer
                log.warning("chess.com request failed (try %d): %r", attempt + 1, e)
            if attempt < self._cfg.retries:
                self._sleep(self._cfg.retry_wait_s * 2**attempt)
        raise ImportFailedError("Chess.com could not be reached. Try again later.")

    def months(self, username: str) -> list[tuple[str, str]]:
        """(year, month) of every month with games, newest first."""
        urls = self._get(f"/player/{username.lower()}/games/archives").get("archives", [])
        found = [m.groups() for u in urls if (m := _MONTH.search(u))]
        return sorted(found, reverse=True)  # type: ignore[arg-type]

    def games(self, username: str, year: str, month: str) -> list[dict[str, Any]]:
        """The month's games, newest first."""
        path = f"/player/{username.lower()}/games/{year}/{month}"
        games = self._get(path).get("games", [])
        return sorted(games, key=lambda g: g.get("end_time", 0), reverse=True)


# --- one game ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImportedGame:
    site_game_id: str
    url: str
    played_at: datetime  # when it ended
    base_s: int
    increment_s: int
    tc_class: TcClass
    rated: bool
    side: Literal["w", "b"]  # the player's side
    rating: int  # the site's own scale
    opponent: str
    opponent_rating: int
    outcome: Literal["win", "loss", "draw"]
    ending: str  # the site's code, e.g. "timeout", "resigned", "repetition"
    moves: list[str]  # UCI
    clocks: list[float]  # mover's clock after each move
    think_s: list[float]  # thinking time of each move


def parse_time_control(text: str) -> TimeControl | None:
    """``"600"`` or ``"180+2"``; None for daily games."""
    m = _TC.fullmatch(text.strip())
    return TimeControl(int(m.group(1)), int(m.group(2) or 0)) if m else None


def thinking_times(clocks: list[float], tc: TimeControl) -> list[float]:
    last = [float(tc.base_s)] * 2
    times = []
    for i, clock in enumerate(clocks):
        times.append(round(max(last[i % 2] - clock + tc.increment_s, 0.0), 1))
        last[i % 2] = clock
    return times


def parse_game(
    raw: dict[str, Any], username: str, tcs: TimeControlConfig, min_plies: int
) -> ImportedGame | str:
    """The game as we store it, or the reason why it is left out."""
    if raw.get("rules") != "chess":
        return "variant"
    tc = parse_time_control(raw.get("time_control", ""))
    tc_class = tcs.classify(tc.base_s, tc.increment_s) if tc else None
    if tc is None or tc_class not in tcs.supported:
        return "time_control"
    if raw.get("initial_setup", _START).split(" ")[0] != _START:
        return "variant"
    game = chess.pgn.read_game(io.StringIO(raw.get("pgn", "")))
    if game is None or game.errors:
        return "unreadable"
    moves = [m.uci() for m in game.mainline_moves()]
    if len(moves) < min_plies:
        return "too_short"
    clocks = read_clocks(game)
    if clocks is None:
        return "no_clocks"
    try:
        white, black = raw["white"], raw["black"]
        names = [p["username"].lower() for p in (white, black)]
        if username.lower() not in names:
            return "unreadable"
        is_white = names[0] == username.lower()
        me, opponent = (white, black) if is_white else (black, white)
        # The winner's code is just "win"; the loser's, or either in a draw, says how it ended.
        if me["result"] == "win":
            outcome, ending = "win", opponent["result"]
        else:
            outcome = "loss" if opponent["result"] == "win" else "draw"
            ending = me["result"]
        return ImportedGame(
            site_game_id=str(raw.get("uuid") or raw["url"]),
            url=raw["url"],
            played_at=datetime.fromtimestamp(raw["end_time"], UTC),
            base_s=tc.base_s,
            increment_s=tc.increment_s,
            tc_class=tc_class,
            rated=bool(raw.get("rated")),
            side="w" if is_white else "b",
            rating=int(me["rating"]),
            opponent=opponent["username"],
            opponent_rating=int(opponent["rating"]),
            outcome=outcome,  # type: ignore[arg-type]
            ending=ending,
            moves=moves,
            clocks=clocks,
            think_s=thinking_times(clocks, tc),
        )
    except (KeyError, TypeError, ValueError):
        return "unreadable"
