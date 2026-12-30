import gzip
import io
import json
import urllib.error
from email.message import Message
from typing import Any

import pytest

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.data import chesscom
from zeitnot.data.chesscom import (
    ChessComClient,
    ImportFailedError,
    PlayerNotFoundError,
    parse_game,
    parse_time_control,
    thinking_times,
    valid_username,
)
from zeitnot.data.clocks import TimeControl

CFG = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# 3+2. White thinks 1.5, 5, 0 s and Black 0.4, 12.3, 2 s (clock after = before - time + 2).
PGN = """[Event "Live Chess"]
[Result "{result}"]

1. e4 {{[%clk 0:03:00.5]}} 1... e5 {{[%clk 0:03:01.6]}} 2. Nf3 {{[%clk 0:02:57.5]}} \
2... Nc6 {{[%clk 0:02:51.3]}} 3. Bb5 {{[%clk 0:02:59.5]}} 3... a6 {{[%clk 0:02:51.3]}} {result}
"""


def raw(**changes: Any) -> dict[str, Any]:
    game = {
        "uuid": "u1", "url": "https://www.chess.com/game/live/1", "end_time": 1796096798,
        "time_control": "180+2", "rules": "chess", "rated": True, "initial_setup": START,
        "white": {"username": "Anna", "rating": 1510, "result": "win"},
        "black": {"username": "Ben", "rating": 1490, "result": "timeout"},
        "pgn": PGN.format(result="1-0"),
    }  # fmt: skip
    return {**game, **changes}


def parse(game: dict[str, Any], username: str = "anna", min_plies: int = 2) -> Any:
    return parse_game(game, username, CFG.time_controls, min_plies)


def test_time_controls() -> None:
    assert parse_time_control("600") == TimeControl(600, 0)
    assert parse_time_control("180+2") == TimeControl(180, 2)
    assert parse_time_control("1/259200") is None


def test_the_clock_runs_from_the_first_move() -> None:
    game = parse(raw())
    assert game.think_s == [1.5, 0.4, 5.0, 12.3, 0.0, 2.0]
    assert game.moves == ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
    # A first move that takes half of the time is a slow move, not a halved clock.
    assert thinking_times([90.0, 180.0, 80.0], TimeControl(180, 0)) == [90.0, 0.0, 10.0]


@pytest.mark.parametrize(
    ("name", "white", "black", "expected"),
    [
        ("ANNA", "win", "timeout", ("w", "win", "timeout", "Ben", 1510)),
        ("ben", "win", "timeout", ("b", "loss", "timeout", "Anna", 1490)),
        ("ben", "repetition", "repetition", ("b", "draw", "repetition", "Anna", 1490)),
        ("anna", "timevsinsufficient", "timevsinsufficient",
         ("w", "draw", "timevsinsufficient", "Ben", 1510)),
    ],
)  # fmt: skip
def test_the_game_is_seen_from_the_players_side(
    name: str, white: str, black: str, expected: tuple
) -> None:
    game = parse(
        raw(
            white={"username": "Anna", "rating": 1510, "result": white},
            black={"username": "Ben", "rating": 1490, "result": black},
        ),
        name,
    )
    assert (game.side, game.outcome, game.ending, game.opponent, game.rating) == expected


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"rules": "chess960"}, "variant"),
        ({"initial_setup": START.replace("rnbq", "bnrq")}, "variant"),
        ({"time_control": "60"}, "time_control"),
        ({"time_control": "1/86400"}, "time_control"),
        ({"pgn": "1. e4 e5 2. Nf3 Nc6 *"}, "no_clocks"),
        ({"pgn": "1. e4 {[%clk 0:03:00]} *"}, "too_short"),
        ({"pgn": ""}, "unreadable"),
        ({"pgn": "1. e4 e5 2. Ke4 *"}, "unreadable"),
        ({"white": {}}, "unreadable"),
    ],
)
def test_unsuitable_games_are_left_out_with_a_reason(changes: dict, reason: str) -> None:
    assert parse(raw(**changes)) == reason


def test_games_of_somebody_else_are_refused() -> None:
    assert parse(raw(), "carl") == "unreadable"


def test_classes_follow_lichess() -> None:
    # 5+5 is blitz on Chess.com, but 300 + 40 * 5 = 500 s is rapid on Lichess.
    assert parse(raw(time_control="300+5")).tc_class == "rapid"


def test_usernames_cannot_change_the_request() -> None:
    assert valid_username("Some_Player-1")
    for bad in ("", "a", "../x", "a/b", "a b", "a?b", "é1", "x" * 31, "ab\n"):
        assert not valid_username(bad)


# --- requests ----------------------------------------------------------------


class Response(io.BytesIO):
    def __init__(self, body: bytes, **headers: str) -> None:
        super().__init__(body)
        self.headers = headers


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch):
    """Answers for urlopen, in order; a number is an HTTP error."""
    answers: list[Any] = []
    asked: list[str] = []

    def urlopen(request: Any, timeout: float) -> Response:
        asked.append(request.full_url)
        a = answers.pop(0)
        if isinstance(a, int):
            raise urllib.error.HTTPError(request.full_url, a, "", Message(), None)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(chesscom.urllib.request, "urlopen", urlopen)
    return answers, asked


def test_months_and_games_come_newest_first(web) -> None:
    answers, asked = web
    base = "https://api.chess.com/pub/player/anna/games"
    archive = {"archives": [f"{base}/2025/12", f"{base}/2026/02", "https://evil.example/x"]}
    games = {"games": [{"end_time": 1}, {"end_time": 3}, {"end_time": 2}]}
    answers += [
        Response(json.dumps(archive).encode()),
        Response(gzip.compress(json.dumps(games).encode()), **{"Content-Encoding": "gzip"}),
    ]
    client = ChessComClient(CFG.games)
    assert client.months("Anna") == [("2026", "02"), ("2025", "12")]
    assert [g["end_time"] for g in client.games("Anna", "2026", "02")] == [3, 2, 1]
    assert asked == [f"{base}/archives", f"{base}/2026/02"]


def test_temporary_failures_are_retried_with_growing_waits(web) -> None:
    answers, _ = web
    waits: list[float] = []
    answers += [429, 503, TimeoutError(), Response(b'{"archives": []}')]
    assert ChessComClient(CFG.games, sleep=waits.append).months("anna") == []
    w = CFG.games.retry_wait_s
    assert waits == [w, 2 * w, 4 * w]


def test_lasting_failures_are_explained(web) -> None:
    answers, asked = web
    client = ChessComClient(CFG.games, sleep=lambda _: None)
    answers += [404]
    with pytest.raises(PlayerNotFoundError):
        client.months("nobody")
    assert len(asked) == 1  # asking again would not help
    answers += [429] * (CFG.games.retries + 1)
    with pytest.raises(ImportFailedError, match="could not be reached"):
        client.months("anna")
