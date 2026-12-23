import threading
import time
from collections.abc import Iterator
from pathlib import Path

import chess
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from zeitnot.api.analysis import AnalysedLine, StockfishAnalyser, SupersededError
from zeitnot.api.app import create_app
from zeitnot.api.db import make_engine
from zeitnot.api.grading import EngineUnavailableError
from zeitnot.api.load import ensure_user, migrate
from zeitnot.config import REPO_ROOT, AnalysisConfig, PipelineConfig, Settings
from zeitnot.engine.stockfish import StockfishNotFoundError, find_stockfish

FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
BLACK_MATES = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq g3 0 2"  # 2...Qh4#


class FakeAnalyser:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.error: Exception | None = None

    def analyse(self, owner: int, board: chess.Board, level: int) -> list[AnalysedLine]:
        self.calls.append((board.fen(), level))
        if self.error:
            raise self.error
        pv = [chess.Move.from_uci(m) for m in ("b8c6", "f1b5", "a7a6")]
        return [AnalysedLine(cp=35, mate=None, white_win_pct=53.2, depth=17, pv=pv)]

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")


@pytest.fixture
def analyser() -> FakeAnalyser:
    return FakeAnalyser()


@pytest.fixture
def client(tmp_path: Path, cfg: PipelineConfig, analyser: FakeAnalyser) -> Iterator[TestClient]:
    url = f"sqlite:///{(tmp_path / 'app.db').as_posix()}"
    migrate(url)
    engine = make_engine(url)
    ensure_user(engine, cfg)
    engine.dispose()
    with TestClient(create_app(url=url, cfg=cfg, analyser=analyser)) as c:
        yield c


def test_lines_are_returned_in_san(client: TestClient) -> None:
    r = client.post("/api/analysis", json={"fen": FEN})
    assert r.status_code == 200
    assert r.json() == {
        "level": 0, "final": False, "depth": 17,
        "lines": [{
            "uci": "b8c6", "san": "Nc6", "cp": 35, "mate": None, "white_win_pct": 53.2,
            "continuation": ["Bb5", "a6"],
        }],
    }  # fmt: skip


def test_the_last_level_is_final(client: TestClient, cfg: PipelineConfig) -> None:
    last = len(cfg.analysis.nodes) - 1
    assert client.post("/api/analysis", json={"fen": FEN, "level": last}).json()["final"]
    assert client.post("/api/analysis", json={"fen": FEN, "level": last + 1}).status_code == 422


@pytest.mark.parametrize(
    "fen",
    [
        "nonsense",
        "8/8/8/8/8/8/8/8 w - - 0 1",  # no kings
        "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",  # the side that just moved is in check
        "x" * 200,
    ],
)
def test_impossible_positions_never_reach_the_engine(
    client: TestClient, analyser: FakeAnalyser, fen: str
) -> None:
    assert client.post("/api/analysis", json={"fen": fen}).status_code == 422
    assert analyser.calls == []


def test_finished_games_need_no_engine(client: TestClient, analyser: FakeAnalyser) -> None:
    board = chess.Board(BLACK_MATES)
    board.push_san("Qh4#")
    r = client.post("/api/analysis", json={"fen": board.fen()}).json()
    assert r["final"] and r["lines"] == [] and analyser.calls == []


@pytest.mark.parametrize(
    ("error", "status"), [(SupersededError("newer"), 409), (EngineUnavailableError("none"), 503)]
)
def test_errors(client: TestClient, analyser: FakeAnalyser, error: Exception, status: int) -> None:
    analyser.error = error
    assert client.post("/api/analysis", json={"fen": FEN}).status_code == status


def test_levels_must_increase() -> None:
    with pytest.raises(ValidationError):
        AnalysisConfig(lines=3, nodes=[100, 100], pv_moves=6)


# --- real engine -------------------------------------------------------------


def make_analyser(cfg: PipelineConfig, nodes: list[int]) -> StockfishAnalyser:
    try:
        path = find_stockfish(Settings(_env_file=None))
    except StockfishNotFoundError as e:
        pytest.skip(str(e))
    analysis = cfg.analysis.model_copy(update={"nodes": nodes})
    return StockfishAnalyser(path, cfg.engine, analysis, cfg.acceptability)


@pytest.mark.engine
def test_scores_are_from_whites_side_and_the_engine_recovers(cfg: PipelineConfig) -> None:
    an = make_analyser(cfg, [20_000])
    try:
        best = an.analyse(1, chess.Board(BLACK_MATES), 0)[0]
        assert best.pv[0].uci() == "d8h4" and best.mate == -1 and best.white_win_pct < 5
        assert len(an.analyse(1, chess.Board(FEN), 0)) == cfg.analysis.lines
        an._engine.close()  # engine dies: the next request starts a new one
        assert an.analyse(1, chess.Board(BLACK_MATES), 0)[0].mate == -1
    finally:
        an.close()


@pytest.mark.engine
def test_a_newer_request_stops_only_the_same_users_search(cfg: PipelineConfig) -> None:
    # Level 1 would run for hours, so the test can only finish if searches are stopped.
    an = make_analyser(cfg, [20_000, 10**12])
    outcome: dict[str, object] = {}

    def endless(name: str) -> None:
        try:
            outcome[name] = an.analyse(1, chess.Board(FEN), 1)
        except SupersededError as e:
            outcome[name] = e

    def quick(name: str, owner: int) -> None:
        outcome[name] = an.analyse(owner, chess.Board(FEN), 0)

    first = threading.Thread(target=endless, args=("first",), daemon=True)
    other = threading.Thread(target=quick, args=("other", 2), daemon=True)
    try:
        first.start()
        deadline = time.monotonic() + 10
        while an._running is None and time.monotonic() < deadline:
            time.sleep(0.01)
        other.start()
        other.join(0.5)
        assert first.is_alive() and other.is_alive()  # another user waits, does not interrupt
        quick("newer", 1)
        first.join(10)
        other.join(10)
        assert isinstance(outcome["first"], SupersededError)
        assert outcome["newer"] and outcome["other"]
    finally:
        an.close()


def test_missing_engine_is_reported(cfg: PipelineConfig) -> None:
    an = StockfishAnalyser(None, cfg.engine, cfg.analysis, cfg.acceptability)
    with pytest.raises(EngineUnavailableError):
        an.analyse(1, chess.Board(FEN), 0)
