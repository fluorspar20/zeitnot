import pytest

from zeitnot.api.review import LabeledMove, categories, clocks_before, review, summarize
from zeitnot.config import REPO_ROOT, PipelineConfig

CFG = PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")
TYPICAL = {
    "tactical": 15.0, "defensive": 13.0, "only-move": 14.0,
    "endgame": 6.0, "many-good-moves": 8.0, "quiet": 10.0,
}  # fmt: skip
# 1.e4 d5 2.exd5 Qxd5 3.Nc3
MOVES = ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3"]


def lines(*wins: float, first: str = "b1c3") -> list[dict]:
    ucis = [first, "g1f3", "d2d4", "f1e2", "a2a3"]
    return [
        {"uci": u, "cp": 0, "mate": None, "win_pct": w} for u, w in zip(ucis, wins, strict=False)
    ]


def move(
    think: float, loss: float = 0.0, wins: tuple[float, ...] = (55, 40, 39, 38, 37),
    ply: int = 5, clock: float = 300.0,
) -> LabeledMove:  # fmt: skip
    return LabeledMove(ply, think, clock, lines(*wins), wins[0], loss)


def judge(m: LabeledMove) -> tuple[str, bool, str | None]:
    (r,) = review(MOVES, [m], "rapid", TYPICAL, CFG)
    return r.category, r.critical, r.verdict


CALM = (55, 54, 53, 52, 51)


@pytest.mark.parametrize(
    ("m", "expected"),
    [
        (move(5, loss=20), ("only-move", True, "rushed")),
        (move(20, loss=20), ("only-move", True, None)),  # took the time, still went wrong
        (move(5, loss=5), ("only-move", True, None)),  # exactly tau is still good
        (move(60), ("only-move", True, None)),  # a long think is right here
        (move(23, wins=CALM), ("many-good-moves", False, None)),  # above the median only
        (move(25, wins=CALM), ("many-good-moves", False, "long-think")),
        (move(1, loss=20, wins=CALM), ("many-good-moves", False, None)),
        # Won already: few good moves on paper, but nothing is at stake.
        (move(5, loss=20, wins=(97, 85, 84, 83, 82)), ("tactical", False, None)),
        # In time trouble, playing fast was not a choice.
        (move(2, loss=20, clock=15), ("only-move", True, "time-trouble")),
        (move(2, loss=0, clock=15), ("only-move", True, None)),
    ],
)
def test_verdicts(m: LabeledMove, expected: tuple) -> None:
    assert judge(m) == expected


def test_recaptures_and_forced_moves_are_not_critical() -> None:
    # Before 2...Qxd5 White has just captured on d5, and only taking back is good.
    m = LabeledMove(4, 9.5, 300, lines(50, 30, 29, first="d8d5"), 50, 0)
    (r,) = review(MOVES, [m], "rapid", TYPICAL, CFG)
    assert (r.category, r.critical) == ("recapture", False)
    assert r.typical_s == CFG.budget.clip_s["rapid"].min and r.verdict == "long-think"


def test_clocks_before_each_move() -> None:
    assert clocks_before([178.0, 179.0, 170.0, 160.0, 150.0], 180) == [180, 180, 178, 179, 170]


def test_summary() -> None:
    labeled = [move(5, loss=20), move(60), move(38, wins=CALM), move(2, loss=30, clock=15)]
    s = summarize(labeled, review(MOVES, labeled, "rapid", TYPICAL, CFG))
    assert (s.think_s, s.critical, s.critical_good, s.critical_think_s) == (105, 3, 1, 67)
    assert (s.rushed, s.rushed_loss) == (1, 20)
    assert (s.long_thinks, s.long_extra_s) == (1, 30)
    assert (s.low_clock_moves, s.low_clock_loss) == (1, 30)


def test_nothing_analysed_yet() -> None:
    assert categories(MOVES, [], CFG) == [] and review(MOVES, [], "rapid", TYPICAL, CFG) == []
