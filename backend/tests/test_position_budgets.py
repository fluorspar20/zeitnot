import numpy as np
import polars as pl
import pytest

pytest.importorskip("torch")

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.models.m0 import isotonic
from zeitnot.models.position_budgets import (
    VALUES,
    apply_rules,
    check,
    in_reference_context,
    interpolate,
    isotonic_rows,
    pool_rows,
    reference_clocks,
)


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")


@pytest.mark.parametrize("increasing", [True, False])
def test_isotonic_rows_match_the_reference_algorithm(increasing: bool) -> None:
    x = np.random.default_rng(0).normal(size=(40, 9))
    expected = [isotonic(r.tolist(), [1.0] * 9, increasing) for r in x]
    assert isotonic_rows(x, increasing=increasing) == pytest.approx(np.array(expected))


def test_interpolation_and_clamping() -> None:
    v = np.array([[1.0, 3.0, 4.0]])
    assert [interpolate(v, [600, 800, 1000], r)[0] for r in (400, 600, 650, 1000, 2000)] == [
        1.0, 1.0, 1.5, 4.0, 4.0
    ]  # fmt: skip


def test_reference_clocks(cfg: PipelineConfig) -> None:
    small = cfg.budget.per_position.model_copy(update={"min_clock_moves": 2})
    cfg = cfg.model_copy(update={"budget": cfg.budget.model_copy(update={"per_position": small})})
    games, moves = [], []

    def game(name: str, base: int, elo: int, clocks: list[float], berserk: bool = False) -> None:
        games.append((name, base, 0, elo, elo))
        moves.extend((name, 2 * i + 1, "w", c, berserk) for i, c in enumerate(clocks))

    for i, end in enumerate((200.0, 220.0, 240.0)):
        game(f"b{i}", 300, 1600, [300.0, 280.0, end])
        game(f"r{i}", 600, 1600, [600.0, 500.0, 510.0])
    game("strong1", 300, 2010, [300.0, 290.0])
    game("strong2", 300, 1990, [300.0, 290.0])
    game("other time control", 180, 1600, [10.0, 10.0, 10.0])
    game("berserk", 300, 1600, [10.0, 10.0, 10.0], berserk=True)
    table = reference_clocks(
        pl.LazyFrame(moves, orient="row",
                     schema=["game_id", "ply", "side", "own_clk_before_s", "berserk"]),
        pl.LazyFrame(games, orient="row",
                     schema=["game_id", "base_s", "increment_s", "white_elo", "black_elo"]),
        cfg,
    )  # fmt: skip

    def clock(tc: str, rating: int) -> list[float]:
        part = table.filter((pl.col("tc_class") == tc) & (pl.col("rating") == rating))
        return part.sort("move_number")["clock_s"].to_list()

    assert clock("blitz", 1600) == [300, 280, 220]
    assert clock("blitz", 2000) == [300, 290, 220]  # move 3 from the neighbouring rating
    assert clock("blitz", 3000) == clock("blitz", 2000)
    assert clock("blitz", 400) == clock("blitz", 1600)
    assert clock("rapid", 1600) == [600, 500, 500]  # never rises


def test_rules(cfg: PipelineConfig) -> None:
    blitz = {"budget_s": [[80.0, 10.0, 12.0]], "budget_strict_s": [[9.0, 5.0, 1.0]],
             "solve_rate": [[0.5, 0.4, 0.9]]}  # fmt: skip
    rapid = {"budget_s": [[90.0, 9.0, 8.0]], "budget_strict_s": [[9.0, 6.0, 4.0]],
             "solve_rate": [[0.4, 0.6, 0.8]]}  # fmt: skip
    raw = {tc: {k: np.array(v) for k, v in d.items()}
           for tc, d in (("blitz", blitz), ("rapid", rapid))}  # fmt: skip
    out = apply_rules(raw, cfg)
    mean = np.sqrt(120)
    assert out["blitz"]["budget_s"][0] == pytest.approx([60, mean, mean])  # clipped, pooled
    assert out["rapid"]["budget_s"][0] == pytest.approx([90, mean, mean])  # not below blitz
    assert out["blitz"]["budget_strict_s"][0] == pytest.approx([9, 5, 3])
    assert out["blitz"]["solve_rate"][0] == pytest.approx([0.45, 0.45, 0.9])
    assert out["rapid"]["solve_rate"][0] == pytest.approx([0.45, 0.6, 0.9])
    assert check(out, cfg) == []
    assert len(check(raw, cfg)) >= 3


def test_every_position_is_put_in_the_same_situation(cfg: PipelineConfig) -> None:
    rows = pl.DataFrame({
        "move_number": [2, 90], "base_s": [180, 900], "increment_s": [2, 10],
        "mover_elo": [900, 2300], "elo_diff": [50, -300], "own_clk_before_s": [9.0, 800.0],
        "opp_clk_s": [20.0, 5.0], "prev_own_time_s": [40.0, None], "human_p_best": [0.0, 0.0],
        "tc_class": ["blitz", "rapid"], "n_legal": [30, 5],
    })  # fmt: skip
    clocks = pl.DataFrame({
        "tc_class": ["blitz"] * 3, "rating": [1600] * 3, "move_number": [1, 2, 3],
        "clock_s": [300.0, 250.0, 200.0],
    })  # fmt: skip
    out = in_reference_context(rows, "blitz", 1600, {"human_p_best": np.array([0.3, 0.6])}, clocks,
                               {"prev_own_time_s": 3.0}, cfg)  # fmt: skip
    ref = cfg.time_controls.reference["blitz"]
    assert out["own_clk_before_s"].to_list() == [250, 200] == out["opp_clk_s"].to_list()
    assert out["base_s"].to_list() == [ref.base_s] * 2
    assert out["mover_elo"].to_list() == [1600] * 2 and out["elo_diff"].to_list() == [0, 0]
    assert out["prev_own_time_s"].to_list() == [3.0, 3.0]
    assert out["human_p_best"].to_list() == [0.3, 0.6]
    assert out["n_legal"].to_list() == [30, 5]  # the position itself is unchanged
    with pytest.raises(ValueError, match="no reference clocks"):
        in_reference_context(rows, "blitz", 1800, {}, clocks, {}, cfg)


def test_pool_positions_find_their_source_decision() -> None:
    pool = pl.DataFrame({"position_id": ["B", "A"], "source_game_id": ["g", "g"],
                         "move_number": [5, 5], "side": ["b", "w"]})  # fmt: skip
    table = pl.DataFrame({"game_id": ["g"] * 2, "ply": [9, 10], "position_id": ["A", "B"]})
    assert pool_rows(pool, table)["ply"].to_list() == [10, 9]
    with pytest.raises(ValueError, match="without their source"):
        pool_rows(pool, table.with_columns(position_id=pl.lit("A")))
    assert set(VALUES) == {"budget_s", "budget_strict_s", "solve_rate"}
