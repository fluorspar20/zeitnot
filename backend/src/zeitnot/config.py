"""Typed configuration.

Two layers:
- ``Settings``: machine/environment settings (paths, engine binary) from env vars
  prefixed ``ZEITNOT_`` or a ``.env`` file at the repo root.
- ``PipelineConfig``: pipeline parameters (thresholds, sample sizes, ...) from
  ``config/pipeline.yaml``. No magic numbers in code; add them here instead.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/src/zeitnot/config.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[3]

TcClass = Literal["ultrabullet", "bullet", "blitz", "rapid", "classical"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- time controls -----------------------------------------------------------


class TcClassBound(_Strict):
    name: TcClass
    max_est_duration_s: PositiveInt


class ReferenceTc(_Strict):
    base_s: PositiveInt
    increment_s: int = Field(ge=0)


class TimeControlConfig(_Strict):
    increment_weight: PositiveInt
    classes: list[TcClassBound]
    supported: list[TcClass]
    collected: list[TcClass]
    reference: dict[TcClass, ReferenceTc]

    @model_validator(mode="after")
    def _check(self) -> Self:
        bounds = [c.max_est_duration_s for c in self.classes]
        if bounds != sorted(bounds) or len(set(bounds)) != len(bounds):
            raise ValueError("time_controls.classes must have strictly increasing bounds")
        if not set(self.supported) <= set(self.collected):
            raise ValueError("supported classes must be a subset of collected classes")
        missing = set(self.supported) - set(self.reference)
        if missing:
            raise ValueError(f"no reference time control for supported classes: {missing}")
        for name, ref in self.reference.items():
            if self.classify(ref.base_s, ref.increment_s) != name:
                raise ValueError(f"reference time control for {name} falls in another class")
        return self

    def est_duration_s(self, base_s: int, increment_s: int) -> int:
        return base_s + self.increment_weight * increment_s

    def classify(self, base_s: int, increment_s: int) -> TcClass | None:
        """Lichess speed class; None means beyond classical (correspondence)."""
        est = self.est_duration_s(base_s, increment_s)
        for c in self.classes:
            if est <= c.max_est_duration_s:
                return c.name
        return None


# --- pipeline sections -------------------------------------------------------


class ClockConfig(_Strict):
    premove_max_s: float = Field(ge=0)
    noise_tolerance_s: float = Field(ge=0)
    berserk_tolerance_s: float = Field(ge=0)
    low_clock_s: dict[TcClass, float]


class AcceptabilityConfig(_Strict):
    tau_win_pct: float = Field(gt=0, le=100)
    win_pct_k: float = Field(gt=0)
    cp_ceiling: PositiveInt


class FilterConfig(_Strict):
    min_elo: PositiveInt
    max_elo: PositiveInt
    require_clock: bool
    min_month: str = Field(pattern=r"^\d{4}-\d{2}$")
    exclude_titles: list[str]
    exclude_terminations: list[str]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_elo >= self.max_elo:
            raise ValueError("filter.min_elo must be < max_elo")
        return self


class StreamConfig(_Strict):
    chunk_mb: PositiveInt
    workers: PositiveInt
    max_in_flight: PositiveInt


class ParseConfig(_Strict):
    workers: PositiveInt


class PuzzlesConfig(_Strict):
    report_band_width: PositiveInt


class PhaseConfig(_Strict):
    endgame_max_pieces: int = Field(ge=0)
    opening_min_pieces: int = Field(ge=0)
    opening_max_ply: PositiveInt


class SamplingConfig(_Strict):
    positions_per_game: PositiveInt
    min_ply: int = Field(ge=0)
    rating_band_width: PositiveInt
    ply_bucket_edges: list[PositiveInt]
    exclude_premove_suspect: bool
    exclude_berserk: bool
    phase: PhaseConfig
    decisive_win_pct: float = Field(gt=50, le=100)
    decisive_max_share: float = Field(ge=0, le=1)
    target_positions: PositiveInt


class CategoriesConfig(_Strict):
    sharp_max_acceptable: PositiveInt
    many_min_acceptable: PositiveInt
    tactical_min_win_pct: float = Field(ge=50, le=100)
    defensive_max_win_pct: float = Field(ge=0, le=50)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.sharp_max_acceptable >= self.many_min_acceptable:
            raise ValueError("categories.sharp_max_acceptable must be < many_min_acceptable")
        return self


class EvalDbConfig(_Strict):
    min_knodes: PositiveInt


class EngineConfig(_Strict):
    multipv: PositiveInt
    nodes: PositiveInt
    played_move_nodes: PositiveInt
    batch_size: PositiveInt
    threads_per_worker: PositiveInt
    hash_mb_per_worker: PositiveInt
    workers: PositiveInt


class ClipRange(_Strict):
    min: float = Field(gt=0)
    max: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min >= self.max:
            raise ValueError("clip min must be < max")
        return self


class RatingGrid(_Strict):
    min: PositiveInt
    max: PositiveInt
    step: PositiveInt

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min >= self.max:
            raise ValueError("rating_grid.min must be < max")
        return self

    def values(self) -> list[int]:
        return list(range(self.min, self.max + 1, self.step))


class M0Config(_Strict):
    exclude_low_clock: bool
    min_successes: PositiveInt
    window_step: PositiveInt
    max_half_width: PositiveInt


class PositionBudgetConfig(_Strict):
    rating_grid: RatingGrid
    min_clock_moves: PositiveInt
    opp_move_quantile: float = Field(gt=0, lt=1)


class BudgetConfig(_Strict):
    quantile: float = Field(gt=0, lt=1)
    strict_quantile: float = Field(gt=0, lt=1)
    p_inf_min: float = Field(ge=0, le=1)
    p_inf_max: float = Field(ge=0, le=1)
    clip_s: dict[TcClass, ClipRange]
    grace_s: float = Field(ge=0)
    rating_grid: RatingGrid
    m0: M0Config
    per_position: PositionBudgetConfig

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.strict_quantile > self.quantile:
            raise ValueError("budget.strict_quantile must be <= quantile")
        if self.p_inf_min >= self.p_inf_max:
            raise ValueError("budget.p_inf_min must be < p_inf_max")
        return self


class TargetConfig(_Strict):
    rating_offset: int
    source_rating_window: PositiveInt


class SplitConfig(_Strict):
    valid_share: float = Field(gt=0, lt=1)
    test_share: float = Field(gt=0, lt=1)


class M1Config(_Strict):
    learning_rate: float = Field(gt=0)
    num_leaves: PositiveInt
    min_data_in_leaf: PositiveInt
    feature_fraction: float = Field(gt=0, le=1)
    max_rounds: PositiveInt
    early_stopping_rounds: PositiveInt
    threads: PositiveInt
    time_grid_s: list[float] = Field(min_length=2)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.time_grid_s != sorted(set(self.time_grid_s)) or self.time_grid_s[0] <= 0:
            raise ValueError("m1.time_grid_s must be positive and strictly increasing")
        return self


class HumanMovesConfig(_Strict):
    reference_ratings: list[PositiveInt] = Field(min_length=1)
    grid_ratings: list[PositiveInt] = Field(min_length=2)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.grid_ratings != sorted(set(self.grid_ratings)):
            raise ValueError("human_moves.grid_ratings must be strictly increasing")
        return self


class NetworkConfig(_Strict):
    hidden: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    batch_size: PositiveInt
    max_epochs: PositiveInt
    patience: PositiveInt


class M2Config(NetworkConfig):
    family: Literal["lognormal", "loglogistic", "weibull"]
    cure: bool


class M2bConfig(NetworkConfig):
    giveup_speeds: list[float] = Field(min_length=1)  # relative to players still searching

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.giveup_speeds != sorted(set(self.giveup_speeds)) or self.giveup_speeds[0] < 0:
            raise ValueError("m2b.giveup_speeds must be non-negative and strictly increasing")
        return self


class M3Config(_Strict):
    steps: PositiveInt
    learning_rate: float = Field(gt=0)
    batch_players: PositiveInt
    quadrature: PositiveInt
    posterior_samples: PositiveInt


class ValidationConfig(_Strict):
    tolerance: float = Field(gt=0, lt=1)
    min_cell: PositiveInt


PositionState = Literal["losing", "balanced", "winning"]


class TrainerConfig(_Strict):
    position_states: list[PositionState] = Field(min_length=1)
    default_rating: PositiveInt
    max_target_offset: PositiveInt
    budget_model: str
    min_candidates: PositiveInt
    human_moves_shown: PositiveInt


class AnalysisConfig(_Strict):
    lines: PositiveInt
    nodes: list[PositiveInt] = Field(min_length=1)
    pv_moves: PositiveInt

    @model_validator(mode="after")
    def _check(self) -> Self:
        if any(a >= b for a, b in itertools.pairwise(self.nodes)):
            raise ValueError("analysis.nodes must increase from level to level")
        return self


class GamesConfig(_Strict):
    max_games: PositiveInt
    max_months: PositiveInt
    min_plies: PositiveInt
    list_limit: PositiveInt
    workers: PositiveInt
    user_agent: str
    timeout_s: float = Field(gt=0)
    retries: int = Field(ge=0)
    retry_wait_s: float = Field(ge=0)


class ReviewConfig(_Strict):
    long_think_factor: float = Field(gt=1)


class MistakesConfig(_Strict):
    min_loss_win_pct: float = Field(gt=0)
    new_per_day: PositiveInt
    early_h: float = Field(ge=0, lt=24)


class DrillConfig(_Strict):
    show_s: float = Field(gt=0)
    critical_min_error: float = Field(gt=0, lt=1)
    calm_max_error: float = Field(gt=0, lt=1)
    recent: PositiveInt

    @model_validator(mode="after")
    def _apart(self) -> DrillConfig:
        if self.calm_max_error >= self.critical_min_error:
            raise ValueError("calm_max_error must be below critical_min_error")
        return self


class LevelConfig(_Strict):
    prior_sd: float = Field(gt=0)
    half_life: PositiveInt
    pace_attempts: PositiveInt
    pace_min_attempts: PositiveInt
    pace_resamples: PositiveInt
    placement_positions: PositiveInt
    placement_candidates: PositiveInt
    placement_choose_from: PositiveInt

    @model_validator(mode="after")
    def _enough(self) -> LevelConfig:
        if self.pace_min_attempts > self.pace_attempts:
            raise ValueError("pace_min_attempts must not exceed pace_attempts")
        return self


class PipelineConfig(_Strict):
    seed: int
    time_controls: TimeControlConfig
    clock: ClockConfig
    acceptability: AcceptabilityConfig
    filter: FilterConfig
    stream: StreamConfig
    parse: ParseConfig
    puzzles: PuzzlesConfig
    sampling: SamplingConfig
    categories: CategoriesConfig
    evaldb: EvalDbConfig
    engine: EngineConfig
    budget: BudgetConfig
    target: TargetConfig
    trainer: TrainerConfig
    analysis: AnalysisConfig
    games: GamesConfig
    review: ReviewConfig
    mistakes: MistakesConfig
    drill: DrillConfig
    level: LevelConfig
    human_moves: HumanMovesConfig
    split: SplitConfig
    m1: M1Config
    m2: M2Config
    m2b: M2bConfig
    m3: M3Config
    validation: ValidationConfig

    @model_validator(mode="after")
    def _check(self) -> Self:
        missing = set(self.time_controls.supported) - set(self.budget.clip_s)
        if missing:
            raise ValueError(f"budget.clip_s missing supported classes: {missing}")
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        with path.open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


# --- environment settings ----------------------------------------------------


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ZEITNOT_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    root_dir: Path = REPO_ROOT
    data_dir: Path | None = None
    pipeline_config: Path | None = None
    stockfish_path: Path | None = None
    database_url: str | None = None

    @model_validator(mode="after")
    def _defaults(self) -> Self:
        if self.data_dir is None:
            self.data_dir = self.root_dir / "data"
        if self.pipeline_config is None:
            self.pipeline_config = self.root_dir / "config" / "pipeline.yaml"
        if self.database_url is None:
            self.database_url = f"sqlite:///{(self.data_dir / 'app' / 'zeitnot.db').as_posix()}"
        return self

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    def load_pipeline(self) -> PipelineConfig:
        return PipelineConfig.from_yaml(self.pipeline_config)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_pipeline_config() -> PipelineConfig:
    return get_settings().load_pipeline()
