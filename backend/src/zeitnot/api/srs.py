"""Spaced repetition: when to show something again (SM-2, Wozniak 1987).

SM-2 expects a self-assessed quality from 0 to 5. Here the attempt itself decides:

- ``again`` (quality 1): not a good move, or none. Starts over tomorrow.
- ``hard`` (3): a good move, but slower than the budget. The gaps grow more slowly.
- ``good`` (5): a good move in time.

Unlike the original, a failed or slow item is not repeated on the same day: finding a move
one has just been shown says little.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Grade = Literal["again", "hard", "good"]
QUALITY: dict[Grade, int] = {"again": 1, "hard": 3, "good": 5}
START_EASE = 2.5
MIN_EASE = 1.3


@dataclass(frozen=True, slots=True)
class Schedule:
    ease: float = START_EASE
    interval_days: int = 0
    repetitions: int = 0  # successes in a row


def next_schedule(s: Schedule, grade: Grade) -> Schedule:
    if grade == "again":
        return Schedule(s.ease, 1, 0)
    interval = (1, 6)[s.repetitions] if s.repetitions < 2 else round(s.interval_days * s.ease)
    miss = 5 - QUALITY[grade]
    ease = max(MIN_EASE, s.ease + 0.1 - miss * (0.08 + miss * 0.02))
    return Schedule(ease, interval, s.repetitions + 1)
