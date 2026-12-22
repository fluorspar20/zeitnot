"""Budgets and solve rates of every Trainer position at a grid of ratings.

Needs the pool, trained M1 and M2, and the human-move features of the pool on the rating
grid (human_moves.py grid-requests, the tool's run, human_moves.py grid-features).

Usage (from backend/):
    uv run python ../scripts/build_position_budgets.py [--positions DIR] [--out DIR]
"""

from zeitnot.models.position_budgets import main

if __name__ == "__main__":
    raise SystemExit(main())
