"""Compute position features (engine, board, best move) for the labeled positions.

Usage (from backend/):
    uv run python ../scripts/build_features.py [--observations FILE] [--labels DIR] [--workers N]
"""

from zeitnot.positions.features import main

if __name__ == "__main__":
    raise SystemExit(main())
