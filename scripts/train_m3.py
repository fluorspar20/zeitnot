"""Fit M3 (speed-accuracy item response model) and compare it with M1 and M2b.

Needs trained M1 and M2b, and the human-move features at the reference ratings
(human_moves.py reference-requests / reference-features).

Usage (from backend/):
    uv run python ../scripts/train_m3.py [--positions DIR] [--out DIR]
"""

from zeitnot.models.m3 import main

if __name__ == "__main__":
    raise SystemExit(main())
