"""Train and evaluate M1 (gradient-boosted success and thinking-time models).

Usage (from backend/):
    uv run python ../scripts/train_m1.py [--positions DIR] [--out DIR] [--ablations]
"""

from zeitnot.models.m1 import main

if __name__ == "__main__":
    raise SystemExit(main())
