"""Train and evaluate M2 (search time with censored failures; neural survival model).

Usage (from backend/):
    uv run python ../scripts/train_m2.py [--positions DIR] [--out DIR] [--family NAME] [--cure]
"""

from zeitnot.models.m2 import main

if __name__ == "__main__":
    raise SystemExit(main())
