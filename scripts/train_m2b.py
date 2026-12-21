"""Train M2b (competing risks) and compare it with M1 and M2, which must be trained already.

Usage (from backend/):
    uv run python ../scripts/train_m2b.py [--positions DIR] [--out DIR]
"""

from zeitnot.models.m2b import main

if __name__ == "__main__":
    raise SystemExit(main())
