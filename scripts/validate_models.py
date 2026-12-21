"""Validate the trained time models on unseen games.

Usage (from backend/), with OUT = the folder holding m1/, m2/, m2b/ and m3/:
    uv run python ../scripts/validate_models.py temporal [--positions DIR] [--out OUT]
    uv run python ../scripts/validate_models.py ponder-requests [--positions DIR] [--out OUT]
    (then, from tools/maia3/)
    uv run python ponder.py V/ponder_requests.parquet V/ponder_scores.parquet   # V = OUT/validation
    (then, from backend/)
    uv run python ../scripts/validate_models.py report [--positions DIR] [--out OUT]

The exit code of "report" is 1 if an acceptance check fails.
"""

from zeitnot.models.validate import main

if __name__ == "__main__":
    raise SystemExit(main())
