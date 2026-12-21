"""Write the joined puzzle positions as a sample of their own, for checking models.

Usage (from backend/):
    uv run python ../scripts/puzzle_sample.py YYYY-MM [YYYY-MM ...] [--interim DIR]

Then run engine_label, build_observations, build_features and human_moves (requests,
features, reference-requests --all-positions, reference-features) on INTERIM/puzzle_sample.
"""

from zeitnot.positions.puzzle_sample import main

if __name__ == "__main__":
    raise SystemExit(main())
