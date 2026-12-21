"""Human-move predictions as model features (the predictions come from tools/maia3).

Usage (from backend/):
    uv run python ../scripts/human_moves.py requests [--observations FILE]
    (then, from tools/maia3/, with P = the observations folder)
    uv run python predict.py P/human_requests.parquet P/human_predictions
    (then, from backend/)
    uv run python ../scripts/human_moves.py features [--observations FILE]

For the same positions at fixed ratings (after "requests"): the steps reference-requests and
reference-features, with P/human_reference_requests.parquet and P/human_reference_predictions.
"""

from zeitnot.positions.human_moves import main

if __name__ == "__main__":
    raise SystemExit(main())
