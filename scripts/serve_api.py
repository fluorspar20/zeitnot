"""Run the Trainer API on http://127.0.0.1:8000 (interactive docs at /docs).

Usage (from backend/):
    uv run python ../scripts/serve_api.py [--port N] [--reload]
"""

from zeitnot.api.serve import main

if __name__ == "__main__":
    raise SystemExit(main())
