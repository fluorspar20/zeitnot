"""List the registered model versions, show one, or check the models now in use.

``check`` exits with 1 if a model cannot be traced to its data, settings and committed
code, or if something it was built from has changed since.

Usage (from backend/):
    uv run python ../scripts/model_registry.py list|check [--out DIR]
    uv run python ../scripts/model_registry.py show VERSION [--out DIR]
"""

from zeitnot.models.registry import main

if __name__ == "__main__":
    raise SystemExit(main())
