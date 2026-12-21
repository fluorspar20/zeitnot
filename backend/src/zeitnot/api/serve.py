"""serve_api: apply pending migrations and run the API locally."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from zeitnot.api.load import migrate
from zeitnot.config import get_settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="default: reachable from this machine only")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true", help="restart when the code changes")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    migrate(str(get_settings().database_url))
    uvicorn.run(
        "zeitnot.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0
