"""What the endpoints share: database session, configuration and the current user."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from zeitnot.api.db import sessions
from zeitnot.api.tables import User
from zeitnot.config import PipelineConfig


def utc(t: datetime) -> datetime:
    """SQLite drops the time zone; without it a browser would read local time."""
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _session(request: Request) -> Iterator[Session]:
    yield from sessions(request.app.state.sessions)


def _cfg(request: Request) -> PipelineConfig:
    return request.app.state.cfg


Db = Annotated[Session, Depends(_session)]
Cfg = Annotated[PipelineConfig, Depends(_cfg)]


def _user(db: Db) -> User:
    user = db.scalars(select(User).order_by(User.id)).first()
    if user is None:
        raise HTTPException(503, "The database is empty: run scripts/load_app_db.py first")
    return user


CurrentUser = Annotated[User, Depends(_user)]
