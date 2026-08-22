"""Per-request SQLAlchemy Session, wired into FastAPI via Depends(get_db).

get_session_factory() is lazy/cached for the same reason get_engine() is —
importing this module shouldn't force Settings validation as a side effect.
"""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy.orm import Session, sessionmaker

from database.engine import get_engine


@lru_cache
def get_session_factory() -> sessionmaker:
    return sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, future=True)


def get_db() -> Iterator[Session]:
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
