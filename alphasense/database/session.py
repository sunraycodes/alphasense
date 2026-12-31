"""Database engine, session factory, and health verification helpers."""

from collections.abc import Generator
from typing import Optional

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from alphasense.configs.settings import get_settings
from alphasense.database.models import Base


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy engine configured appropriately for SQLite or PostgreSQL."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to the supplied engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all declared tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


def check_db_health(engine: Engine) -> bool:
    """Execute a lightweight `SELECT 1` probe to verify database connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped database session."""
    engine = create_db_engine()
    session_factory = create_session_factory(engine)
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
