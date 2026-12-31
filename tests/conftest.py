"""Shared pytest fixtures for AlphaSense."""

from collections.abc import Generator

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.pool import StaticPool

from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.database.session import init_db


@pytest.fixture()
def test_settings() -> AppSettings:
    """Provide isolated test settings using in-memory SQLite."""
    return AppSettings(
        env="test",
        debug=True,
        log_level="WARNING",
        database_url="sqlite:///:memory:",
    )


@pytest.fixture()
def test_engine() -> Generator[Engine, None, None]:
    """Create an isolated in-memory SQLite engine per test."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    init_db(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def client(
    test_settings: AppSettings,
    test_engine: Engine,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to isolated test DB and cache."""
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=InMemoryTTLCache(max_items=128),
    )
    with TestClient(app) as test_client:
        yield test_client
