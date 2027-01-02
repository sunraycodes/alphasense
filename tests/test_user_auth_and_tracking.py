"""Unit & integration tests for username/password auth and time-spent tracking."""

from __future__ import annotations

from pathlib import Path
import time

from sqlalchemy import Engine
from streamlit.testing.v1 import AppTest

from alphasense.core.auth import (
    AuthService,
    format_duration,
    hash_password,
    verify_password,
)
from alphasense.database.session import create_session_factory


def test_password_hashing_uses_unique_salts_and_verifies() -> None:
    hash_1 = hash_password("StrongPass123", iterations=10_000)
    hash_2 = hash_password("StrongPass123", iterations=10_000)
    assert hash_1 != hash_2
    assert "StrongPass123" not in hash_1
    assert verify_password("StrongPass123", hash_1) is True
    assert verify_password("WrongPass!", hash_1) is False


def test_format_duration() -> None:
    assert format_duration(45) == "45s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3725) == "1h 02m 05s"


def test_auth_signup_roles_login_heartbeat_logout_and_analytics(
    test_engine: Engine,
) -> None:
    session_factory = create_session_factory(test_engine)
    auth = AuthService(session_factory=session_factory)

    # First user becomes admin
    ok1, _, admin_user = auth.register_user("Owner", "ownerPass1", full_name="Site Owner")
    assert ok1 is True and admin_user is not None
    assert admin_user.role == "admin"
    assert admin_user.username == "owner"

    # Duplicate username & short password rejected
    ok_dup, _, _ = auth.register_user("owner", "anotherPass1")
    assert ok_dup is False
    ok_short, _, _ = auth.register_user("bob", "123")
    assert ok_short is False

    # Second user becomes regular user
    ok2, _, member = auth.register_user("alice", "alicePass1", full_name="Alice")
    assert ok2 is True and member is not None
    assert member.role == "user"

    # Bad password rejected
    ok_bad, _, _ = auth.authenticate_user("alice", "wrongpass")
    assert ok_bad is False

    # Simulate activity + elapsed time + logout
    time.sleep(0.05)
    elapsed = auth.record_heartbeat(member.session_uuid, increment_interactions=True)
    assert elapsed > 0.0
    auth.log_activity(member.user_id, member.username, "analyze_market", "capital=100000")
    auth.logout_session(member.session_uuid)

    report = auth.get_usage_analytics()
    assert report.total_users == 2
    assert report.total_sessions == 2
    assert report.active_sessions == 1  # owner still active, alice logged out
    assert report.total_time_seconds > 0.0
    alice_summary = next(u for u in report.users if u.username == "alice")
    assert alice_summary.login_count == 1
    assert alice_summary.total_interactions == 2
    event_types = {e.event_type for e in report.recent_events}
    assert {"signup_and_login", "login_failed", "analyze_market", "logout"}.issubset(event_types)


def test_bootstrap_admin_is_idempotent(test_engine: Engine) -> None:
    session_factory = create_session_factory(test_engine)
    auth = AuthService(session_factory=session_factory)
    auth.ensure_admin_user("superadmin", "AdminSecret99")
    auth.ensure_admin_user("superadmin", "AdminSecret99")

    ok, _, user = auth.authenticate_user("superadmin", "AdminSecret99")
    assert ok is True and user is not None
    assert user.role == "admin"


def test_dashboard_shows_login_gate_for_new_unauthenticated_visitor() -> None:
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0, at.exception
    headings = " ".join(m.value for m in at.markdown)
    assert "Sign in to AlphaSense" in headings
    assert "Create Account" in " ".join(t.label for t in at.tabs)
