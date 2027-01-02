"""Unit tests for per-user Upstox OAuth2 & session-isolated login helpers."""

from __future__ import annotations

from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from alphasense.app.frontend.upstox_auth import (
    complete_oauth_exchange,
    disconnect_upstox_session,
    extract_oauth_code_and_state,
    get_session_upstox_provider,
)
from alphasense.configs.settings import AppSettings
from alphasense.providers.upstox import UpstoxProvider


def test_extract_oauth_code_and_state_handles_url_and_raw_code() -> None:
    code, state = extract_oauth_code_and_state(
        "https://alphasense.streamlit.app/?code=ABC123&state=CSRF_XYZ"
    )
    assert code == "ABC123"
    assert state == "CSRF_XYZ"

    raw_code, raw_state = extract_oauth_code_and_state("  PLAIN_CODE_99  ")
    assert raw_code == "PLAIN_CODE_99"
    assert raw_state is None


def test_upstox_sessions_are_isolated_between_visitors() -> None:
    settings = AppSettings(_env_file=None, upstox_access_token="server-should-not-leak")
    user_a_state = {"upstox_access_token": "token-user-a"}
    user_b_state: dict[str, object] = {}

    provider_a = get_session_upstox_provider(settings, session_state=user_a_state)
    provider_b = get_session_upstox_provider(settings, session_state=user_b_state)

    assert provider_a.is_authenticated is True
    assert provider_b.is_authenticated is False


def test_oauth_exchange_rejects_csrf_state_mismatch() -> None:
    settings = AppSettings(_env_file=None)
    session_state = {"upstox_oauth_state": "expected-state"}

    ok, msg = complete_oauth_exchange(
        code="auth-code",
        received_state="tampered-state",
        settings=settings,
        session_state=session_state,
        require_state_match=True,
    )
    assert ok is False
    assert "state check failed" in msg.lower()
    assert "upstox_access_token" not in session_state


def test_oauth_exchange_stores_token_and_disconnect_clears_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/login/authorization/token"
        return httpx.Response(
            200,
            json={
                "access_token": "fresh-user-token",
                "user_id": "U12345",
                "user_name": "Aarav",
                "exchanges": ["NSE", "BSE"],
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    mock_provider = UpstoxProvider(
        api_key="key-1",
        api_secret="secret-1",
        redirect_uri="https://example.streamlit.app/",
        http_client=mock_client,
    )
    settings = AppSettings(_env_file=None)
    session_state = {"upstox_oauth_state": "valid-state"}

    ok, msg = complete_oauth_exchange(
        code="good-code",
        received_state="valid-state",
        settings=settings,
        session_state=session_state,
        provider=mock_provider,
        require_state_match=True,
    )
    assert ok is True
    assert "Aarav" in msg
    assert session_state["upstox_access_token"] == "fresh-user-token"
    assert "upstox_oauth_state" not in session_state

    disconnect_upstox_session(session_state=session_state)
    assert "upstox_access_token" not in session_state
    assert "upstox_user_name" not in session_state


def test_dashboard_renders_upstox_welcome_card_for_new_visitor() -> None:
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    # Pre-authenticate a user session so the Upstox welcome card displays directly.
    at.session_state["auth_user"] = {
        "user_id": 1,
        "username": "tester",
        "full_name": "Test User",
        "role": "user",
        "session_uuid": "test-session-uuid",
        "login_at_utc": "2027-01-02T04:00:00+00:00",
    }
    at.run()
    assert len(at.exception) == 0, at.exception
    headings = " ".join(m.value for m in at.markdown)
    assert "Connect Your Upstox Account" in headings

    # Clicking Skip hides the welcome card and keeps the dashboard usable.
    skip_btn = at.button(key="welcome_skip_upstox")
    assert skip_btn is not None
    skip_btn.click().run()
    assert len(at.exception) == 0, at.exception
    assert at.session_state["upstox_skip_login_prompt"] is True
