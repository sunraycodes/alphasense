"""Per-user Upstox OAuth2 & token login UI helpers for Streamlit.

Security Model:
- Every visitor's Upstox access token and optional API credentials live strictly
  inside that visitor's own `st.session_state` (never in `@st.cache_resource` or
  a shared SQLite table), so one user's brokerage account can never leak to
  another user on a public link.
- OAuth2 CSRF `state` is verified with `hmac.compare_digest` when present.
- Tokens are password-masked in UI inputs and never logged or written to disk.
"""

from __future__ import annotations

import hmac
import secrets
from typing import Any, MutableMapping, Optional
from urllib.parse import parse_qs, urlparse

import streamlit as st

from alphasense.configs.settings import AppSettings
from alphasense.core.cache import CacheBackend
from alphasense.providers.upstox import UpstoxProvider

_SESSION_KEYS = (
    "upstox_access_token",
    "upstox_api_key",
    "upstox_api_secret",
    "upstox_redirect_uri",
    "upstox_oauth_state",
    "upstox_user_name",
    "upstox_user_id",
    "upstox_auth_notice",
    "upstox_auth_error",
)


def extract_oauth_code_and_state(raw_input: str) -> tuple[str, Optional[str]]:
    """Extract OAuth2 `code` (and optional `state`) from either a URL or raw code."""
    text = raw_input.strip()
    if not text:
        return "", None
    if "://" in text or "code=" in text:
        parsed = urlparse(text if "://" in text else f"https://dummy.local/?{text.lstrip('?')}")
        qs = parse_qs(parsed.query)
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [None])[0]
        return code, (state.strip() if isinstance(state, str) else None)
    return text, None


def resolve_upstox_app_credentials(
    settings: AppSettings,
    session_state: MutableMapping[str, Any],
) -> tuple[str, str, str]:
    """Return `(api_key, api_secret, redirect_uri)` preferring per-user overrides."""
    api_key = str(
        session_state.get("upstox_api_key")
        or settings.upstox_api_key.get_secret_value()
        or ""
    ).strip()
    api_secret = str(
        session_state.get("upstox_api_secret")
        or settings.upstox_api_secret.get_secret_value()
        or ""
    ).strip()
    redirect_uri = str(
        session_state.get("upstox_redirect_uri")
        or settings.upstox_redirect_uri
        or ""
    ).strip()
    return api_key, api_secret, redirect_uri


def get_session_upstox_provider(
    settings: AppSettings,
    cache: Optional[CacheBackend] = None,
    session_state: Optional[MutableMapping[str, Any]] = None,
) -> UpstoxProvider:
    """Create a session-scoped `UpstoxProvider` isolated to the current visitor."""
    state = session_state if session_state is not None else st.session_state
    api_key, api_secret, redirect_uri = resolve_upstox_app_credentials(settings, state)
    access_token = str(state.get("upstox_access_token") or "").strip()
    return UpstoxProvider(
        api_key=api_key,
        api_secret=api_secret,
        redirect_uri=redirect_uri,
        access_token=access_token,
        cache=cache,
    )


def disconnect_upstox_session(
    session_state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Clear all Upstox credentials and metadata from the current browser session."""
    state = session_state if session_state is not None else st.session_state
    for key in _SESSION_KEYS:
        state.pop(key, None)


def complete_oauth_exchange(
    code: str,
    received_state: Optional[str],
    settings: AppSettings,
    cache: Optional[CacheBackend] = None,
    session_state: Optional[MutableMapping[str, Any]] = None,
    provider: Optional[UpstoxProvider] = None,
    require_state_match: bool = True,
) -> tuple[bool, str]:
    """Verify CSRF state (when required) and exchange OAuth2 code into session state."""
    state = session_state if session_state is not None else st.session_state
    clean_code = code.strip()
    if not clean_code:
        return False, "Authorization code is empty."

    expected_state = str(state.get("upstox_oauth_state") or "").strip()
    if require_state_match:
        if not expected_state or not received_state or not hmac.compare_digest(
            expected_state, received_state.strip()
        ):
            return False, "OAuth2 state check failed. Please start a fresh Upstox login."

    upstox = provider or get_session_upstox_provider(settings, cache=cache, session_state=state)
    try:
        result = upstox.exchange_code_for_token(clean_code)
    except Exception as exc:
        return False, f"Upstox sign-in failed: {exc}"

    token = getattr(upstox, "_access_token", "").strip()
    if not token:
        return False, "Upstox did not return an access token."

    state["upstox_access_token"] = token
    state["upstox_user_name"] = result.get("user_name") or "Upstox User"
    state["upstox_user_id"] = result.get("user_id") or ""
    state["upstox_skip_login_prompt"] = True
    state.pop("upstox_oauth_state", None)
    return True, f"Connected to Upstox as {state['upstox_user_name']}."


def handle_query_param_callback(
    settings: AppSettings,
    cache: Optional[CacheBackend] = None,
) -> None:
    """Automatically complete OAuth2 login when Upstox redirects back with `?code=...`."""
    code = st.query_params.get("code")
    if not code:
        return
    received_state = st.query_params.get("state")
    ok, message = complete_oauth_exchange(
        code=str(code),
        received_state=str(received_state) if received_state else None,
        settings=settings,
        cache=cache,
        require_state_match=True,
    )
    # Remove single-use OAuth params from URL bar so refreshes never replay them.
    st.query_params.pop("code", None)
    st.query_params.pop("state", None)
    if ok:
        st.session_state["upstox_auth_notice"] = message
        st.session_state.pop("upstox_auth_error", None)
    else:
        st.session_state["upstox_auth_error"] = message


def render_upstox_auth_form(
    settings: AppSettings,
    cache: Optional[CacheBackend] = None,
    key_prefix: str = "welcome",
    show_skip_button: bool = True,
) -> None:
    """Render OAuth2 login, manual token entry, and optional Research Mode skip."""
    api_key, api_secret, redirect_uri = resolve_upstox_app_credentials(settings, st.session_state)
    oauth_ready = bool(api_key and api_secret)

    tab_oauth, tab_token = st.tabs(
        ["Sign in with Upstox (OAuth2)", "Paste Token (Daily or 1-Yr Analytics)"]
    )

    with tab_oauth:
        st.caption(
            "Sign in with your own Upstox account for real-time quotes & margin/holdings sync. "
            "Tokens stay strictly in your browser session and are never saved on the server."
        )
        with st.expander(
            "Upstox App Credentials (Required once if not pre-configured by host)",
            expanded=not oauth_ready,
        ):
            in_key = st.text_input(
                "Upstox API Key",
                value=api_key,
                type="password",
                key=f"{key_prefix}_upstox_api_key",
            )
            in_secret = st.text_input(
                "Upstox API Secret",
                value=api_secret,
                type="password",
                key=f"{key_prefix}_upstox_api_secret",
            )
            in_redirect = st.text_input(
                "Redirect URI (must match your Upstox Developer App)",
                value=redirect_uri,
                key=f"{key_prefix}_upstox_redirect_uri",
            )
            if st.button("Save App Credentials for This Session", key=f"{key_prefix}_save_creds"):
                st.session_state["upstox_api_key"] = in_key.strip()
                st.session_state["upstox_api_secret"] = in_secret.strip()
                st.session_state["upstox_redirect_uri"] = in_redirect.strip()
                st.rerun()

        if oauth_ready:
            if not st.session_state.get("upstox_oauth_state"):
                st.session_state["upstox_oauth_state"] = secrets.token_urlsafe(24)
            upstox = get_session_upstox_provider(settings, cache=cache)
            login_url = upstox.get_authorization_url(state=st.session_state["upstox_oauth_state"])
            st.link_button("Continue to Upstox Login", url=login_url, type="primary")
            st.caption(
                "After logging in, if Upstox redirects to a separate tab/URL instead of returning "
                "automatically, paste the redirected URL or `code` below:"
            )
            pasted = st.text_input(
                "Redirect URL or Authorization Code",
                placeholder="https://...?code=XXXXXX&state=...",
                key=f"{key_prefix}_oauth_code_paste",
            )
            if st.button("Complete Upstox Login", key=f"{key_prefix}_complete_oauth"):
                parsed_code, parsed_state = extract_oauth_code_and_state(pasted)
                ok, msg = complete_oauth_exchange(
                    code=parsed_code,
                    received_state=parsed_state,
                    settings=settings,
                    cache=cache,
                    # Only enforce state if user supplied one in pasted URL; automatic callback always enforces it.
                    require_state_match=bool(parsed_state),
                )
                if ok:
                    st.session_state["upstox_auth_notice"] = msg
                    st.session_state.pop("upstox_auth_error", None)
                    st.rerun()
                else:
                    st.error(msg)
        else:
            st.info(
                "Enter your Upstox Developer App **API Key** and **API Secret** above to generate "
                "your login link, or switch to **Paste Daily Access Token**."
            )

    with tab_token:
        st.caption(
            "Paste either your **daily OAuth token** (expires 3:30 AM IST; supports personal margin/holdings) "
            "or a **1-year read-only Analytics Token** from Upstox Developer Apps → Analytics. "
            "Kept only in your private session memory."
        )
        token_input = st.text_input(
            "Upstox Access Token",
            type="password",
            key=f"{key_prefix}_manual_access_token",
        )
        if st.button("Connect with Access Token", key=f"{key_prefix}_connect_token"):
            cleaned = token_input.strip()
            if not cleaned:
                st.warning("Please paste a valid Upstox access token first.")
            else:
                st.session_state["upstox_access_token"] = cleaned
                st.session_state["upstox_user_name"] = "Upstox User"
                st.session_state["upstox_skip_login_prompt"] = True
                st.session_state["upstox_auth_notice"] = "Upstox access token saved for this session."
                st.session_state.pop("upstox_auth_error", None)
                st.rerun()

    if show_skip_button:
        if st.button(
            "Skip for now — Continue in Research Mode (Delayed Market Data)",
            key=f"{key_prefix}_skip_upstox",
        ):
            st.session_state["upstox_skip_login_prompt"] = True
            st.rerun()


def render_upstox_welcome_banner(
    settings: AppSettings,
    cache: Optional[CacheBackend] = None,
    upstox: Optional[UpstoxProvider] = None,
) -> None:
    """Show an optional Upstox sign-in card to new visitors or status bar when connected."""
    provider = upstox or get_session_upstox_provider(settings, cache=cache)

    notice = st.session_state.pop("upstox_auth_notice", None)
    if notice:
        st.success(notice)
    err = st.session_state.pop("upstox_auth_error", None)
    if err:
        st.error(err)

    if provider.is_authenticated:
        col_info, col_btn = st.columns([4, 1])
        user_label = st.session_state.get("upstox_user_name") or "Upstox User"
        col_info.success(f"Signed in to Upstox as **{user_label}** (isolated browser session).")
        if col_btn.button("Disconnect Upstox", key="btn_header_disconnect_upstox", use_container_width=True):
            disconnect_upstox_session()
            st.rerun()
        return

    if not st.session_state.get("upstox_skip_login_prompt", False):
        with st.container(border=True):
            st.markdown("### Connect Your Upstox Account (Optional)")
            st.write(
                "New here? Sign in with your own **Upstox** account to view live margin/holdings "
                "and real-time quotes — or skip to explore AlphaSense in **Research Mode** using delayed market data."
            )
            render_upstox_auth_form(settings, cache=cache, key_prefix="welcome", show_skip_button=True)
