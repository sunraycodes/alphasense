"""Streamlit UI components for username/password login, session timer, and admin analytics."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import streamlit as st

from alphasense.core.auth import (
    AuthenticatedUser,
    AuthService,
    format_duration,
)

_IST = ZoneInfo("Asia/Kolkata")


def _fmt_ist(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_IST).strftime("%d %b %Y, %I:%M:%S %p IST")


def get_current_user() -> AuthenticatedUser | None:
    """Return the signed-in user for the current browser session, or None."""
    raw = st.session_state.get("auth_user")
    if isinstance(raw, AuthenticatedUser):
        return raw
    if isinstance(raw, dict):
        try:
            return AuthenticatedUser(**raw)
        except Exception:
            return None
    return None


def render_login_gate(auth_service: AuthService) -> bool:
    """Render full Sign In / Create Account gate. Returns True if already authenticated."""
    existing = get_current_user()
    if existing is not None:
        return True

    st.markdown(
        """
        <style>
        .auth-card {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border: 1px solid #334155;
            background: rgba(15, 23, 42, 0.85);
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        with st.container(border=True):
            st.markdown("### Sign in to AlphaSense")
            st.caption(
                "Sign in or create a free account to continue. AlphaSense tracks login history "
                "and session duration so the workspace owner knows who used the app and for how long."
            )

            tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

            with tab_login:
                with st.form("alphasense_login_form", clear_on_submit=False):
                    username = st.text_input("Username", key="login_username")
                    password = st.text_input("Password", type="password", key="login_password")
                    submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    ok, msg, user = auth_service.authenticate_user(username, password)
                    if ok and user is not None:
                        st.session_state["auth_user"] = user.model_dump(mode="python")
                        st.session_state["auth_flash"] = msg
                        st.rerun()
                    else:
                        st.error(msg)

            with tab_signup:
                with st.form("alphasense_signup_form", clear_on_submit=False):
                    new_full_name = st.text_input("Full Name", key="signup_full_name")
                    new_username = st.text_input(
                        "Username (3–32 chars: letters, numbers, ., _, -)",
                        key="signup_username",
                    )
                    new_password = st.text_input(
                        "Password (min 6 characters)",
                        type="password",
                        key="signup_password",
                    )
                    confirm_password = st.text_input(
                        "Confirm Password",
                        type="password",
                        key="signup_confirm_password",
                    )
                    signup_submitted = st.form_submit_button(
                        "Create Account & Sign In",
                        type="primary",
                        use_container_width=True,
                    )
                if signup_submitted:
                    if new_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, user = auth_service.register_user(
                            username=new_username,
                            password=new_password,
                            full_name=new_full_name,
                        )
                        if ok and user is not None:
                            st.session_state["auth_user"] = user.model_dump(mode="python")
                            st.session_state["auth_flash"] = msg
                            st.rerun()
                        else:
                            st.error(msg)

            st.caption(
                "Security note: Passwords are stored strictly as salted PBKDF2-HMAC-SHA256 hashes—"
                "never in plaintext. The very first account registered becomes Admin (unless "
                "`ALPHASENSE_ADMIN_USERNAME` is configured)."
            )
    return False


def render_sidebar_account_badge(
    user: AuthenticatedUser,
    elapsed_seconds: float,
    auth_service: AuthService,
    on_logout_cleanup=None,
) -> None:
    """Render signed-in user status, session timer, and Sign Out button in sidebar."""
    with st.sidebar:
        role_tag = " · Admin" if user.role == "admin" else ""
        st.markdown(f"**Signed in as:** `{user.username}`{role_tag}")
        st.caption(f"Session time so far: **{format_duration(elapsed_seconds)}**")
        if st.button("Sign Out", key="btn_app_sign_out", use_container_width=True):
            auth_service.logout_session(user.session_uuid)
            if on_logout_cleanup is not None:
                on_logout_cleanup()
            for key in ("auth_user", "auth_flash", "upstox_skip_login_prompt"):
                st.session_state.pop(key, None)
            st.rerun()
        st.divider()


def render_admin_usage_tab(auth_service: AuthService) -> None:
    """Render owner-only usage analytics showing logins, time spent, and activity logs."""
    st.subheader("Admin Usage & Time-Spent Analytics")
    if st.button("Refresh Usage Stats", key="btn_refresh_usage"):
        st.rerun()

    report = auth_service.get_usage_analytics()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registered Users", f"{report.total_users}")
    m2.metric("Total Sign-Ins", f"{report.total_sessions}")
    m3.metric("Active Sessions", f"{report.active_sessions}")
    m4.metric("Total Time Spent", report.total_time_formatted)

    st.markdown("#### Time Spent per User")
    if report.users:
        st.dataframe(
            [
                {
                    "Username": u.username,
                    "Full Name": u.full_name,
                    "Role": u.role,
                    "Sign-Ins": u.login_count,
                    "Total Time": u.total_time_formatted,
                    "Interactions": u.total_interactions,
                    "Last Sign-In (IST)": _fmt_ist(u.last_login_at_utc),
                }
                for u in report.users
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No users registered yet.")

    st.markdown("#### Recent Login Sessions")
    if report.recent_sessions:
        st.dataframe(
            [
                {
                    "Username": s.username,
                    "Login (IST)": _fmt_ist(s.login_at_utc),
                    "Last Seen (IST)": _fmt_ist(s.last_seen_utc),
                    "Logout (IST)": _fmt_ist(s.logout_at_utc),
                    "Duration": s.duration_formatted,
                    "Interactions": s.interaction_count,
                    "Status": "Active" if s.is_active else "Signed Out",
                }
                for s in report.recent_sessions
            ],
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Recent Activity Log", expanded=False):
        if report.recent_events:
            st.dataframe(
                [
                    {
                        "Time (IST)": _fmt_ist(e.created_at_utc),
                        "Username": e.username,
                        "Event": e.event_type,
                        "Detail": e.detail,
                    }
                    for e in report.recent_events
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.caption(
        "How time is measured: Duration reflects the span from Sign In to the user's latest interaction "
        "(or explicit Sign Out). On free cloud containers using SQLite, logs reset if the container restarts; "
        "connect a PostgreSQL URL (`ALPHASENSE_DATABASE_URL`) for permanent history."
    )
