"""Username/password authentication and per-user session/time-spent tracking."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import re
import secrets
from typing import Optional
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from alphasense.database.models import (
    AppUserRecord,
    UserActivityLogRecord,
    UserSessionRecord,
)

_PBKDF2_ITERATIONS = 260_000
_USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,32}$")


def normalize_username(username: str) -> str:
    """Normalize usernames to lowercase stripped form for case-insensitive uniqueness."""
    return username.strip().lower()


def validate_username_and_password(username: str, password: str) -> tuple[bool, str]:
    """Validate basic registration rules before hashing/storing credentials."""
    norm = normalize_username(username)
    if not _USERNAME_PATTERN.match(norm):
        return (
            False,
            "Username must be 3–32 characters using letters, numbers, '.', '_', or '-'.",
        )
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
    return True, ""


def hash_password(password: str, iterations: int = _PBKDF2_ITERATIONS) -> str:
    """Hash a password with a per-user random salt using PBKDF2-HMAC-SHA256."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


def _as_utc(dt: datetime) -> datetime:
    """Ensure SQLite-loaded naive timestamps are treated consistently as UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into human-readable duration (e.g., `1h 04m 19s`)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class AuthenticatedUser(BaseModel):
    """Non-secret user session snapshot returned upon login/signup."""

    user_id: int
    username: str
    full_name: str = ""
    role: str = "user"
    session_uuid: str
    login_at_utc: datetime


class UserUsageSummary(BaseModel):
    """Aggregated login count, total time spent, and action count for one user."""

    username: str
    full_name: str = ""
    role: str
    login_count: int = 0
    total_time_seconds: float = 0.0
    total_time_formatted: str = "0s"
    total_interactions: int = 0
    last_login_at_utc: Optional[datetime] = None


class SessionLogItem(BaseModel):
    """Individual login session row for admin inspection."""

    session_uuid: str
    username: str
    login_at_utc: datetime
    last_seen_utc: datetime
    logout_at_utc: Optional[datetime] = None
    duration_seconds: float
    duration_formatted: str
    interaction_count: int
    is_active: bool


class ActivityLogItem(BaseModel):
    """Recent user action audit row."""

    username: str
    event_type: str
    detail: str = ""
    created_at_utc: datetime


class UsageAnalyticsReport(BaseModel):
    """Complete admin snapshot of users, sessions, time spent, and events."""

    total_users: int = 0
    total_sessions: int = 0
    active_sessions: int = 0
    total_time_seconds: float = 0.0
    total_time_formatted: str = "0s"
    users: list[UserUsageSummary] = Field(default_factory=list)
    recent_sessions: list[SessionLogItem] = Field(default_factory=list)
    recent_events: list[ActivityLogItem] = Field(default_factory=list)


class AuthService:
    """Database-backed authentication, session heartbeat, and usage analytics service."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def ensure_admin_user(self, username: str, password: str, full_name: str = "Admin") -> None:
        """Idempotently create or preserve a bootstrap admin account from settings."""
        norm = normalize_username(username)
        if not norm or len(password) < 6:
            return
        with self._session_factory() as db:
            existing = db.scalar(select(AppUserRecord).where(AppUserRecord.username == norm))
            if existing is not None:
                if existing.role != "admin":
                    existing.role = "admin"
                    db.commit()
                return
            user = AppUserRecord(
                username=norm,
                full_name=full_name.strip() or norm,
                password_hash=hash_password(password),
                role="admin",
            )
            db.add(user)
            db.add(
                UserActivityLogRecord(
                    username=norm,
                    event_type="admin_bootstrap",
                    detail="Bootstrap admin account ensured from environment settings.",
                )
            )
            db.commit()

    def register_user(
        self,
        username: str,
        password: str,
        full_name: str = "",
    ) -> tuple[bool, str, Optional[AuthenticatedUser]]:
        """Register a new user account; first registered user becomes `admin`."""
        ok, err = validate_username_and_password(username, password)
        if not ok:
            return False, err, None
        norm = normalize_username(username)
        display_name = full_name.strip() or norm

        with self._session_factory() as db:
            existing = db.scalar(select(AppUserRecord).where(AppUserRecord.username == norm))
            if existing is not None:
                return False, f"Username '{norm}' is already taken. Please pick another.", None

            user_count = db.scalar(select(func.count(AppUserRecord.id))) or 0
            role = "admin" if user_count == 0 else "user"
            now = datetime.now(timezone.utc)

            user = AppUserRecord(
                username=norm,
                full_name=display_name,
                password_hash=hash_password(password),
                role=role,
                last_login_at_utc=now,
            )
            db.add(user)
            db.flush()

            session_uuid = uuid.uuid4().hex
            db.add(
                UserSessionRecord(
                    session_uuid=session_uuid,
                    user_id=user.id,
                    username=norm,
                    login_at_utc=now,
                    last_seen_utc=now,
                    duration_seconds=0.0,
                    interaction_count=1,
                    is_active=1,
                )
            )
            db.add(
                UserActivityLogRecord(
                    user_id=user.id,
                    username=norm,
                    event_type="signup_and_login",
                    detail=f"role={role}",
                )
            )
            db.commit()

            return (
                True,
                f"Account created! Signed in as {norm} ({role}).",
                AuthenticatedUser(
                    user_id=user.id,
                    username=norm,
                    full_name=display_name,
                    role=role,
                    session_uuid=session_uuid,
                    login_at_utc=now,
                ),
            )

    def authenticate_user(
        self,
        username: str,
        password: str,
    ) -> tuple[bool, str, Optional[AuthenticatedUser]]:
        """Authenticate username/password and open a new tracked login session."""
        norm = normalize_username(username)
        if not norm or not password:
            return False, "Please enter both username and password.", None

        with self._session_factory() as db:
            user = db.scalar(select(AppUserRecord).where(AppUserRecord.username == norm))
            if user is None or not verify_password(password, user.password_hash):
                db.add(
                    UserActivityLogRecord(
                        username=norm or "unknown",
                        event_type="login_failed",
                        detail="Invalid username or password.",
                    )
                )
                db.commit()
                return False, "Invalid username or password.", None

            now = datetime.now(timezone.utc)
            user.last_login_at_utc = now
            session_uuid = uuid.uuid4().hex
            db.add(
                UserSessionRecord(
                    session_uuid=session_uuid,
                    user_id=user.id,
                    username=user.username,
                    login_at_utc=now,
                    last_seen_utc=now,
                    duration_seconds=0.0,
                    interaction_count=1,
                    is_active=1,
                )
            )
            db.add(
                UserActivityLogRecord(
                    user_id=user.id,
                    username=user.username,
                    event_type="login",
                    detail="User signed in.",
                )
            )
            db.commit()

            return (
                True,
                f"Welcome back, {user.full_name or user.username}!",
                AuthenticatedUser(
                    user_id=user.id,
                    username=user.username,
                    full_name=user.full_name,
                    role=user.role,
                    session_uuid=session_uuid,
                    login_at_utc=now,
                ),
            )

    def record_heartbeat(
        self,
        session_uuid: str,
        increment_interactions: bool = True,
    ) -> float:
        """Update session `last_seen_utc` and elapsed `duration_seconds`."""
        if not session_uuid:
            return 0.0
        now = datetime.now(timezone.utc)
        with self._session_factory() as db:
            sess = db.scalar(
                select(UserSessionRecord).where(UserSessionRecord.session_uuid == session_uuid)
            )
            if sess is None:
                return 0.0
            login_ts = _as_utc(sess.login_at_utc)
            elapsed = max(0.0, (now - login_ts).total_seconds())
            sess.last_seen_utc = now
            sess.duration_seconds = round(elapsed, 2)
            if increment_interactions:
                sess.interaction_count += 1
            db.commit()
            return sess.duration_seconds

    def log_activity(
        self,
        user_id: Optional[int],
        username: str,
        event_type: str,
        detail: str = "",
    ) -> None:
        """Record a user action for the admin usage dashboard."""
        with self._session_factory() as db:
            db.add(
                UserActivityLogRecord(
                    user_id=user_id,
                    username=normalize_username(username) or "unknown",
                    event_type=event_type.strip()[:64],
                    detail=detail.strip()[:500] if detail else None,
                )
            )
            db.commit()

    def logout_session(self, session_uuid: str) -> None:
        """Finalize session duration, mark inactive, and record logout event."""
        if not session_uuid:
            return
        now = datetime.now(timezone.utc)
        with self._session_factory() as db:
            sess = db.scalar(
                select(UserSessionRecord).where(UserSessionRecord.session_uuid == session_uuid)
            )
            if sess is None:
                return
            login_ts = _as_utc(sess.login_at_utc)
            elapsed = max(0.0, (now - login_ts).total_seconds())
            sess.last_seen_utc = now
            sess.logout_at_utc = now
            sess.duration_seconds = round(elapsed, 2)
            sess.is_active = 0
            db.add(
                UserActivityLogRecord(
                    user_id=sess.user_id,
                    username=sess.username,
                    event_type="logout",
                    detail=f"duration={format_duration(elapsed)}",
                )
            )
            db.commit()

    def get_usage_analytics(
        self,
        session_limit: int = 50,
        event_limit: int = 80,
    ) -> UsageAnalyticsReport:
        """Aggregate logins, time spent, active sessions, and recent actions."""
        with self._session_factory() as db:
            users = db.scalars(select(AppUserRecord).order_by(AppUserRecord.created_at_utc.asc())).all()
            sessions = db.scalars(
                select(UserSessionRecord).order_by(UserSessionRecord.login_at_utc.desc())
            ).all()
            events = db.scalars(
                select(UserActivityLogRecord)
                .order_by(UserActivityLogRecord.id.desc())
                .limit(event_limit)
            ).all()

        agg_by_user: dict[str, dict[str, float | int]] = {}
        total_time = 0.0
        active_count = 0
        for s in sessions:
            total_time += float(s.duration_seconds)
            if s.is_active:
                active_count += 1
            bucket = agg_by_user.setdefault(
                s.username,
                {"login_count": 0, "total_time": 0.0, "interactions": 0},
            )
            bucket["login_count"] = int(bucket["login_count"]) + 1
            bucket["total_time"] = float(bucket["total_time"]) + float(s.duration_seconds)
            bucket["interactions"] = int(bucket["interactions"]) + int(s.interaction_count)

        user_summaries = [
            UserUsageSummary(
                username=u.username,
                full_name=u.full_name,
                role=u.role,
                login_count=int(agg_by_user.get(u.username, {}).get("login_count", 0)),
                total_time_seconds=round(float(agg_by_user.get(u.username, {}).get("total_time", 0.0)), 2),
                total_time_formatted=format_duration(
                    float(agg_by_user.get(u.username, {}).get("total_time", 0.0))
                ),
                total_interactions=int(agg_by_user.get(u.username, {}).get("interactions", 0)),
                last_login_at_utc=_as_utc(u.last_login_at_utc) if u.last_login_at_utc else None,
            )
            for u in users
        ]
        user_summaries.sort(key=lambda x: x.total_time_seconds, reverse=True)

        recent_sessions = [
            SessionLogItem(
                session_uuid=s.session_uuid[:12],
                username=s.username,
                login_at_utc=_as_utc(s.login_at_utc),
                last_seen_utc=_as_utc(s.last_seen_utc),
                logout_at_utc=_as_utc(s.logout_at_utc) if s.logout_at_utc else None,
                duration_seconds=round(float(s.duration_seconds), 2),
                duration_formatted=format_duration(float(s.duration_seconds)),
                interaction_count=int(s.interaction_count),
                is_active=bool(s.is_active),
            )
            for s in sessions[:session_limit]
        ]

        recent_events = [
            ActivityLogItem(
                username=e.username,
                event_type=e.event_type,
                detail=e.detail or "",
                created_at_utc=_as_utc(e.created_at_utc),
            )
            for e in events
        ]

        return UsageAnalyticsReport(
            total_users=len(users),
            total_sessions=len(sessions),
            active_sessions=active_count,
            total_time_seconds=round(total_time, 2),
            total_time_formatted=format_duration(total_time),
            users=user_summaries,
            recent_sessions=recent_sessions,
            recent_events=recent_events,
        )
