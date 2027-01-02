"""Centralized, type-safe application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application settings loaded from environment variables or a `.env` file.

    All external API secrets use `SecretStr` so they are masked automatically in
    logs, tracebacks, and string representations.
    """

    model_config = SettingsConfigDict(
        env_prefix="ALPHASENSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ---
    env: Literal["development", "staging", "production", "test"] = "development"
    app_name: str = "AlphaSense"
    debug: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["console", "json"] = "console"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)

    # --- Database & Cache ---
    database_url: str = "sqlite:///./alphasense_dev.db"
    redis_url: str = ""

    # --- Upstox API (Live Brokerage & Market Data) ---
    upstox_api_key: SecretStr = SecretStr("")
    upstox_api_secret: SecretStr = SecretStr("")
    upstox_redirect_uri: str = "http://127.0.0.1:8000/api/v1/auth/upstox/callback"
    upstox_access_token: SecretStr = SecretStr("")
    upstox_market_token: SecretStr = SecretStr("")

    # --- Optional Bootstrap Admin Account (Username/Password Login) ---
    admin_username: str = ""
    admin_password: SecretStr = SecretStr("")

    # --- Historical & Fundamental Providers ---
    fmp_api_key: SecretStr = SecretStr("")

    # --- News & LLM Intelligence ---
    newsapi_key: SecretStr = SecretStr("")
    llm_provider: Literal["openai", "anthropic", "google", "none"] = "openai"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"

    # --- Indian Market & Risk Defaults ---
    default_capital_inr: float = Field(default=100_000.0, gt=0)
    default_max_loss_pct: float = Field(default=5.0, gt=0, lt=100)
    risk_free_rate_annual: float = Field(default=0.0675, ge=0.0, le=0.25)
    market_timezone: str = "Asia/Kolkata"

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        """Ensure the database URL is non-empty and uses a supported SQLAlchemy scheme."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("database_url cannot be empty.")
        if "://" not in stripped:
            raise ValueError("database_url must be a valid SQLAlchemy connection URL.")
        return stripped

    @property
    def is_upstox_configured(self) -> bool:
        """Return True when Upstox API credentials or an active token are present."""
        has_creds = bool(
            self.upstox_api_key.get_secret_value().strip()
            and self.upstox_api_secret.get_secret_value().strip()
        )
        has_token = bool(self.upstox_access_token.get_secret_value().strip())
        return has_creds or has_token

    @property
    def is_redis_configured(self) -> bool:
        """Return True when a Redis URL is configured."""
        return bool(self.redis_url.strip())

    def redacted_summary(self) -> dict[str, object]:
        """Return a safe, non-secret summary of runtime configuration for diagnostics."""
        return {
            "app_name": self.app_name,
            "env": self.env,
            "debug": self.debug,
            "market_timezone": self.market_timezone,
            "risk_free_rate_annual": self.risk_free_rate_annual,
            "database_backend": self.database_url.split("://", 1)[0],
            "cache_backend": "redis" if self.is_redis_configured else "in_memory",
            "upstox_configured": self.is_upstox_configured,
            "fmp_configured": bool(self.fmp_api_key.get_secret_value().strip()),
            "newsapi_configured": bool(self.newsapi_key.get_secret_value().strip()),
            "llm_configured": bool(self.llm_api_key.get_secret_value().strip()),
        }


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return a cached `AppSettings` singleton."""
    return AppSettings()
