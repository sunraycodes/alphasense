"""Tests for configuration loading, validation, and secret redaction."""

from pydantic import SecretStr, ValidationError
import pytest

from alphasense.configs.settings import AppSettings


def test_default_settings_are_indian_market_ready() -> None:
    settings = AppSettings(_env_file=None)
    assert settings.market_timezone == "Asia/Kolkata"
    assert settings.default_capital_inr == 100_000.0
    assert settings.default_max_loss_pct == 5.0
    assert settings.is_upstox_configured is False


def test_redacted_summary_never_exposes_secrets() -> None:
    secret_value = "super-secret-upstox-key-12345"
    settings = AppSettings(
        _env_file=None,
        upstox_api_key=SecretStr(secret_value),
        upstox_api_secret=SecretStr("another-secret-67890"),
    )
    summary = settings.redacted_summary()
    assert summary["upstox_configured"] is True
    assert secret_value not in str(summary)
    assert "another-secret-67890" not in str(summary)


def test_invalid_database_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, database_url="not-a-valid-url")
