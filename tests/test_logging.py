"""Tests for structured logging and secret redaction."""

import logging

from alphasense.configs.logging_config import SecretRedactionFilter


def test_secret_redaction_filter_masks_keys_and_bearer_tokens() -> None:
    redaction_filter = SecretRedactionFilter(extra_secrets=["raw-secret-value-999"])
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Connecting with api_key=abc12345, Authorization: Bearer myToken.xyz, and raw-secret-value-999",
        args=(),
        exc_info=None,
    )
    assert redaction_filter.filter(record) is True
    assert "abc12345" not in record.msg
    assert "myToken.xyz" not in record.msg
    assert "raw-secret-value-999" not in record.msg
    assert "[REDACTED]" in record.msg
