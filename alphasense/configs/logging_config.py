"""Structured logging configuration with automatic secret redaction."""

import logging
import re
import sys
from typing import Iterable

from pythonjsonlogger.json import JsonFormatter


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(Bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
    re.compile(r"(api[_-]?key|secret|token|password|authorization)\s*[:=]\s*([^\s,;]+)", re.IGNORECASE),
)


class SecretRedactionFilter(logging.Filter):
    """Mask sensitive tokens and API keys before log records leave the process."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._extra_secrets = [s for s in extra_secrets if s and len(s) >= 6]

    def _redact(self, text: str) -> str:
        redacted = text
        for pattern in _SECRET_PATTERNS:
            redacted = pattern.sub(r"\1=[REDACTED]", redacted)
        for secret in self._extra_secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(
    level: str = "INFO",
    log_format: str = "console",
    extra_secrets: Iterable[str] = (),
) -> None:
    """Configure root logging for AlphaSense in either console or JSON format."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Replace existing handlers so repeated initialization does not duplicate lines.
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(SecretRedactionFilter(extra_secrets=extra_secrets))

    if log_format == "json":
        formatter: logging.Formatter = JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s"
        )
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    handler.setFormatter(formatter)
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
