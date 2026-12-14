"""Structured logging setup for PhotoFlow console and rotating file output."""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from .config import DATA_DIR

_MANAGED_ATTR = "_photoflow_managed"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"
_ANSI_RESET = "\033[0m"
_LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",     # cyan
    logging.INFO: "\033[32m",      # green
    logging.WARNING: "\033[33m",   # yellow
    logging.ERROR: "\033[31m",     # red
    logging.CRITICAL: "\033[1;31m",
}

_QUIET_LOGGERS: tuple[tuple[str, int], ...] = (
    ("uvicorn.access", logging.WARNING),
    ("httpx", logging.WARNING),
    ("httpcore", logging.WARNING),
    ("urllib3", logging.WARNING),
    ("filelock", logging.WARNING),
    ("PIL", logging.WARNING),
    ("matplotlib", logging.WARNING),
    ("huggingface_hub", logging.WARNING),
    ("ultralytics", logging.WARNING),
    ("transformers", logging.ERROR),
)


class _PhotoFlowFormatter(logging.Formatter):
    """Consistent, aligned formatter with optional TTY color on console level labels."""

    def __init__(self, *, use_color: bool = False) -> None:
        super().__init__(datefmt=_DEFAULT_DATEFMT)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        ms = f"{int(record.msecs):03d}"
        level_text = f"{record.levelname:<7}"
        if self.use_color:
            color = _LEVEL_COLORS.get(record.levelno)
            if color:
                level_text = f"{color}{level_text}{_ANSI_RESET}"

        message = record.getMessage()
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            message = f"{message}\n{record.exc_text}"
        if record.stack_info:
            message = f"{message}\n{self.formatStack(record.stack_info)}"

        return f"{timestamp}.{ms} | {level_text} | {record.name:<22} | {message}"


def _supports_color(stream: TextIO | None) -> bool:
    if stream is None or os.environ.get("NO_COLOR"):
        return False
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _resolve_level(level_name: str | None) -> int:
    raw = (level_name or os.environ.get("PHOTOFLOW_LOG_LEVEL") or "INFO").strip().upper()
    if raw.isdigit():
        return int(raw)
    value = logging.getLevelName(raw)
    return value if isinstance(value, int) else logging.INFO


def configure_logging(
    *,
    level_name: str | None = None,
    log_file: Path | None = None,
) -> Path:
    """Configure root console + rotating file logging idempotently and return log path."""
    level = _resolve_level(level_name)
    target_log = Path(log_file or (Path(os.environ.get("PHOTOFLOW_DATA_DIR", DATA_DIR)) / "photoflow.log")).resolve()
    target_log.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)

    # Remove previously attached PhotoFlow handlers without disturbing test/host handlers.
    for existing in list(root.handlers):
        if getattr(existing, _MANAGED_ATTR, False):
            root.removeHandler(existing)
            try:
                existing.close()
            except Exception:
                pass

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(_PhotoFlowFormatter(use_color=_supports_color(sys.stderr)))
    setattr(console, _MANAGED_ATTR, "console")
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        target_log,
        maxBytes=8 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(_PhotoFlowFormatter(use_color=False))
    setattr(file_handler, _MANAGED_ATTR, "file")
    root.addHandler(file_handler)

    for logger_name, quiet_level in _QUIET_LOGGERS:
        target_level = logging.INFO if level <= logging.DEBUG and quiet_level > logging.INFO else quiet_level
        logging.getLogger(logger_name).setLevel(target_level)

    logging.captureWarnings(True)
    return target_log
