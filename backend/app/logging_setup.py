"""Structured logging setup for PhotoFlow console and rotating file output."""
from __future__ import annotations

import logging
import os
import sys
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, TextIO

from .config import DATA_DIR

_MANAGED_ATTR = "_photoflow_managed"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"
_CURRENT_LOG_PATH: Path | None = None
_CURRENT_LEVEL_NAME: str = "INFO"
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


def summarize_for_log(
    value: Any,
    *,
    max_items: int = 5,
    max_dict: int = 12,
    max_str: int = 180,
    _depth: int = 0,
) -> Any:
    """Compact large lists, dicts, byte blobs, and strings so logs stay readable."""
    if _depth >= 4:
        return "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__} len={len(value)}>"
    if isinstance(value, str):
        if len(value) <= max_str:
            return value
        return f"{value[:max_str]}... ({len(value):,} chars)"
    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        total = len(seq)
        if total <= max_items:
            summarized = [
                summarize_for_log(item, max_items=max_items, max_dict=max_dict, max_str=max_str, _depth=_depth + 1)
                for item in seq
            ]
            return tuple(summarized) if isinstance(value, tuple) else summarized
        head = ", ".join(
            repr(summarize_for_log(item, max_items=max_items, max_dict=max_dict, max_str=max_str, _depth=_depth + 1))
            for item in seq[:max_items]
        )
        return f"[{head}, ... +{total - max_items:,} more ({total:,} total)]"
    if isinstance(value, dict):
        items = list(value.items())
        out: dict[Any, Any] = {}
        for k, v in items[:max_dict]:
            sk = summarize_for_log(k, max_items=max_items, max_dict=max_dict, max_str=80, _depth=_depth + 1)
            out[sk] = summarize_for_log(v, max_items=max_items, max_dict=max_dict, max_str=max_str, _depth=_depth + 1)
        if len(items) > max_dict:
            out["..."] = f"+{len(items) - max_dict:,} keys"
        return out
    text = repr(value)
    if len(text) > max_str:
        return f"{text[:max_str]}... ({len(text):,} chars)"
    return text


def get_log_status() -> dict[str, Any]:
    path = _CURRENT_LOG_PATH or (Path(os.environ.get("PHOTOFLOW_DATA_DIR", DATA_DIR)) / "photoflow.log").resolve()
    size_bytes = path.stat().st_size if path.is_file() else 0
    return {
        "log_path": str(path),
        "log_level": _CURRENT_LEVEL_NAME,
        "size_bytes": size_bytes,
    }


def read_log_tail(lines: int = 200, log_file: Path | None = None) -> dict[str, Any]:
    path = Path(log_file) if log_file else (_CURRENT_LOG_PATH or (Path(os.environ.get("PHOTOFLOW_DATA_DIR", DATA_DIR)) / "photoflow.log").resolve())
    capped = max(1, min(2000, int(lines)))
    if not path.is_file():
        return {"path": str(path), "lines": [], "total_returned": 0}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        tail = [line.rstrip("\r\n") for line in deque(fh, maxlen=capped)]
    return {"path": str(path), "lines": tail, "total_returned": len(tail)}


def configure_logging(
    *,
    level_name: str | None = None,
    log_file: Path | None = None,
) -> Path:
    """Configure root console + rotating file logging idempotently and return log path."""
    global _CURRENT_LOG_PATH, _CURRENT_LEVEL_NAME
    level = _resolve_level(level_name)
    target_log = Path(log_file or (Path(os.environ.get("PHOTOFLOW_DATA_DIR", DATA_DIR)) / "photoflow.log")).resolve()
    target_log.parent.mkdir(parents=True, exist_ok=True)
    _CURRENT_LOG_PATH = target_log
    _CURRENT_LEVEL_NAME = logging.getLevelName(level) if isinstance(logging.getLevelName(level), str) else str(level)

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
