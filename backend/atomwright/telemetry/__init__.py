"""Structured telemetry emitter (MERGE_CONTRACT §9).

Every event is one `TelemetryEvent` JSON line, written to stdout and, when `ATOMWRIGHT_TELEMETRY_FILE`
is set, also appended to that file (§6, §9.1). Events below `ATOMWRIGHT_LOG_LEVEL` (default `info`)
are dropped. `request_id` comes from a ContextVar that the API middleware sets from `X-Request-ID`.

Usage:
    from atomwright.telemetry import emit
    emit("ai.extract", "extract.failed", level="warning", code="AI_BAD_OUTPUT",
         duration_ms=812, data={"attempts": 2, "model": "qwen3:4b-instruct"})

Tests capture events with `capture()` (or the `telemetry_events` fixture in backend/tests/conftest.py).
Callers are responsible for the §9.1 data rules: no full prompt text at `info`, raw model replies
(≤ 2000 chars) only at `debug`/`warning`.
"""
from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any

from atomwright.contracts.telemetry import TelemetryEvent

ENV_TELEMETRY_FILE = "ATOMWRIGHT_TELEMETRY_FILE"
ENV_LOG_LEVEL = "ATOMWRIGHT_LOG_LEVEL"
DEFAULT_LOG_LEVEL = "info"
LEVELS: dict[str, int] = {"debug": 10, "info": 20, "warning": 30, "error": 40}

Sink = Callable[[TelemetryEvent, str], None]  # receives the event and its JSON line (no newline)

_request_id: ContextVar[str | None] = ContextVar("atomwright_request_id", default=None)
_lock = threading.Lock()
_extra_sinks: list[Sink] = []


# --- request id (set by the API middleware) ------------------------------------------------

def set_request_id(request_id: str | None) -> Token[str | None]:
    """Bind the current request id; returns a token for reset_request_id()."""
    return _request_id.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    _request_id.reset(token)


def current_request_id() -> str | None:
    return _request_id.get()


# --- configuration (read on every emit, so env changes apply immediately) -------------------

def min_level() -> str:
    """The configured minimum level. An unknown ATOMWRIGHT_LOG_LEVEL value falls back to `info`."""
    value = os.environ.get(ENV_LOG_LEVEL, DEFAULT_LOG_LEVEL).strip().lower()
    return value if value in LEVELS else DEFAULT_LOG_LEVEL


def is_enabled(level: str) -> bool:
    return LEVELS[level] >= LEVELS[min_level()]


def utc_timestamp() -> str:
    """ISO-8601 UTC with milliseconds and a `Z` suffix, e.g. 2026-12-31T12:15:03.123Z (§9.1)."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --- sinks ----------------------------------------------------------------------------------

def add_sink(sink: Sink) -> None:
    with _lock:
        _extra_sinks.append(sink)


def remove_sink(sink: Sink) -> None:
    with _lock:
        if sink in _extra_sinks:
            _extra_sinks.remove(sink)


@contextmanager
def capture() -> Iterator[list[TelemetryEvent]]:
    """Collect every event emitted (after level filtering) while the block runs."""
    events: list[TelemetryEvent] = []

    def sink(event: TelemetryEvent, _line: str) -> None:
        events.append(event)

    add_sink(sink)
    try:
        yield events
    finally:
        remove_sink(sink)


def _write_stdout(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _append_file(path: str, line: str) -> None:
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
    except OSError as exc:
        # Telemetry must never break a request. Report the sink failure on stderr and carry on;
        # the stdout copy of the event has already been written.
        sys.stderr.write(f"atomwright telemetry: cannot append to {path}: {exc}\n")
        sys.stderr.flush()


# --- emit -----------------------------------------------------------------------------------

def emit(
    component: str,
    event: str,
    *,
    level: str = "info",
    code: str | None = None,
    run_id: str | None = None,
    project: str | None = None,
    duration_ms: int | None = None,
    data: dict[str, Any] | None = None,
) -> TelemetryEvent | None:
    """Build, filter and write one TelemetryEvent. Returns the event, or None if filtered out.

    An invalid component or level raises (pydantic ValidationError / KeyError): that is a
    programming error and must surface in tests, not be hidden.
    """
    if level not in LEVELS:
        raise KeyError(f"unknown telemetry level {level!r}")
    if not is_enabled(level):
        return None
    record = TelemetryEvent(
        ts=utc_timestamp(),
        level=level,
        component=component,
        event=event,
        code=code,
        run_id=run_id,
        project=project,
        request_id=current_request_id(),
        duration_ms=duration_ms,
        data=dict(data) if data else {},
    )
    line = record.model_dump_json()
    path = os.environ.get(ENV_TELEMETRY_FILE) or None
    with _lock:
        _write_stdout(line)
        if path:
            _append_file(path, line)
        sinks = list(_extra_sinks)
    for sink in sinks:
        sink(record, line)
    return record
