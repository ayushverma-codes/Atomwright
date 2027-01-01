"""Structured telemetry event. Copied from MERGE_CONTRACT.md §9.1 (contract v1.1.0). Frozen after G0."""
from typing import Any, Literal

from pydantic import BaseModel


class TelemetryEvent(BaseModel):
    schema_version: Literal[1] = 1
    ts: str                         # ISO-8601 UTC with ms, e.g. "2026-12-31T12:15:03.123Z"
    level: Literal["debug", "info", "warning", "error"]
    component: Literal["startup", "api", "ai.health", "ai.extract", "summary",
                       "validator", "template", "runner", "aggregator", "store"]
    event: str                      # dotted name from §9.2
    code: str | None = None         # API §6 code or a telemetry-only code (§9.3); None on success
    run_id: str | None = None
    project: str | None = None
    request_id: str | None = None   # from X-Request-ID
    duration_ms: int | None = None
    data: dict[str, Any] = {}       # small; at info level no full prompt text; raw model replies ≤ 2000 chars, debug/warning only
