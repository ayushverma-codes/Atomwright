"""Extraction with the retry policy and telemetry (Phase 1 task 6.6; DESIGN F-01..F-06).

run_extraction(client, prompt, deadline_s):
- attempt 1 with SYSTEM_PROMPT;
- only on LLMBadOutput (malformed or off-schema reply), attempt 2 with STRICT_SYSTEM_PROMPT, using the
  remaining time of ONE shared deadline (if none is left, the request fails as AI_TIMEOUT);
- LLMUnavailable / LLMModelMissing / LLMTimeout are never retried.
Telemetry (component ai.extract; every event carries data.model, data.attempts, data.prompt_version):
`extract.retry` (warning, AI_BAD_OUTPUT), `extract.failed` (warning, the error code) and
`extract.completed` (info, data.unsupported_count, data.sources). A reply that failed parsing is attached
as data.raw_reply (≤ 2000 chars) only to the two warning-level events. No prompt text is ever logged.
"""
import time
from typing import Protocol

from atomwright import telemetry
from atomwright.contracts.llm import LLMBadOutput, LLMError, LLMTimeout
from atomwright.contracts.models import Extraction

from .parsing import parse_extraction
from .prompts import PROMPT_VERSION, STRICT_SYSTEM_PROMPT, SYSTEM_PROMPT

RAW_REPLY_LIMIT = 2000


class ExtractionClient(Protocol):
    @property
    def model(self) -> str: ...
    def extract(self, *, system: str, prompt: str, timeout_s: float) -> str: ...


def _attempt(client: ExtractionClient, system: str, prompt: str, timeout_s: float) -> Extraction:
    """One call + parse; raises LLMError. A reply that fails parsing keeps its text on the exception
    (`raw_reply`) for the warning-level telemetry."""
    text = client.extract(system=system, prompt=prompt, timeout_s=timeout_s)
    try:
        return parse_extraction(text)
    except LLMBadOutput as exc:
        exc.raw_reply = text  # type: ignore[attr-defined]
        raise


def run_extraction(client: ExtractionClient, prompt: str, *, deadline_s: float) -> tuple[Extraction, int]:
    start = time.monotonic()
    base = {"model": client.model, "prompt_version": PROMPT_VERSION}

    def event(name: str, exc: LLMError, attempts: int) -> None:
        data = {**base, "attempts": attempts, "reason": str(exc)[:300]}
        raw = getattr(exc, "raw_reply", None)
        if raw is not None:
            data["raw_reply"] = raw[:RAW_REPLY_LIMIT]
        telemetry.emit("ai.extract", name, level="warning", code=exc.code,
                       duration_ms=round((time.monotonic() - start) * 1000), data=data)

    attempts = 1
    try:
        extraction = _attempt(client, SYSTEM_PROMPT, prompt, deadline_s)
    except LLMBadOutput as exc:
        event("extract.retry", exc, attempts=1)
        remaining = deadline_s - (time.monotonic() - start)
        if remaining <= 0:
            timeout = LLMTimeout("no time left for the retry")
            event("extract.failed", timeout, attempts=1)
            raise timeout from None
        attempts = 2
        try:
            extraction = _attempt(client, STRICT_SYSTEM_PROMPT, prompt, remaining)
        except LLMError as exc2:
            event("extract.failed", exc2, attempts=2)
            raise
    except LLMError as exc:  # unavailable, model missing, timeout: never retried
        event("extract.failed", exc, attempts=1)
        raise

    telemetry.emit("ai.extract", "extract.completed", level="info",
                   duration_ms=round((time.monotonic() - start) * 1000), data={
        **base, "attempts": attempts,
        "unsupported_count": len(extraction.unsupported_requests),
        "sources": {"material": extraction.material_source, "temperature": extraction.temperature.source,
                    "atoms": extraction.atoms.source, "run_length": extraction.run_length.source,
                    "pressure": extraction.pressure.source},
    })
    return extraction, attempts
