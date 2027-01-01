"""Prompt → ParseResponse, as POST /api/parse does it (API_AND_SCHEMA §2.3, §4.4). J-internal.

check_model_ready() is the route's preflight: one health probe, so an offline Ollama or a missing model
fails at once instead of after the extraction timeout. parse_prompt() = run_extraction →
normalize_extraction → validate → merge_parse_issues, plus the `validator/validate.completed` event.
LLM failures propagate as LLMError; error_for() turns one into the HTTP status, code and exact message
of API §6.3 (the AI_TIMEOUT message uses the configured seconds).
"""
import time

from atomwright import telemetry
from atomwright.contracts import codes
from atomwright.contracts.formatting import fmt_v
from atomwright.contracts.llm import LLMError, LLMModelMissing, LLMUnavailable
from atomwright.contracts.models import ParseResponse, ValidationResult
from atomwright.validation import merge_parse_issues, validate

from .extract import ExtractionClient, run_extraction
from .health import probe
from .normalize import normalize_extraction
from .prompts import PROMPT_VERSION


def emit_validate_completed(result: ValidationResult, *, source: str) -> None:
    """`validator/validate.completed` (MERGE_CONTRACT §9.2 F-05/F-06). `source` = "parse" | "validate"."""
    telemetry.emit("validator", "validate.completed", data={
        "ok": result.ok, "error_codes": [e.code for e in result.errors],
        "warning_codes": [w.code for w in result.warnings], "source": source})


def check_model_ready(url: str, model: str) -> None:
    """Probe Ollama before extracting. Offline → LLMUnavailable, model not installed → LLMModelMissing.
    Either is also reported as `ai.extract/extract.failed` with `data.attempts` 0, so the parse request
    carries both MERGE_CONTRACT §9.2 events of F-01/F-03 (the probe emits `ai.health/health.probe`)."""
    health = probe(url, model)
    if health.status == "online":
        return
    detail = health.detail or ""
    exc: LLMError = LLMUnavailable(detail) if health.status == "offline" else LLMModelMissing(detail)
    telemetry.emit("ai.extract", "extract.failed", level="warning", code=exc.code, data={
        "model": model, "attempts": 0, "prompt_version": PROMPT_VERSION, "reason": f"health probe: {health.status}"})
    raise exc


def parse_prompt(prompt: str, *, client: ExtractionClient, deadline_s: float) -> ParseResponse:
    start = time.monotonic()
    extraction, _attempts = run_extraction(client, prompt, deadline_s=deadline_s)
    prefill, issues = normalize_extraction(extraction)
    validation = merge_parse_issues(validate(prefill), issues)
    emit_validate_completed(validation, source="parse")
    return ParseResponse(extraction=extraction, prefill=prefill, validation=validation, model=client.model,
                         latency_ms=round((time.monotonic() - start) * 1000))


def error_for(exc: LLMError, *, url: str, model: str, timeout_s: float) -> tuple[int, str, str]:
    """(HTTP status, code, exact message) for an LLM failure."""
    code = exc.code if exc.code in codes.CATALOGUE else codes.AI_BAD_OUTPUT
    params = {codes.OLLAMA_UNREACHABLE: {"url": url}, codes.MODEL_NOT_FOUND: {"model": model},
              codes.AI_TIMEOUT: {"s": fmt_v(timeout_s)}}.get(code, {})
    status = codes.CATALOGUE[code].http_status or 502
    return status, code, codes.render(code, **params)
