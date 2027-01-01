"""Day 1 routes (Phase 1 task 7.2; API_AND_SCHEMA §2.1, §2.3; MERGE_CONTRACT §3.6).

GET /api/health, GET/PUT /api/config, POST /api/validate, POST /api/parse. Routes that wait on Ollama
or the disk are plain `def`, so FastAPI runs them in its thread pool and the event loop never blocks.
Settings are read per request (`request.app.state.current_settings()`), so a PUT /api/config applies
to the next request.
"""
import json
from typing import Any

from fastapi import APIRouter, Request

from atomwright.ai import OllamaClient, check_model_ready, emit_validate_completed, error_for, parse_prompt
from atomwright.config import (
    ConfigInvalid,
    ConfigWriteError,
    Settings,
    config_response,
    parse_config_update,
    save_update,
)
from atomwright.contracts import codes
from atomwright.contracts.llm import LLMError
from atomwright.contracts.models import ConfigResponse, HealthResponse, ParseRequest, ParseResponse, ValidationResult
from atomwright.validation import PayloadError, validate_payload

from .errors import ApiError
from .health import health_response

router = APIRouter(prefix="/api")


def current(request: Request) -> Settings:
    return request.app.state.current_settings()


async def json_body(request: Request, on_error: ApiError) -> Any:
    """The request body parsed as JSON; `on_error` is raised for an empty or non-JSON body."""
    raw = await request.body()
    try:
        return json.loads(raw)
    except ValueError:  # includes JSONDecodeError and UnicodeDecodeError
        raise on_error from None


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    return health_response(current(request))


@router.get("/config", response_model=ConfigResponse)
def get_config(request: Request) -> ConfigResponse:
    return config_response(current(request))


@router.put("/config", response_model=ConfigResponse)
async def put_config(request: Request) -> ConfigResponse:
    payload = await json_body(request, ApiError(codes.CONFIG_INVALID, params={"field": "body"}))
    try:
        update = parse_config_update(payload)
    except ConfigInvalid as exc:
        raise ApiError(codes.CONFIG_INVALID, params={"field": exc.field}) from None
    workspace = current(request).workspace
    try:
        save_update(update, workspace)
    except ConfigWriteError:
        raise ApiError(codes.WORKSPACE_UNAVAILABLE) from None
    return config_response(current(request))


@router.post("/validate", response_model=ValidationResult)
async def post_validate(request: Request) -> ValidationResult:
    payload = await json_body(request, ApiError(codes.VALIDATION_FAILED))
    try:
        result = validate_payload(payload)
    except PayloadError:
        raise ApiError(codes.VALIDATION_FAILED) from None
    emit_validate_completed(result, source="validate")
    return result


@router.post("/parse", response_model=ParseResponse)
def post_parse(body: ParseRequest, request: Request) -> ParseResponse:
    s = current(request)
    try:
        check_model_ready(s.ollama_url, s.ollama_model)
        return parse_prompt(body.prompt, client=OllamaClient(s.ollama_url, s.ollama_model),
                            deadline_s=s.parse_timeout_s)
    except LLMError as exc:
        status, code, message = error_for(exc, url=s.ollama_url, model=s.ollama_model, timeout_s=s.parse_timeout_s)
        raise ApiError(code, status=status, message=message, emitted=True) from None
