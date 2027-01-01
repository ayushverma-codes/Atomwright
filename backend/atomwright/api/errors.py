"""Error envelope, per-route request-parse mapping and the request context (Phase 1 task 7.1).

Every non-2xx response is an `ErrorEnvelope` (API_AND_SCHEMA §1, §4.6) whose code and message come from
`contracts/codes.py`:
- ApiError(code, ...)                  → the code's catalogue status and rendered message;
- RequestValidationError               → per route (MERGE_CONTRACT §3.6): POST /api/parse → 422
                                         PROMPT_INVALID; PUT /api/config → 422 CONFIG_INVALID naming the
                                         field; POST /api/projects → 400 PROJECT_NAME_INVALID; any other →
                                         422 VALIDATION_FAILED. FastAPI's default 422 body is never sent;
- StarletteHTTPException (no route)    → 404 NOT_FOUND `Not found.` (a known path with the wrong method
                                         counts as no route, so every client-visible code stays in the
                                         catalogue);
- any other exception                  → 500 INTERNAL_ERROR with a generic message; the exception text
                                         goes to telemetry (`api/request.error`) only.
Every 4xx envelope emits `api/request.rejected` (data.status, data.path = route template, data.method)
unless a more specific MERGE_CONTRACT §9.2 event already carried its code (`ApiError(emitted=True)`).

RequestContextMiddleware (pure ASGI, outermost of ours): takes `X-Request-ID` when it matches
^[A-Za-z0-9._:-]{1,64}$, otherwise generates one; binds it to the telemetry ContextVar for the whole
request (handlers, thread-pool routes, the 500 path) and echoes it on every response.
"""
import re
import uuid
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from atomwright import telemetry
from atomwright.contracts import codes
from atomwright.contracts.models import ErrorBody, ErrorEnvelope

REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,64}")

# Not in the API §6 catalogue: the docs ask for "a generic message" on unexpected exceptions without
# naming a code. Kept here, not in contracts/, until Ayush agrees on one (open item in the PR).
INTERNAL_ERROR = "INTERNAL_ERROR"
INTERNAL_ERROR_MESSAGE = "Something went wrong inside Atomwright. Please try again."

# (method, route template) → code for a request body that fails Pydantic parsing (MERGE_CONTRACT §3.6)
PARSE_FAILURE_CODES: dict[tuple[str, str], str] = {
    ("POST", "/api/parse"): codes.PROMPT_INVALID,
    ("PUT", "/api/config"): codes.CONFIG_INVALID,
    ("POST", "/api/projects"): codes.PROJECT_NAME_INVALID,
}


class ApiError(Exception):
    """An error response. `status` and `message` default to the code's catalogue entry; `params` fill
    the message placeholders. `emitted=True` means a specific §9.2 event already carried the code."""

    def __init__(self, code: str, *, status: int | None = None, message: str | None = None,
                 params: dict[str, Any] | None = None, details: dict | None = None, emitted: bool = False):
        spec = codes.CATALOGUE[code]
        self.code = code
        self.status = status or spec.http_status or 500
        self.message = message if message is not None else codes.render(code, **(params or {}))
        self.details = details
        self.emitted = emitted
        super().__init__(f"{code}: {self.message}")


def envelope(code: str, message: str, details: dict | None = None) -> dict:
    return ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details)).model_dump(mode="json")


def route_path(request: Request) -> str:
    """The matched route template (e.g. /api/parse), or the raw path when no route matched."""
    route = request.scope.get("route")
    return getattr(route, "path", None) or request.url.path[:200]


def error_response(request: Request, *, code: str, status: int, message: str,
                   details: dict | None = None, emitted: bool = False) -> JSONResponse:
    if 400 <= status < 500 and not emitted:
        telemetry.emit("api", "request.rejected", code=code,
                       data={"status": status, "path": route_path(request), "method": request.method})
    return JSONResponse(status_code=status, content=envelope(code, message, details))


async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(request, code=exc.code, status=exc.status, message=exc.message,
                          details=exc.details, emitted=exc.emitted)


def _first_field(exc: RequestValidationError) -> str:
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        if loc:
            return loc[0]
    return "body"


async def handle_request_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    code = PARSE_FAILURE_CODES.get((request.method, route_path(request)), codes.VALIDATION_FAILED)
    params = {"field": _first_field(exc)} if code == codes.CONFIG_INVALID else {}
    spec = codes.CATALOGUE[code]
    return error_response(request, code=code, status=spec.http_status or 422, message=codes.render(code, **params))


async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if exc.status_code in (404, 405):
        return error_response(request, code=codes.NOT_FOUND, status=404, message=codes.render(codes.NOT_FOUND))
    if exc.status_code >= 500:
        return JSONResponse(status_code=exc.status_code, content=envelope(INTERNAL_ERROR, INTERNAL_ERROR_MESSAGE))
    return error_response(request, code=codes.VALIDATION_FAILED, status=exc.status_code,
                          message=codes.render(codes.VALIDATION_FAILED))


EXCEPTION_HANDLERS = {
    ApiError: handle_api_error,
    RequestValidationError: handle_request_validation,
    StarletteHTTPException: handle_http_exception,
}


def _incoming_request_id(scope: Scope) -> str | None:
    for name, value in scope.get("headers", []):
        if name == b"x-request-id":
            text = value.decode("latin-1")
            return text if REQUEST_ID_RE.fullmatch(text) else None
    return None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _incoming_request_id(scope) or uuid.uuid4().hex
        started = False

        async def send_with_id(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        token = telemetry.set_request_id(request_id)
        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:  # noqa: BLE001 - the one place that turns crashes into a 500 envelope
            telemetry.emit("api", "request.error", level="error", data={
                "path": scope.get("path", "")[:200], "method": scope.get("method"),
                "exception": f"{type(exc).__name__}: {exc}"[:500]})
            if started:
                raise
            response = JSONResponse(status_code=500, content=envelope(INTERNAL_ERROR, INTERNAL_ERROR_MESSAGE))
            await response(scope, receive, send_with_id)
        finally:
            telemetry.reset_request_id(token)
