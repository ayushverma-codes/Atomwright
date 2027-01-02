"""Checker for Ayush's canned API responses, fixtures/api/ (MERGE_CONTRACT §8.5; Phase 1 task 8.1).

Used by backend/tests/contract/test_fixtures_api.py on the real set and by
test_fixtures_api_harness.py on generated sets (task 8.2), so the checker is proven before the real
files arrive. Every check returns readable problem strings instead of stopping at the first one, so a
single run gives Ayush the full list.

index.json: {"version": str, "routes": [{"method", "path", "scenario", "status", "model", "file"}]}.
Per entry:
- `file` exists inside fixtures/api/;
- `model` null → an SSE file: non-empty UTF-8 text made of `event:`/`data:`/`id:`/`retry:` fields,
  `:` comments and blank lines; JSON `data:` payloads get the message check below;
- otherwise `model` names a class in atomwright.contracts and the file passes
  `<Model>.model_validate_json`; `ErrorEnvelope` ⇔ status ≥ 400, and the status equals the code's
  catalogue HTTP status when it has one;
- message check, anywhere in the JSON: every object with a string `code` and `message` (ErrorBody,
  Issue, RunError, SSE payloads) uses a catalogue code that is not telemetry-only, and the message
  matches that code's template (placeholders → `.+`, the ` (from {orig})` fragment optional); an
  Issue's `severity` matches the catalogue's.
"""
import json
import re
from pathlib import Path
from typing import Any

import atomwright.contracts as contracts
from atomwright.contracts import codes

INDEX_MISSING = "fixtures/api/index.json missing (Ayush's G1 artifact)"
ROUTE_KEYS = {"method", "path", "scenario", "status", "model", "file"}
METHODS = {"GET", "POST", "PUT"}
SSE_LINE = re.compile(r"^(?:(?:event|data|id|retry):.*|:.*|)$")
_TOKEN = re.compile(r"\{ \(from \{orig\}\)\}|\{([^{}]+)\}")

# MERGE_CONTRACT §8.5 "Minimum files" (file names without extension; SSE files with their folder).
REQUIRED_FILES = (
    "health_online", "health_offline", "health_model_missing",
    "config", "projects", "project_created", "runs_list",
    "parse_ok_cu300", "parse_refusal_all4", "parse_missing", "parse_inferred",
    "validate_ok_500", "validate_ok_1000_adjusted", "validate_errors_v22",
    "run_accepted", "active_idle", "active_running", "run_running", "run_completed", "run_failed",
    "run_stopped", "run_interrupted",
    "summary_ai", "summary_fallback_offline", "summary_fallback_fidelity",
    "error_ollama_unreachable", "error_model_not_found", "error_ai_timeout", "error_ai_bad_output",
    "error_validation_failed", "error_run_busy", "error_run_not_completed", "error_workspace_unavailable",
    "error_project_name_invalid",
    "sse/reference_run", "sse/failed_run", "sse/stopped_run",
)


class FixtureSetMissing(AssertionError):
    pass


def message_regex(template: str) -> re.Pattern[str]:
    """The catalogue template as a regex: each {placeholder} → `.+`, the ` (from {orig})` fragment optional."""
    parts, pos = [], 0
    for m in _TOKEN.finditer(template):
        parts.append(re.escape(template[pos:m.start()]))
        parts.append(r"(?: \(from .+\))?" if m.group(1) is None else ".+")
        pos = m.end()
    parts.append(re.escape(template[pos:]))
    return re.compile("".join(parts), re.DOTALL)


def message_problems(code: str, message: str, where: str, severity: Any = None) -> list[str]:
    spec = codes.CATALOGUE.get(code)
    if spec is None:
        return [f"{where}: code {code!r} is not in the API §6 catalogue"]
    if spec.telemetry_only:
        return [f"{where}: code {code} is telemetry-only and must never reach a client (MERGE_CONTRACT §9.3)"]
    out = []
    if not message_regex(spec.message).fullmatch(message):
        out.append(f"{where}: message for {code} does not match the catalogue\n"
                   f"    got:      {message!r}\n    template: {spec.message!r}")
    if severity is not None and spec.severity is not None and severity != spec.severity:
        out.append(f"{where}: {code} has severity {severity!r}, the catalogue says {spec.severity!r}")
    return out


def walk_messages(obj: Any, where: str) -> list[str]:
    """message_problems for every {code, message} object anywhere in a parsed JSON value."""
    out: list[str] = []
    if isinstance(obj, dict):
        if isinstance(obj.get("code"), str) and isinstance(obj.get("message"), str):
            out += message_problems(obj["code"], obj["message"], where, obj.get("severity"))
        for key, value in obj.items():
            out += walk_messages(value, f"{where}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            out += walk_messages(value, f"{where}[{i}]")
    return out


def load_index(root: Path) -> dict:
    path = root / "index.json"
    if not path.is_file():
        raise FixtureSetMissing(INDEX_MISSING)
    return json.loads(path.read_text(encoding="utf-8"))


def index_problems(index: Any) -> list[str]:
    if not isinstance(index, dict) or not isinstance(index.get("routes"), list):
        return ['index.json: expected {"version": ..., "routes": [...]}']
    out = [] if isinstance(index.get("version"), str) else ["index.json: `version` must be a string"]
    seen: set[tuple] = set()
    for i, route in enumerate(index["routes"]):
        where = f"index.json routes[{i}]"
        if not isinstance(route, dict) or set(route) != ROUTE_KEYS:
            got = sorted(route) if isinstance(route, dict) else route
            out.append(f"{where}: keys must be exactly {sorted(ROUTE_KEYS)}, got {got}")
            continue
        if route["method"] not in METHODS:
            out.append(f"{where}: method {route['method']!r} is not one of {sorted(METHODS)}")
        if not (isinstance(route["path"], str) and route["path"].startswith("/api/")):
            out.append(f"{where}: path {route['path']!r} must start with /api/")
        if not isinstance(route["status"], int) or isinstance(route["status"], bool):
            out.append(f"{where}: status must be an integer")
        key = (route["method"], route["path"], route["scenario"])
        if key in seen:
            out.append(f"{where}: duplicate route {key}")
        seen.add(key)
    return out


def _resolve(root: Path, name: Any) -> Path | None:
    if not isinstance(name, str) or not name:
        return None
    path = (root / name).resolve()
    return path if path.is_relative_to(root.resolve()) else None


def sse_problems(text: str, where: str) -> list[str]:
    if not text.strip():
        return [f"{where}: SSE file is empty"]
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not SSE_LINE.match(line):
            out.append(f"{where}:{n}: not an SSE line: {line[:80]!r}")
        elif line.startswith("data:"):
            try:
                payload = json.loads(line[5:].strip())
            except ValueError:
                continue
            out += walk_messages(payload, f"{where}:{n}")
    return out


def entry_problems(root: Path, route: dict) -> list[str]:
    where = f"{route['method']} {route['path']} [{route['scenario']}] {route['file']}"
    path = _resolve(root, route["file"])
    if path is None:
        return [f"{where}: `file` must be a path inside fixtures/api/"]
    if not path.is_file():
        return [f"{where}: file not found"]
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [f"{where}: not UTF-8 text"]
    model_name = route["model"]
    if model_name is None:
        return sse_problems(text, where)
    model = getattr(contracts, model_name, None) if isinstance(model_name, str) else None
    if model is None or not hasattr(model, "model_validate_json"):
        return [f"{where}: model {model_name!r} is not a class in atomwright.contracts"]
    try:
        model.model_validate_json(text)
    except ValueError as exc:
        return [f"{where}: does not validate as {model_name}:\n    " + str(exc).replace("\n", "\n    ")]
    data = json.loads(text)
    out = walk_messages(data, where)
    is_error = model_name == "ErrorEnvelope"
    status = route["status"]
    if is_error != (isinstance(status, int) and status >= 400):
        out.append(f"{where}: status {status} with model {model_name} (ErrorEnvelope goes with 4xx/5xx only)")
    if is_error:
        spec = codes.CATALOGUE.get(data["error"]["code"])
        if spec is not None and spec.http_status is not None and spec.http_status != status:
            out.append(f"{where}: status {status}, but {spec.code} is HTTP {spec.http_status} in API §6.3")
    return out


def check_fixture_set(root: Path) -> list[str]:
    """Every problem in the set at `root` (raises FixtureSetMissing if there is no index.json)."""
    index = load_index(root)
    out = index_problems(index)
    if out:
        return out
    for route in index["routes"]:
        out += entry_problems(root, route)
    return out


def missing_required_files(root: Path) -> list[str]:
    listed = {str(Path(r["file"]).with_suffix("")) for r in load_index(root).get("routes", [])
              if isinstance(r, dict) and isinstance(r.get("file"), str)}
    return [name for name in REQUIRED_FILES if name not in listed]
