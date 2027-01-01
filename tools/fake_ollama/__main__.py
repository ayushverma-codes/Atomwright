"""Fake Ollama server (Phase 1 task 5.1; MERGE_CONTRACT §11.1). Standard library only; dev and test only.

    python -m tools.fake_ollama --port 11500 --scenario <ok|malformed|off_schema|slow|model_missing|think_wrapped|fabricated_summary>

Faithful to the parts of the Ollama API the app uses:
  GET  /api/tags        {"models": [...]} listing the served model (empty in `model_missing`)
  POST /api/chat        non-streaming reply {"model", "created_at", "message": {"role", "content"}, "done", ...};
                        with "stream" absent or true, the same content as NDJSON chunks (Ollama's default)
                        unknown model → 404 {"error": "model \"<m>\" not found, try pulling it first"}
Test-only endpoints:
  POST /__scenario      {"scenario": "<name>"} switches at runtime and clears the recorded request;
                        optional "extraction": {...} replaces the `ok` extraction reply (e.g. aluminium)
  GET  /__scenario      {"scenario": "<name>"}
  GET  /__last_request  the last /api/chat request body (null if none), so tests can assert the options

A request with a "format" key is an extraction call; without it, a summary call. On start the server
prints one line `fake_ollama listening on http://<host>:<port>` to stdout (useful with --port 0).
"""
import argparse
import json
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCENARIOS = ("ok", "malformed", "off_schema", "slow", "model_missing", "think_wrapped", "fabricated_summary")
DEFAULT_MODEL = "qwen3:4b-instruct"

OK_EXTRACTION = {
    "material_requested": "copper",
    "material_source": "explicit",
    "temperature": {"value": 300, "unit": "K", "source": "explicit"},
    "atoms": {"value": 500, "unit": None, "source": "explicit"},
    "run_length": {"value": 20, "unit": "ps", "source": "explicit"},
    "pressure": {"value": None, "unit": None, "source": "absent"},
    "unsupported_requests": [],
}
OFF_SCHEMA_EXTRACTION = {"material": "copper", "temp": 300}

# 80–150 words, no digits.
OK_SUMMARY = (
    "The molecular dynamics simulation of the copper crystal finished normally under constant temperature "
    "and pressure conditions. After the initial equilibration the system settled into a stable state, and "
    "the reported averages were taken over the second half of the run only. The temperature stayed close "
    "to the requested set point, which shows that the thermostat behaved as expected. The potential energy "
    "per atom and the density fluctuated around steady values with small standard deviations, consistent "
    "with a well equilibrated solid at this temperature. No warnings or errors were reported by the "
    "simulation engine. These results describe a small periodic crystal and should be read as a quick "
    "estimate rather than a converged material property."
)
# 80–150 words containing a fabricated density (CHECKLIST C3.12).
FABRICATED_SUMMARY = (
    "The molecular dynamics simulation of the copper crystal finished normally under constant temperature "
    "and pressure conditions. After equilibration the system settled into a stable state, and the averages "
    "were taken over the second half of the run. The temperature stayed close to the requested set point. "
    "The potential energy per atom fluctuated around a steady value, and the average density was "
    "8.95 g/cm³, which is consistent with a well equilibrated solid. No warnings or errors were reported "
    "by the simulation engine. These results describe a small periodic crystal and should be read as a "
    "quick estimate rather than a converged material property."
)
THINK_PREFIX = "<think>\nThe user wants a simulation. I should transcribe the stated values without converting them.\n</think>\n"


class State:
    def __init__(self, scenario: str, model: str, slow_seconds: float):
        self.lock = threading.Lock()
        self.scenario = scenario
        self.model = model
        self.slow_seconds = slow_seconds
        self.extraction_override: dict | None = None
        self.last_request: object = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _same_model(requested: str, served: str) -> bool:
    def norm(name: str) -> str:
        return name if ":" in name else f"{name}:latest"
    return norm(requested) == norm(served)


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        server_version = "fake-ollama/1.0"

        def log_message(self, format, *args):  # keep test output quiet
            return

        def _json(self, status: int, payload) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            return json.loads(raw.decode("utf-8")) if raw else None

        def do_GET(self):
            if self.path == "/api/tags":
                with state.lock:
                    scenario, model = state.scenario, state.model
                models = [] if scenario == "model_missing" else [{
                    "name": model, "model": model, "modified_at": "2026-12-01T00:00:00Z", "size": 2_500_000_000,
                    "digest": "0" * 64,
                    "details": {"format": "gguf", "family": "qwen3", "parameter_size": "4.0B",
                                "quantization_level": "Q4_K_M"},
                }]
                return self._json(200, {"models": models})
            if self.path == "/__scenario":
                with state.lock:
                    return self._json(200, {"scenario": state.scenario})
            if self.path == "/__last_request":
                with state.lock:
                    return self._json(200, state.last_request)
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = self._body()
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "invalid JSON body"})
            if self.path == "/__scenario":
                return self._set_scenario(body)
            if self.path == "/api/chat":
                return self._chat(body)
            return self._json(404, {"error": "not found"})

        def _set_scenario(self, body):
            if not isinstance(body, dict) or body.get("scenario") not in SCENARIOS:
                return self._json(400, {"error": f"scenario must be one of {', '.join(SCENARIOS)}"})
            override = body.get("extraction")
            if override is not None and not isinstance(override, dict):
                return self._json(400, {"error": "extraction must be an object"})
            with state.lock:
                state.scenario = body["scenario"]
                state.extraction_override = override
                state.last_request = None
            return self._json(200, {"scenario": body["scenario"]})

        def _chat(self, body):
            if not isinstance(body, dict):
                return self._json(400, {"error": "request body must be a JSON object"})
            with state.lock:
                state.last_request = body
                scenario, served = state.scenario, state.model
                override, slow_seconds = state.extraction_override, state.slow_seconds
            model = str(body.get("model", ""))
            if scenario == "model_missing" or not _same_model(model, served):
                return self._json(404, {"error": f'model "{model}" not found, try pulling it first'})
            if scenario == "slow":
                time.sleep(slow_seconds)
            content = self._content(scenario, "format" in body, override)
            if body.get("stream", True) is False:
                return self._json(200, {
                    "model": model, "created_at": _now(),
                    "message": {"role": "assistant", "content": content},
                    "done_reason": "stop", "done": True,
                    "total_duration": 1_000_000, "load_duration": 0, "prompt_eval_count": 1,
                    "eval_count": max(1, len(content.split())),
                })
            chunks = [
                {"model": model, "created_at": _now(), "message": {"role": "assistant", "content": content}, "done": False},
                {"model": model, "created_at": _now(), "message": {"role": "assistant", "content": ""},
                 "done_reason": "stop", "done": True},
            ]
            data = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        @staticmethod
        def _content(scenario: str, is_extraction: bool, override: dict | None) -> str:
            ok_extraction = json.dumps(override if override is not None else OK_EXTRACTION, ensure_ascii=False)
            if scenario == "malformed":
                return "not json"
            if is_extraction:
                if scenario == "off_schema":
                    return json.dumps(OFF_SCHEMA_EXTRACTION)
                if scenario == "think_wrapped":
                    return THINK_PREFIX + ok_extraction
                return ok_extraction  # ok, slow, fabricated_summary
            if scenario == "fabricated_summary":
                return FABRICATED_SUMMARY
            if scenario == "think_wrapped":
                return THINK_PREFIX + OK_SUMMARY
            return OK_SUMMARY  # ok, slow, off_schema

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.fake_ollama", description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11500, help="0 picks a free port (printed on start)")
    parser.add_argument("--scenario", choices=SCENARIOS, default="ok")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model name listed by /api/tags")
    parser.add_argument("--slow-seconds", type=float, default=60.0, help="delay used by the `slow` scenario")
    args = parser.parse_args(argv)

    state = State(args.scenario, args.model, args.slow_seconds)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.daemon_threads = True
    host, port = server.server_address[:2]
    print(f"fake_ollama listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
