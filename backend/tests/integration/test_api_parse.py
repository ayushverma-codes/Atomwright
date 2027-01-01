"""POST /api/parse over HTTP against tools/fake_ollama (Phase 1 task 7.3; P1-D3..P1-D6, P1-D9 path,
P1-E2, P1-E5, P1-E6; MERGE_CONTRACT §3.6, §9.2)."""
import pytest

PROMPT = "Simulate copper at 300 K with 500 atoms for 20 ps"
PROMPT_INVALID = {"error": {"code": "PROMPT_INVALID",
                            "message": "Please enter a request between 1 and 2000 characters.", "details": None}}


def post(client, body, **headers):
    return client.post("/api/parse", json=body, headers=headers)


def seen(events):
    return [(e.component, e.event, e.code) for e in events
            if e.component in ("ai.health", "ai.extract", "validator", "api")]


def test_happy_path(client, telemetry_events):
    r = post(client, {"prompt": PROMPT}, **{"X-Request-ID": "P-00"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "P-00"
    body = r.json()
    assert set(body) == {"extraction", "prefill", "validation", "model", "latency_ms"}
    assert body["model"] == "qwen3:4b-instruct" and isinstance(body["latency_ms"], int)
    assert body["prefill"] == {
        "material": "Cu", "temperature": 300, "temperature_unit": "K", "atoms": 500, "run_length": 20,
        "run_length_unit": "ps", "pressure": None, "pressure_unit": "atm",
        "sources": {"material": "explicit", "temperature": "explicit", "atoms": "explicit", "run_length": "explicit",
                    "pressure": "absent"}}
    assert body["validation"]["ok"] is True and body["validation"]["warnings"] == []
    assert seen(telemetry_events) == [("ai.extract", "extract.completed", None),
                                      ("validator", "validate.completed", None)]
    assert all(e.request_id == "P-00" for e in telemetry_events)
    done = telemetry_events[-1].data
    assert done["source"] == "parse" and done["ok"] is True and done["error_codes"] == []


def test_think_wrapped_same_as_ok(client, fake_ollama):
    plain = post(client, {"prompt": PROMPT}).json()["extraction"]
    fake_ollama.set_scenario("think_wrapped")
    r = post(client, {"prompt": PROMPT})
    assert r.status_code == 200 and r.json()["extraction"] == plain


def test_malformed_is_502_after_two_attempts(client, fake_ollama, telemetry_events):  # C3.5, F-04
    fake_ollama.set_scenario("malformed")
    r = post(client, {"prompt": PROMPT})
    assert r.status_code == 502
    assert r.json()["error"] == {
        "code": "AI_BAD_OUTPUT", "details": None,
        "message": "The AI response could not be understood. Please fill in or correct the form manually."}
    assert seen(telemetry_events) == [("ai.extract", "extract.retry", "AI_BAD_OUTPUT"),
                                      ("ai.extract", "extract.failed", "AI_BAD_OUTPUT")]
    assert telemetry_events[-1].data["attempts"] == 2


def test_off_schema_is_502_never_defaults(client, fake_ollama):
    fake_ollama.set_scenario("off_schema")
    r = post(client, {"prompt": PROMPT})
    assert r.status_code == 502 and r.json()["error"]["code"] == "AI_BAD_OUTPUT"


def test_slow_is_504_with_configured_seconds(client, fake_ollama, monkeypatch, telemetry_events):  # C3.6, F-02
    monkeypatch.setenv("ATOMWRIGHT_PARSE_TIMEOUT_S", "1.5")
    fake_ollama.set_scenario("slow")
    r = post(client, {"prompt": PROMPT})
    assert r.status_code == 504
    assert r.json()["error"]["message"] == \
        "The AI assistant did not respond within 1.5 s. Try again or fill in the form manually."
    failed = [e for e in telemetry_events if e.event == "extract.failed"]
    assert [(e.code, e.data["attempts"]) for e in failed] == [("AI_TIMEOUT", 1)]


def test_model_missing_fails_at_the_preflight(client, fake_ollama, telemetry_events):  # F-03
    fake_ollama.set_scenario("model_missing")
    r = post(client, {"prompt": PROMPT})
    assert r.status_code == 503
    assert r.json()["error"]["message"] == \
        'Model "qwen3:4b-instruct" is not installed in Ollama. Run: ollama pull qwen3:4b-instruct'
    assert seen(telemetry_events) == [("ai.health", "health.probe", "MODEL_NOT_FOUND"),
                                      ("ai.extract", "extract.failed", "MODEL_NOT_FOUND")]
    assert telemetry_events[-1].data["attempts"] == 0
    assert fake_ollama.last_request() is None  # /api/chat was never called


def test_unreachable(client, monkeypatch, telemetry_events):  # F-01, F-17
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", "http://127.0.0.1:1")
    r = post(client, {"prompt": PROMPT})
    assert r.status_code == 503
    assert r.json()["error"] == {"code": "OLLAMA_UNREACHABLE", "details": None, "message":
                                 "AI assistant is offline (could not reach Ollama at http://127.0.0.1:1). "
                                 "You can still fill in the form manually."}
    assert seen(telemetry_events) == [("ai.health", "health.probe", "OLLAMA_UNREACHABLE"),
                                      ("ai.extract", "extract.failed", "OLLAMA_UNREACHABLE")]


def test_advisory_errors_are_still_200(client, fake_ollama):
    reply = {
        "material_requested": "aluminium", "material_source": "explicit",
        "temperature": {"value": 300, "unit": "K", "source": "explicit"},
        "atoms": {"value": 500, "unit": None, "source": "explicit"},
        "run_length": {"value": 20, "unit": "ps", "source": "explicit"},
        "pressure": {"value": None, "unit": None, "source": "absent"}, "unsupported_requests": ["plot the RDF"]}
    fake_ollama.set_scenario("ok", extraction=reply)
    body = post(client, {"prompt": "Simulate aluminium at 300 K with 500 atoms for 20 ps and plot the RDF"}).json()
    assert body["prefill"]["material"] == "aluminium"
    assert [e["code"] for e in body["validation"]["errors"]] == ["MATERIAL_UNSUPPORTED"]
    assert [w["code"] for w in body["validation"]["warnings"]] == ["REQUEST_PARTS_IGNORED"]


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "x" * 2001}, {}, {"prompt": 5}, {"text": PROMPT}],
                         ids=["empty", "2001_chars", "no_prompt", "not_a_string", "wrong_key"])
def test_prompt_invalid(client, telemetry_events, body):  # P1-E2
    r = post(client, body)
    assert r.status_code == 422 and r.json() == PROMPT_INVALID
    assert seen(telemetry_events) == [("api", "request.rejected", "PROMPT_INVALID")]
    assert telemetry_events[0].data == {"status": 422, "path": "/api/parse", "method": "POST"}


@pytest.mark.parametrize("content", ["not json", "", '["a list"]'])
def test_prompt_invalid_for_bad_bodies(client, content):
    r = client.post("/api/parse", content=content, headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json() == PROMPT_INVALID


def test_2000_chars_is_accepted(client):
    assert post(client, {"prompt": "y" * 2000}).status_code == 200


def test_no_prompt_text_in_telemetry(client, fake_ollama, telemetry_events):  # P1-E6
    marker = "SECRET-PROMPT-MARKER"
    post(client, {"prompt": f"{PROMPT} {marker}"})
    fake_ollama.set_scenario("malformed")
    post(client, {"prompt": f"{PROMPT} {marker}"})
    assert telemetry_events and all(marker not in e.model_dump_json() for e in telemetry_events)
