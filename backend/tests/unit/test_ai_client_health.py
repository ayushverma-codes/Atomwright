"""OllamaClient and the health probe against tools/fake_ollama and httpx.MockTransport (Phase 1 tasks 6.3,
6.4; adherence matrix rows: request options, model missing, unreachable, slow, health probe; P1-A7)."""
import inspect
import json

import httpx
import pytest

from atomwright.ai import OllamaClient, extraction_json_schema, probe
from atomwright.contracts.llm import LLMBadOutput, LLMModelMissing, LLMTextClient, LLMTimeout, LLMUnavailable
from helpers import FakeOllama

MODEL = "qwen3:4b-instruct"
CLOSED = "http://127.0.0.1:1"


def client_for(fake) -> OllamaClient:
    return OllamaClient(fake.url, MODEL)


def mock_client(handler) -> OllamaClient:
    return OllamaClient("http://ollama.test", MODEL, transport=httpx.MockTransport(handler))


# --- client -------------------------------------------------------------------------------------

def test_client_satisfies_the_protocol():  # P1-A7 (second half)
    c = OllamaClient("http://127.0.0.1:11434", MODEL)
    assert isinstance(c, LLMTextClient) and c.model == MODEL


def test_extract_returns_reply_text(fake_ollama):
    text = client_for(fake_ollama).extract(system="s", prompt="p", timeout_s=5)
    assert json.loads(text)["material_requested"] == "copper"


def test_generate_text_returns_summary(fake_ollama):
    text = client_for(fake_ollama).generate_text(system="s", prompt="p", timeout_s=5)
    assert text.startswith("The molecular dynamics simulation")


def test_request_options_for_extraction(fake_ollama):
    client_for(fake_ollama).extract(system="SYS", prompt="Simulate copper", timeout_s=5)
    body = fake_ollama.last_request()
    assert body["model"] == MODEL and body["stream"] is False and body["keep_alive"] == "10m"
    assert body["options"] == {"temperature": 0, "seed": 42}
    assert body["format"] == extraction_json_schema()
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Simulate copper"}]


def test_request_options_for_summary_have_no_format(fake_ollama):
    client_for(fake_ollama).generate_text(system="SYS", prompt="facts", timeout_s=5)
    body = fake_ollama.last_request()
    assert "format" not in body
    assert body["stream"] is False and body["options"] == {"temperature": 0, "seed": 42} and body["keep_alive"] == "10m"


def test_think_wrapped_is_stripped(fake_ollama):
    fake_ollama.set_scenario("think_wrapped")
    c = client_for(fake_ollama)
    assert json.loads(c.extract(system="s", prompt="p", timeout_s=5))["material_requested"] == "copper"
    assert c.generate_text(system="s", prompt="p", timeout_s=5).startswith("The molecular dynamics")


def test_malformed_text_is_returned_not_parsed(fake_ollama):
    fake_ollama.set_scenario("malformed")
    assert client_for(fake_ollama).extract(system="s", prompt="p", timeout_s=5) == "not json"


def test_model_missing(fake_ollama):
    fake_ollama.set_scenario("model_missing")
    with pytest.raises(LLMModelMissing) as exc:
        client_for(fake_ollama).extract(system="s", prompt="p", timeout_s=5)
    assert exc.value.code == "MODEL_NOT_FOUND"


def test_slow_times_out_without_retry():
    server = FakeOllama("--scenario", "slow", "--slow-seconds", "5")
    try:
        with pytest.raises(LLMTimeout) as exc:
            OllamaClient(server.url, MODEL).extract(system="s", prompt="p", timeout_s=1)
        assert exc.value.code == "AI_TIMEOUT"
    finally:
        server.stop()


def test_closed_port_is_unreachable():
    with pytest.raises(LLMUnavailable) as exc:
        OllamaClient(CLOSED, MODEL).generate_text(system="s", prompt="p", timeout_s=2)
    assert exc.value.code == "OLLAMA_UNREACHABLE"


def test_bad_url_is_unreachable():
    with pytest.raises(LLMUnavailable):
        OllamaClient("not-a-url", MODEL).generate_text(system="s", prompt="p", timeout_s=2)


@pytest.mark.parametrize("response", [
    httpx.Response(500, json={"error": "boom"}),
    httpx.Response(404, json={"error": "page missing"}),          # 404 without "not found" in the error
    httpx.Response(200, text="<html>not json</html>"),
    httpx.Response(200, json={"unexpected": True}),
    httpx.Response(200, json={"message": {"role": "assistant", "content": ""}, "done": True}),
    httpx.Response(200, json={"message": {"role": "assistant", "content": "<think>only</think>"}, "done": True}),
    httpx.Response(200, json={"message": {"role": "assistant", "content": 5}, "done": True}),
])
def test_other_failures_are_bad_output(response):
    with pytest.raises(LLMBadOutput) as exc:
        mock_client(lambda request: response).generate_text(system="s", prompt="p", timeout_s=2)
    assert exc.value.code == "AI_BAD_OUTPUT"


def test_transport_errors_map_to_unavailable_and_timeout():
    def reset(request):
        raise httpx.ReadError("connection reset", request=request)

    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(LLMUnavailable):
        mock_client(reset).generate_text(system="s", prompt="p", timeout_s=2)
    with pytest.raises(LLMTimeout):
        mock_client(slow).generate_text(system="s", prompt="p", timeout_s=2)


# --- health probe -------------------------------------------------------------------------------

def test_probe_default_timeout_is_two_seconds():
    assert inspect.signature(probe).parameters["timeout_s"].default == 2.0


def test_probe_online(fake_ollama, telemetry_events):
    h = probe(fake_ollama.url, MODEL)
    assert (h.status, h.model, h.detail) == ("online", MODEL, None)
    assert isinstance(h.latency_ms, int) and h.latency_ms >= 0
    assert telemetry_events == []  # the success event is debug level, filtered at the default info


def test_probe_model_missing(fake_ollama, telemetry_events):
    fake_ollama.set_scenario("model_missing")
    h = probe(fake_ollama.url, MODEL)
    assert h.status == "model_missing"
    assert h.detail == 'Model "qwen3:4b-instruct" is not installed in Ollama. Run: ollama pull qwen3:4b-instruct'
    assert [(e.component, e.event, e.code, e.level) for e in telemetry_events] == [
        ("ai.health", "health.probe", "MODEL_NOT_FOUND", "warning")]


def test_probe_configured_model_not_served(fake_ollama):  # C3.11: nonexistent:1b
    h = probe(fake_ollama.url, "nonexistent:1b")
    assert h.status == "model_missing"
    assert h.detail == 'Model "nonexistent:1b" is not installed in Ollama. Run: ollama pull nonexistent:1b'


def test_probe_offline(telemetry_events):
    h = probe(CLOSED, MODEL)
    assert (h.status, h.url, h.latency_ms) == ("offline", CLOSED, None)
    assert h.detail == ("AI assistant is offline (could not reach Ollama at http://127.0.0.1:1). "
                        "You can still fill in the form manually.")
    assert [(e.component, e.event, e.code, e.level) for e in telemetry_events] == [
        ("ai.health", "health.probe", "OLLAMA_UNREACHABLE", "warning")]


def test_probe_success_event_at_debug(fake_ollama, telemetry_events, monkeypatch):
    monkeypatch.setenv("ATOMWRIGHT_LOG_LEVEL", "debug")
    probe(fake_ollama.url, MODEL)
    assert [(e.event, e.code, e.level) for e in telemetry_events] == [("health.probe", None, "debug")]


@pytest.mark.parametrize("served, configured, status", [
    ("mymodel:latest", "mymodel", "online"),
    ("mymodel", "mymodel:latest", "online"),
    ("qwen3:4b-instruct", "qwen3", "model_missing"),
])
def test_probe_latest_normalisation(served, configured, status):
    server = FakeOllama("--model", served)
    try:
        assert probe(server.url, configured).status == status
    finally:
        server.stop()


@pytest.mark.parametrize("handler", [
    lambda request: httpx.Response(500, text="boom"),
    lambda request: httpx.Response(200, text="not json"),
])
def test_probe_broken_server_is_offline(handler):
    h = probe("http://ollama.test", MODEL, transport=httpx.MockTransport(handler))
    assert h.status == "offline"


def test_probe_timeout_is_offline():
    def slow(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    assert probe("http://ollama.test", MODEL, transport=httpx.MockTransport(slow)).status == "offline"
