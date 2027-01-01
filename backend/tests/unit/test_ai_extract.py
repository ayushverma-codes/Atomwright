"""run_extraction() retry policy and telemetry, parse_prompt(), error_for() and the prompts (Phase 1 tasks
6.5, 6.6, 6.9; adherence matrix of ai-ds-quality-skill §2.5; CHECKLIST C3.5, C3.6; P1-E2, P1-E6)."""
import json
import re

import pytest

from atomwright import telemetry
from atomwright.ai import (
    PROMPT_VERSION,
    STRICT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    OllamaClient,
    error_for,
    parse_prompt,
    run_extraction,
)
from atomwright.contracts.llm import LLMBadOutput, LLMModelMissing, LLMTimeout, LLMUnavailable
from helpers import FakeOllama

MODEL = "qwen3:4b-instruct"
REF = "Simulate copper at 300 K with 500 atoms for 20 ps"
OK = {
    "material_requested": "copper", "material_source": "explicit",
    "temperature": {"value": 300, "unit": "K", "source": "explicit"},
    "atoms": {"value": 500, "unit": None, "source": "explicit"},
    "run_length": {"value": 20, "unit": "ps", "source": "explicit"},
    "pressure": {"value": None, "unit": None, "source": "absent"},
    "unsupported_requests": [],
}


class Scripted:
    """A client whose extract() replies from a script (str = reply text, Exception = raised)."""

    model = "scripted:1b"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, float]] = []

    def extract(self, *, system: str, prompt: str, timeout_s: float) -> str:
        self.calls.append((system, timeout_s))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def events_of(telemetry_events, component="ai.extract"):
    return [(e.event, e.code, e.level) for e in telemetry_events if e.component == component]


# --- retry policy (scripted client) -------------------------------------------------------------

def test_first_attempt_success(telemetry_events):
    c = Scripted(json.dumps(OK))
    extraction, attempts = run_extraction(c, REF, deadline_s=10)
    assert attempts == 1 and extraction.material_requested == "copper"
    assert c.calls == [(SYSTEM_PROMPT, 10)]
    assert events_of(telemetry_events) == [("extract.completed", None, "info")]
    data = telemetry_events[0].data
    assert data["attempts"] == 1 and data["model"] == "scripted:1b" and data["prompt_version"] == PROMPT_VERSION
    assert data["unsupported_count"] == 0
    assert data["sources"] == {"material": "explicit", "temperature": "explicit", "atoms": "explicit",
                               "run_length": "explicit", "pressure": "absent"}


def test_bad_output_retries_once_with_strict_prompt(telemetry_events):
    c = Scripted("not json", json.dumps(OK))
    extraction, attempts = run_extraction(c, REF, deadline_s=10)
    assert attempts == 2 and extraction.temperature.value == 300
    assert [s for s, _ in c.calls] == [SYSTEM_PROMPT, STRICT_SYSTEM_PROMPT]
    assert 0 < c.calls[1][1] <= 10  # the remaining time of the shared deadline
    assert events_of(telemetry_events) == [("extract.retry", "AI_BAD_OUTPUT", "warning"), ("extract.completed", None, "info")]
    assert telemetry_events[-1].data["attempts"] == 2


def test_two_bad_outputs_fail(telemetry_events):
    c = Scripted("not json", json.dumps({"material": "copper", "temp": 300}))
    with pytest.raises(LLMBadOutput):
        run_extraction(c, REF, deadline_s=10)
    assert len(c.calls) == 2
    assert events_of(telemetry_events) == [("extract.retry", "AI_BAD_OUTPUT", "warning"),
                                           ("extract.failed", "AI_BAD_OUTPUT", "warning")]
    failed = telemetry_events[-1].data
    assert failed["attempts"] == 2 and failed["prompt_version"] == PROMPT_VERSION
    assert failed["raw_reply"] == '{"material": "copper", "temp": 300}'


def test_raw_reply_is_capped_at_2000_chars(telemetry_events):
    with pytest.raises(LLMBadOutput):
        run_extraction(Scripted("x" * 5000, "y" * 5000), REF, deadline_s=10)
    assert all(len(e.data["raw_reply"]) == 2000 for e in telemetry_events)


@pytest.mark.parametrize("exc, code", [
    (LLMUnavailable("down"), "OLLAMA_UNREACHABLE"), (LLMModelMissing("gone"), "MODEL_NOT_FOUND"),
    (LLMTimeout("slow"), "AI_TIMEOUT"),
])
def test_other_failures_are_not_retried(exc, code, telemetry_events):
    c = Scripted(exc)
    with pytest.raises(type(exc)):
        run_extraction(c, REF, deadline_s=10)
    assert len(c.calls) == 1
    assert events_of(telemetry_events) == [("extract.failed", code, "warning")]
    assert telemetry_events[0].data["attempts"] == 1


def test_timeout_on_the_retry_fails_as_timeout(telemetry_events):
    with pytest.raises(LLMTimeout):
        run_extraction(Scripted("not json", LLMTimeout("slow")), REF, deadline_s=10)
    assert events_of(telemetry_events) == [("extract.retry", "AI_BAD_OUTPUT", "warning"),
                                           ("extract.failed", "AI_TIMEOUT", "warning")]


def test_no_time_left_for_retry_is_a_timeout(telemetry_events):
    c = Scripted("not json", json.dumps(OK))
    with pytest.raises(LLMTimeout):
        run_extraction(c, REF, deadline_s=0)
    assert len(c.calls) == 1
    assert events_of(telemetry_events)[-1] == ("extract.failed", "AI_TIMEOUT", "warning")


def test_no_prompt_text_in_telemetry(telemetry_events):  # P1-E6
    secret = "Simulate copper at 300 K with 500 atoms for 20 ps SECRET-PROMPT-MARKER"
    with pytest.raises(LLMBadOutput):
        run_extraction(Scripted("not json", "still not json"), secret, deadline_s=10)
    run_extraction(Scripted(json.dumps(OK)), secret, deadline_s=10)
    assert all("SECRET-PROMPT-MARKER" not in e.model_dump_json() for e in telemetry_events)


# --- adherence matrix against tools/fake_ollama (parse_prompt + error_for) ------------------------

def parse(fake, *, deadline_s=10.0, prompt=REF):
    return parse_prompt(prompt, client=OllamaClient(fake.url, MODEL), deadline_s=deadline_s)


def test_happy_path(fake_ollama, telemetry_events):
    r = parse(fake_ollama)
    assert r.model == MODEL and r.extraction.material_requested == "copper"
    assert r.prefill.material == "Cu" and r.validation.ok and r.validation.errors == []
    assert events_of(telemetry_events) == [("extract.completed", None, "info")]
    assert events_of(telemetry_events, "validator") == [("validate.completed", None, "info")]
    v = [e for e in telemetry_events if e.component == "validator"][0].data
    assert v["ok"] is True and v["error_codes"] == []


def test_think_wrapped_gives_the_same_extraction(fake_ollama):
    plain = parse(fake_ollama).extraction
    fake_ollama.set_scenario("think_wrapped")
    assert parse(fake_ollama).extraction == plain


def test_malformed_is_bad_output_after_two_attempts(fake_ollama, telemetry_events):  # C3.5
    fake_ollama.set_scenario("malformed")
    with pytest.raises(LLMBadOutput) as exc:
        parse(fake_ollama)
    assert error_for(exc.value, url=fake_ollama.url, model=MODEL, timeout_s=45) == (
        502, "AI_BAD_OUTPUT", "The AI response could not be understood. Please fill in or correct the form manually.")
    assert events_of(telemetry_events) == [("extract.retry", "AI_BAD_OUTPUT", "warning"),
                                           ("extract.failed", "AI_BAD_OUTPUT", "warning")]
    assert telemetry_events[-1].data["attempts"] == 2
    assert fake_ollama.last_request()["messages"][0]["content"] == STRICT_SYSTEM_PROMPT


def test_off_schema_is_never_a_200_with_defaults(fake_ollama):
    fake_ollama.set_scenario("off_schema")
    with pytest.raises(LLMBadOutput):
        parse(fake_ollama)


def test_slow_times_out_after_one_attempt():  # C3.6
    server = FakeOllama("--scenario", "slow", "--slow-seconds", "10")
    try:
        with telemetry.capture() as events:
            with pytest.raises(LLMTimeout) as exc:
                parse(server, deadline_s=1.5)
        assert error_for(exc.value, url=server.url, model=MODEL, timeout_s=1.5) == (
            504, "AI_TIMEOUT", "The AI assistant did not respond within 1.5 s. Try again or fill in the form manually.")
        assert [(e.event, e.code) for e in events if e.component == "ai.extract"] == [("extract.failed", "AI_TIMEOUT")]
        assert events[0].data["attempts"] == 1
    finally:
        server.stop()


def test_timeout_message_uses_configured_seconds():
    assert error_for(LLMTimeout("x"), url="u", model="m", timeout_s=45)[2] == \
        "The AI assistant did not respond within 45 s. Try again or fill in the form manually."


def test_model_missing(fake_ollama):
    fake_ollama.set_scenario("model_missing")
    with pytest.raises(LLMModelMissing) as exc:
        parse(fake_ollama)
    assert error_for(exc.value, url=fake_ollama.url, model=MODEL, timeout_s=45) == (
        503, "MODEL_NOT_FOUND", 'Model "qwen3:4b-instruct" is not installed in Ollama. Run: ollama pull qwen3:4b-instruct')


def test_unreachable():
    with pytest.raises(LLMUnavailable) as exc:
        parse_prompt(REF, client=OllamaClient("http://127.0.0.1:1", MODEL), deadline_s=5)
    assert error_for(exc.value, url="http://127.0.0.1:1", model=MODEL, timeout_s=45) == (
        503, "OLLAMA_UNREACHABLE",
        "AI assistant is offline (could not reach Ollama at http://127.0.0.1:1). You can still fill in the form manually.")


def test_open_vocabulary_is_never_coerced(fake_ollama):
    fake_ollama.set_scenario("ok", extraction={**OK, "material_requested": "aluminium"})
    r = parse(fake_ollama)
    assert r.prefill.material == "aluminium"
    assert [(e.code, e.field) for e in r.validation.errors] == [("MATERIAL_UNSUPPORTED", "material")]


def test_unit_unsupported_replaces_missing_in_parse_result(fake_ollama):
    fake_ollama.set_scenario("ok", extraction={**OK, "temperature": {"value": 500, "unit": "rankine", "source": "explicit"}})
    r = parse(fake_ollama)
    assert [(e.code, e.field) for e in r.validation.errors] == [("UNIT_UNSUPPORTED", "temperature")]
    assert r.prefill.temperature is None


def test_request_parts_ignored_in_parse_result(fake_ollama):
    fake_ollama.set_scenario("ok", extraction={**OK, "unsupported_requests": ["plot the RDF"]})
    r = parse(fake_ollama)
    assert r.validation.ok
    assert [(w.code, w.message) for w in r.validation.warnings] == [
        ("REQUEST_PARTS_IGNORED", "Not supported and ignored: plot the RDF.")]


def test_request_options_sent_for_parse(fake_ollama):
    parse(fake_ollama)
    body = fake_ollama.last_request()
    assert body["options"] == {"temperature": 0, "seed": 42} and body["stream"] is False
    assert body["keep_alive"] == "10m" and body["messages"][0]["content"] == SYSTEM_PROMPT


# --- prompt rules (ai-ds-quality-skill §3.5) -------------------------------------------------------

def test_prompt_version_constant():
    assert PROMPT_VERSION == "extract-v1"


def test_prompts_contain_no_supported_materials_list():
    for text in (SYSTEM_PROMPT, STRICT_SYSTEM_PROMPT):
        lowered = text.lower()
        for word in ("copper", "nickel", '"cu"', '"ni"'):
            assert word not in lowered, word
        assert not re.search(r"\bsupported\b", lowered)  # `unsupported_requests` is the field name, allowed


def test_prompt_rules_are_stated():
    lowered = SYSTEM_PROMPT.lower()
    for phrase in ("never convert", "null", "inferred", "5k", "unsupported_requests", "json object only"):
        assert phrase in lowered, phrase
