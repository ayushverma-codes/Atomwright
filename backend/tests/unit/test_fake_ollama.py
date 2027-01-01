"""tools/fake_ollama: every scenario, runtime switching, request recording (Phase 1 task 5.3; P1-F1).

The fake is started through its CLI (`python -m tools.fake_ollama --port 0 …`) and exercised with httpx.
"""
import json
import re

import httpx
import pytest

from helpers import FakeOllama

MODEL = "qwen3:4b-instruct"
EXTRACT = {"model": MODEL, "stream": False, "format": {"type": "object"},
           "messages": [{"role": "user", "content": "Simulate copper at 300 K with 500 atoms for 20 ps"}],
           "options": {"temperature": 0, "seed": 42}, "keep_alive": "10m"}
SUMMARY = {"model": MODEL, "stream": False, "messages": [{"role": "user", "content": "Summarise these facts"}],
           "options": {"temperature": 0, "seed": 42}, "keep_alive": "10m"}
OK_EXTRACTION = {
    "material_requested": "copper", "material_source": "explicit",
    "temperature": {"value": 300, "unit": "K", "source": "explicit"},
    "atoms": {"value": 500, "unit": None, "source": "explicit"},
    "run_length": {"value": 20, "unit": "ps", "source": "explicit"},
    "pressure": {"value": None, "unit": None, "source": "absent"},
    "unsupported_requests": [],
}


def chat(url: str, body: dict, timeout: float = 5) -> httpx.Response:
    return httpx.post(f"{url}/api/chat", json=body, timeout=timeout)


def content(r: httpx.Response) -> str:
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["done"] is True and data["message"]["role"] == "assistant" and data["model"] == MODEL
    return data["message"]["content"]


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def words(text: str) -> int:
    return len(text.split())


# --- G1 acceptance: /api/tags ------------------------------------------------------------------

def test_tags_lists_the_model(fake_ollama):
    r = httpx.get(f"{fake_ollama.url}/api/tags", timeout=5)
    assert r.status_code == 200
    assert [m["name"] for m in r.json()["models"]] == [MODEL]


# --- each scenario started through the CLI -------------------------------------------------

@pytest.mark.parametrize("scenario", ["ok", "malformed", "off_schema", "slow", "model_missing",
                                      "think_wrapped", "fabricated_summary"])
def test_cli_scenarios(scenario):
    server = FakeOllama("--scenario", scenario, "--slow-seconds", "0.3")
    try:
        assert httpx.get(f"{server.url}/__scenario", timeout=5).json() == {"scenario": scenario}
        tags = [m["name"] for m in httpx.get(f"{server.url}/api/tags", timeout=5).json()["models"]]
        e, s = chat(server.url, EXTRACT), chat(server.url, SUMMARY)
        if scenario == "model_missing":
            assert tags == []
            for r in (e, s):
                assert r.status_code == 404
                assert r.json() == {"error": f'model "{MODEL}" not found, try pulling it first'}
            return
        assert tags == [MODEL]
        ec, sc = content(e), content(s)
        if scenario == "malformed":
            assert ec == sc == "not json"
            return
        if scenario == "off_schema":
            assert json.loads(ec) == {"material": "copper", "temp": 300}
        elif scenario == "think_wrapped":
            assert ec.startswith("<think>") and sc.startswith("<think>")
            assert json.loads(strip_think(ec)) == OK_EXTRACTION
        else:  # ok, slow, fabricated_summary
            assert json.loads(ec) == OK_EXTRACTION
        summary = strip_think(sc)
        assert 80 <= words(summary) <= 150
        if scenario == "fabricated_summary":
            assert "8.95 g/cm³" in summary
        else:
            assert not re.search(r"\d", summary), "the ok summary must contain no digits"
    finally:
        server.stop()


def test_slow_sleeps_before_replying():
    server = FakeOllama("--scenario", "slow", "--slow-seconds", "5")
    try:
        with pytest.raises(httpx.ReadTimeout):
            chat(server.url, EXTRACT, timeout=0.5)
    finally:
        server.stop()


# --- runtime switching and test hooks -------------------------------------------------------

def test_scenario_switches_at_runtime(fake_ollama):
    assert content(chat(fake_ollama.url, EXTRACT)).startswith("{")
    fake_ollama.set_scenario("malformed")
    assert content(chat(fake_ollama.url, EXTRACT)) == "not json"
    fake_ollama.set_scenario("model_missing")
    assert chat(fake_ollama.url, EXTRACT).status_code == 404
    fake_ollama.set_scenario("ok")
    assert json.loads(content(chat(fake_ollama.url, EXTRACT))) == OK_EXTRACTION


def test_unknown_scenario_rejected(fake_ollama):
    r = httpx.post(f"{fake_ollama.url}/__scenario", json={"scenario": "nope"}, timeout=5)
    assert r.status_code == 400
    assert httpx.get(f"{fake_ollama.url}/__scenario", timeout=5).json() == {"scenario": "ok"}


def test_extraction_override_for_open_vocabulary(fake_ollama):
    fake_ollama.set_scenario("ok", extraction={**OK_EXTRACTION, "material_requested": "aluminium"})
    assert json.loads(content(chat(fake_ollama.url, EXTRACT)))["material_requested"] == "aluminium"
    fake_ollama.set_scenario("ok")
    assert json.loads(content(chat(fake_ollama.url, EXTRACT)))["material_requested"] == "copper"


def test_last_request_is_recorded(fake_ollama):
    assert fake_ollama.last_request() is None
    chat(fake_ollama.url, EXTRACT)
    assert fake_ollama.last_request() == EXTRACT
    chat(fake_ollama.url, SUMMARY)
    assert fake_ollama.last_request() == SUMMARY


def test_unknown_model_is_not_found(fake_ollama):
    r = chat(fake_ollama.url, {**EXTRACT, "model": "llama3:8b"})
    assert r.status_code == 404 and r.json()["error"] == 'model "llama3:8b" not found, try pulling it first'


def test_latest_tag_normalisation():
    server = FakeOllama("--model", "mymodel:latest")
    try:
        assert content_model_ok(server.url, "mymodel")
    finally:
        server.stop()


def content_model_ok(url: str, model: str) -> bool:
    r = chat(url, {**SUMMARY, "model": model})
    return r.status_code == 200 and r.json()["message"]["content"] != ""


def test_streaming_default_returns_ndjson(fake_ollama):
    body = {k: v for k, v in EXTRACT.items() if k != "stream"}
    r = httpx.post(f"{fake_ollama.url}/api/chat", json=body, timeout=5)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    chunks = [json.loads(line) for line in r.text.splitlines()]
    assert chunks[-1]["done"] is True
    assert json.loads("".join(c["message"]["content"] for c in chunks)) == OK_EXTRACTION


def test_bad_requests(fake_ollama):
    assert httpx.post(f"{fake_ollama.url}/api/chat", content=b"{oops", timeout=5).status_code == 400
    assert httpx.get(f"{fake_ollama.url}/api/nothing", timeout=5).status_code == 404
