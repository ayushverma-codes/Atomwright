"""Shared pytest fixtures for Jiban's backend suites (unit, integration, contract).

Grows with each Phase 1 task group (task 0.4): the app/TestClient fixture arrives with the API.

Options: `--live-ollama` runs the `ai_mode: "live"` rows of fixtures/extraction_prompts.jsonl against a
real Ollama (`--ollama-url`, default http://127.0.0.1:11434; `--ollama-model`, default qwen3:4b-instruct).
Without it those rows are skipped with the reason shown by `-ra`.
"""
from collections.abc import Iterator
from pathlib import Path

import pytest

from atomwright import telemetry
from atomwright.contracts.telemetry import TelemetryEvent
from helpers import FakeOllama

REPO_ROOT = Path(__file__).resolve().parents[2]


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("atomwright")
    group.addoption("--live-ollama", action="store_true", default=False,
                    help="run live extraction rows against a real Ollama")
    group.addoption("--ollama-url", default="http://127.0.0.1:11434", help="Ollama URL for --live-ollama")
    group.addoption("--ollama-model", default="qwen3:4b-instruct", help="model for --live-ollama")


@pytest.fixture(autouse=True)
def _isolated_atomwright_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never inherit ATOMWRIGHT_* settings from the developer's shell."""
    for name in ("ATOMWRIGHT_TELEMETRY_FILE", "ATOMWRIGHT_LOG_LEVEL", "ATOMWRIGHT_WORKSPACE",
                 "ATOMWRIGHT_OLLAMA_URL", "ATOMWRIGHT_OLLAMA_MODEL", "ATOMWRIGHT_PORT",
                 "ATOMWRIGHT_LMP_PATH", "ATOMWRIGHT_POTENTIALS_DIR", "ATOMWRIGHT_STATIC_DIR",
                 "ATOMWRIGHT_PARSE_TIMEOUT_S", "ATOMWRIGHT_SUMMARY_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh workspace directory, exported as ATOMWRIGHT_WORKSPACE."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.setenv("ATOMWRIGHT_WORKSPACE", str(ws))
    return ws


@pytest.fixture
def telemetry_events() -> Iterator[list[TelemetryEvent]]:
    """Every telemetry event emitted during the test (after level filtering)."""
    with telemetry.capture() as events:
        yield events


@pytest.fixture(scope="session")
def _fake_ollama_server() -> Iterator[FakeOllama]:
    server = FakeOllama("--slow-seconds", "60")
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def fake_ollama(_fake_ollama_server: FakeOllama) -> FakeOllama:
    """The session's fake Ollama, reset to the `ok` scenario (recorded request cleared) for each test."""
    _fake_ollama_server.set_scenario("ok")
    return _fake_ollama_server


@pytest.fixture
def live_ollama(request: pytest.FixtureRequest) -> tuple[str, str]:
    """(url, model) of the real Ollama, or skip when --live-ollama was not given."""
    if not request.config.getoption("--live-ollama"):
        pytest.skip("live extraction row: run with --live-ollama (needs Ollama with the model pulled)")
    return request.config.getoption("--ollama-url"), request.config.getoption("--ollama-model")
