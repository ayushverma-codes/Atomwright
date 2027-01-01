"""Shared pytest fixtures for Jiban's backend suites (unit, integration, contract).

Grows with each Phase 1 task group (task 0.4): the app/TestClient fixture arrives with the API and
the --live-ollama option with the AI layer.
"""
from collections.abc import Iterator
from pathlib import Path

import pytest

from atomwright import telemetry
from atomwright.contracts.telemetry import TelemetryEvent
from helpers import FakeOllama

REPO_ROOT = Path(__file__).resolve().parents[2]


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
