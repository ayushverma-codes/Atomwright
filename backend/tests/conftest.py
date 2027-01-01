"""Shared pytest fixtures for Jiban's backend suites (unit, integration, contract).

Grows with each Phase 1 task group (task 0.4). API tests use `client`: a TestClient over create_app()
with a fresh workspace, the session's fake Ollama, tools/fake_lmp and a potentials folder holding both
potential files (`api_env` returns those paths). The lifespan does not run unless a test enters
`with client:`.

Options: `--live-ollama` runs the `ai_mode: "live"` rows of fixtures/extraction_prompts.jsonl against a
real Ollama (`--ollama-url`, default http://127.0.0.1:11434; `--ollama-model`, default qwen3:4b-instruct).
Without it those rows are skipped with the reason shown by `-ra`.
"""
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atomwright import telemetry
from atomwright.api import create_app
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


@pytest.fixture
def api_env(workspace: Path, fake_ollama: FakeOllama, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Environment for an API test; returns the paths and the fake Ollama it points at."""
    potentials = tmp_path / "potentials"
    potentials.mkdir()
    for name in ("Cu_u3.eam", "Ni_u3.eam"):
        (potentials / name).write_text("fake potential\n", encoding="utf-8")
    lmp = REPO_ROOT / "tools" / "fake_lmp" / "fake_lmp.py"
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", fake_ollama.url)
    monkeypatch.setenv("ATOMWRIGHT_LMP_PATH", str(lmp))
    monkeypatch.setenv("ATOMWRIGHT_POTENTIALS_DIR", str(potentials))
    return {"workspace": workspace, "potentials": potentials, "lmp": lmp, "fake_ollama": fake_ollama}


@pytest.fixture
def client(api_env: dict) -> TestClient:
    return TestClient(create_app())
