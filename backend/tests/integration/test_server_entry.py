"""`python -m atomwright` and the dev/test scripts (Phase 1 tasks 0.3, 0.5; P1-E1, P1-E5, P1-F6;
MERGE_CONTRACT §6, §9.1, §9.2 F-18). Each test starts a real server process on a free port."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from atomwright.contracts.telemetry import TelemetryEvent

REPO_ROOT = Path(__file__).resolve().parents[3]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_env(api_env: dict, port: int, telemetry_file: Path | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ATOMWRIGHT_")}
    env.update({"ATOMWRIGHT_PORT": str(port), "ATOMWRIGHT_WORKSPACE": str(api_env["workspace"]),
                "ATOMWRIGHT_OLLAMA_URL": api_env["fake_ollama"].url, "ATOMWRIGHT_LMP_PATH": str(api_env["lmp"]),
                "ATOMWRIGHT_POTENTIALS_DIR": str(api_env["potentials"])})
    if telemetry_file:
        env["ATOMWRIGHT_TELEMETRY_FILE"] = str(telemetry_file)
    return env


def wait_until_up(port: int, proc: subprocess.Popen, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"server exited early with {proc.returncode}: {proc.stderr.read()}")
        try:
            httpx.get(f"http://127.0.0.1:{port}/api/config", timeout=1)
            return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise AssertionError("server did not come up")


def stop(proc: subprocess.Popen) -> tuple[str, str]:
    proc.terminate()
    try:
        return proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.communicate(timeout=5)


def test_server_serves_on_loopback_with_telemetry_only_on_stdout(api_env, tmp_path):  # P1-E1, P1-E5
    port = free_port()
    tfile = tmp_path / "telemetry.jsonl"
    proc = subprocess.Popen([sys.executable, "-m", "atomwright"], env=server_env(api_env, port, tfile),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_until_up(port, proc)
        r = httpx.get(f"http://127.0.0.1:{port}/api/health", headers={"X-Request-ID": "entry-1"}, timeout=10)
        assert r.status_code == 200 and r.json()["ollama"]["status"] == "online"
    finally:
        out, err = stop(proc)
    lines = [line for line in out.splitlines() if line.strip()]
    events = [TelemetryEvent.model_validate_json(line) for line in lines]  # every stdout line is telemetry
    names = [(e.component, e.event) for e in events]
    assert ("startup", "app.startup") in names and names[-1] == ("startup", "app.shutdown")
    in_file = [json.loads(line) for line in tfile.read_text(encoding="utf-8").splitlines()]
    assert in_file == [json.loads(line) for line in lines]  # the file sink receives the same lines
    assert f"http://127.0.0.1:{port}" in err  # uvicorn's own log goes to stderr


def test_busy_port_fails_with_bind_failed(api_env):  # F-18
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        proc = subprocess.run([sys.executable, "-m", "atomwright"], env=server_env(api_env, port),
                              capture_output=True, text=True, timeout=30)
    assert proc.returncode == 1
    event = TelemetryEvent.model_validate_json(proc.stdout.strip().splitlines()[-1])
    assert (event.component, event.event, event.level) == ("startup", "app.bind_failed", "error")
    assert event.data["port"] == port and event.data["host"] == "127.0.0.1"
    assert f"cannot listen on 127.0.0.1:{port}" in proc.stderr


def test_bad_port_env_exits_2(api_env):
    env = server_env(api_env, 8000)
    env["ATOMWRIGHT_PORT"] = "eighty"
    proc = subprocess.run([sys.executable, "-m", "atomwright"], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 2 and "ATOMWRIGHT_PORT must be an integer" in proc.stderr


@pytest.mark.parametrize("name", ["dev_backend.sh", "test_backend.sh"])
def test_scripts_are_executable_bash(name):
    path = REPO_ROOT / "scripts" / name
    assert os.access(path, os.X_OK)
    assert path.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash\n")
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0


def test_dev_backend_sets_defaults_only_when_unset(api_env, tmp_path):
    """Runs the real script on a free port: explicit env wins, the fake LAMMPS is the fallback."""
    port = free_port()
    env = server_env(api_env, port)
    del env["ATOMWRIGHT_LMP_PATH"]
    proc = subprocess.Popen(["bash", str(REPO_ROOT / "scripts" / "dev_backend.sh")],
                            env={**env, "PYTHON": sys.executable}, cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_until_up(port, proc)
        health = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=10).json()
    finally:
        _, err = stop(proc)
    assert health["workspace"]["path"] == str(api_env["workspace"])
    expected_lmp = REPO_ROOT / ".cache" / "lammps" / "bin" / "lmp"
    if not os.access(expected_lmp, os.X_OK):
        expected_lmp = REPO_ROOT / "tools" / "fake_lmp" / "fake_lmp.py"
    assert f"lmp={expected_lmp}" in err
