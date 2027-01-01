"""Health, config, the error envelope, X-Request-ID, the 500 path and the lifespan (Phase 1 tasks 7.1–7.3;
P1-D9, P1-E2, P1-E3, P1-E4, P1-E5; MERGE_CONTRACT §3.6, §9.2)."""
import json
import re
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from atomwright import config
from atomwright.api import create_app
from atomwright.contracts.models import ConfigResponse, HealthResponse

NOT_FOUND = {"error": {"code": "NOT_FOUND", "message": "Not found.", "details": None}}
UNITS = {"temperature": ["K", "C", "F"], "run_length": ["fs", "ps", "ns"],
         "pressure": ["atm", "bar", "Pa", "kPa", "MPa", "GPa"]}


def rejected(events):
    return [(e.code, e.data["status"], e.data["path"]) for e in events
            if (e.component, e.event) == ("api", "request.rejected")]


# --- health (P1-D9) ----------------------------------------------------------------------------

def test_health_all_good(client, api_env):
    r = client.get("/api/health")
    assert r.status_code == 200
    h = HealthResponse.model_validate(r.json())
    assert (h.app, h.version, h.active_run) == ("ok", "1.0.0", None)
    assert h.workspace == {"mounted": True, "writable": True, "path": str(api_env["workspace"])}
    assert h.lammps == {"ok": True, "version": "unknown", "eam": True, "potentials": ["Cu_u3.eam", "Ni_u3.eam"]}
    assert h.ollama.status == "online" and h.ollama.detail is None
    assert h.ollama.url == api_env["fake_ollama"].url and h.ollama.model == "qwen3:4b-instruct"
    assert isinstance(h.ollama.latency_ms, int)
    assert list(api_env["workspace"].iterdir()) == []  # the write probe cleans up


def test_health_model_missing(client, fake_ollama):
    fake_ollama.set_scenario("model_missing")
    o = client.get("/api/health").json()["ollama"]
    assert o["status"] == "model_missing"
    assert o["detail"] == 'Model "qwen3:4b-instruct" is not installed in Ollama. Run: ollama pull qwen3:4b-instruct'


def test_health_offline(client, monkeypatch):
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", "http://127.0.0.1:1")
    r = client.get("/api/health")
    assert r.status_code == 200
    o = r.json()["ollama"]
    assert (o["status"], o["latency_ms"]) == ("offline", None)
    assert o["detail"] == ("AI assistant is offline (could not reach Ollama at http://127.0.0.1:1). "
                           "You can still fill in the form manually.")


def test_health_degraded_parts_are_reported_not_raised(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMWRIGHT_WORKSPACE", str(tmp_path / "no-such-workspace"))
    monkeypatch.setenv("ATOMWRIGHT_LMP_PATH", str(tmp_path / "no-such-lmp"))
    monkeypatch.setenv("ATOMWRIGHT_POTENTIALS_DIR", str(tmp_path / "empty"))
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["workspace"] == {"mounted": False, "writable": False, "path": str(tmp_path / "no-such-workspace")}
    assert body["lammps"] == {"ok": False, "version": "unknown", "eam": False, "potentials": []}


def test_health_lammps_version_file_and_missing_potential(client, monkeypatch, tmp_path):
    root = tmp_path / "lammps"
    (root / "bin").mkdir(parents=True)
    lmp = root / "bin" / "lmp"
    lmp.write_text("#!/bin/sh\necho 'Pair styles: eam eam/alloy lj/cut'\n", encoding="utf-8")
    lmp.chmod(0o755)
    (root / "VERSION").write_text("stable_29Aug2024_update1\n", encoding="utf-8")
    (root / "potentials").mkdir()
    (root / "potentials" / "Ni_u3.eam").write_text("x", encoding="utf-8")
    monkeypatch.setenv("ATOMWRIGHT_LMP_PATH", str(lmp))
    monkeypatch.setenv("ATOMWRIGHT_POTENTIALS_DIR", str(root / "potentials"))
    assert client.get("/api/health").json()["lammps"] == {
        "ok": True, "version": "stable_29Aug2024_update1", "eam": True, "potentials": ["Ni_u3.eam"]}


def test_health_non_executable_lmp(client, monkeypatch, tmp_path):
    lmp = tmp_path / "lmp"
    lmp.write_text("not a program", encoding="utf-8")
    monkeypatch.setenv("ATOMWRIGHT_LMP_PATH", str(lmp))
    lammps = client.get("/api/health").json()["lammps"]
    assert (lammps["ok"], lammps["eam"]) == (False, False)


# --- config (P1-E4, P1-E2) ---------------------------------------------------------------------

def test_get_config_defaults(client, api_env):
    c = ConfigResponse.model_validate(client.get("/api/config").json())
    assert c.ollama_url == api_env["fake_ollama"].url and c.ollama_model == "qwen3:4b-instruct"
    assert c.limits.model_dump() == {
        "materials": ["Cu", "Ni"], "temperature_K": {"min_exclusive": 0, "max_inclusive": 1000},
        "atoms": {"min": 108, "max": 5000}, "run_length_ps": {"min": 1, "max": 50}, "pressure_atm": 1.0}
    assert c.units == UNITS


def test_put_config_saves_and_applies(client, api_env, fake_ollama):
    r = client.put("/api/config", json={"ollama_model": "other:7b"})
    assert r.status_code == 200 and r.json()["ollama_model"] == "other:7b"
    saved = json.loads((api_env["workspace"] / ".atomwright" / "settings.json").read_text(encoding="utf-8"))
    assert saved == {"ollama_model": "other:7b"}
    assert client.get("/api/config").json()["ollama_model"] == "other:7b"
    assert client.get("/api/health").json()["ollama"]["status"] == "model_missing"  # next request uses it
    client.put("/api/config", json={"ollama_url": fake_ollama.url + "/", "ollama_model": None})
    assert client.get("/api/config").json()["ollama_model"] == "other:7b"  # None leaves it unchanged


@pytest.mark.parametrize("content, field", [
    (json.dumps({"ollama_url": "ftp://x"}), "ollama_url"),
    (json.dumps({"ollama_model": "bad model name"}), "ollama_model"),
    (json.dumps(["ollama_url"]), "body"),
    ("not json", "body"),
])
def test_put_config_invalid(client, api_env, telemetry_events, content, field):  # P1-E2
    r = client.put("/api/config", content=content, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json() == {"error": {"code": "CONFIG_INVALID", "message": f"Invalid setting: {field}.", "details": None}}
    assert rejected(telemetry_events) == [("CONFIG_INVALID", 422, "/api/config")]
    assert not (api_env["workspace"] / ".atomwright" / "settings.json").exists()


def test_put_config_without_workspace_is_503(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMWRIGHT_WORKSPACE", str(tmp_path / "missing"))
    r = client.put("/api/config", json={"ollama_model": "other:7b"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "WORKSPACE_UNAVAILABLE"
    assert r.json()["error"]["message"] == ("No writable workspace is mounted at /workspace. "
                                            "Start the container with -v <host-folder>:/workspace.")


def test_fixed_settings_app(api_env, tmp_path, monkeypatch):
    """create_app(settings) uses that object, with settings.json in its workspace still on top."""
    fixed = replace(config.load_settings(), workspace=tmp_path / "other-ws", ollama_model="fixed:1b")
    (tmp_path / "other-ws").mkdir()
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_MODEL", "env-is-ignored:1b")
    c = TestClient(create_app(fixed))
    assert c.get("/api/config").json()["ollama_model"] == "fixed:1b"
    assert c.get("/api/health").json()["workspace"]["path"] == str(tmp_path / "other-ws")
    assert c.put("/api/config", json={"ollama_model": "saved:2b"}).json()["ollama_model"] == "saved:2b"
    assert (tmp_path / "other-ws" / ".atomwright" / "settings.json").is_file()
    assert not (api_env["workspace"] / ".atomwright").exists()


# --- envelope for unknown routes (P1-E2) -------------------------------------------------------

@pytest.mark.parametrize("method, path", [("GET", "/api/nope"), ("POST", "/api/nope/deeper"),
                                          ("GET", "/api/parse"), ("DELETE", "/api/config"), ("GET", "/anything")])
def test_not_found(client, telemetry_events, method, path):
    r = client.request(method, path)
    assert r.status_code == 404 and r.json() == NOT_FOUND
    assert [(code, status) for code, status, _ in rejected(telemetry_events)] == [("NOT_FOUND", 404)]


def test_openapi_stays_enabled(client):
    assert client.get("/openapi.json").status_code == 200


# --- X-Request-ID (P1-E3) ----------------------------------------------------------------------

def test_request_id_echoed_and_in_telemetry(client, telemetry_events):
    r = client.get("/api/nope", headers={"X-Request-ID": "case-01:a.b_c"})
    assert r.headers["X-Request-ID"] == "case-01:a.b_c"
    assert [e.request_id for e in telemetry_events] == ["case-01:a.b_c"]


@pytest.mark.parametrize("value", [None, "", "has space", "x" * 65, "semi;colon"])
def test_request_id_generated_when_absent_or_invalid(client, telemetry_events, value):
    headers = {} if value is None else {"X-Request-ID": value}
    r = client.get("/api/nope", headers=headers)
    generated = r.headers["X-Request-ID"]
    assert generated != value and re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", generated)
    assert [e.request_id for e in telemetry_events] == [generated]


def test_request_id_on_success_and_unique(client):
    a = client.get("/api/config").headers["X-Request-ID"]
    b = client.get("/api/config").headers["X-Request-ID"]
    assert a != b


def test_request_id_is_not_leaked_between_requests(client, telemetry_events):
    client.get("/api/nope", headers={"X-Request-ID": "first"})
    from atomwright import telemetry
    telemetry.emit("api", "outside.request")
    assert telemetry_events[-1].request_id is None


# --- unexpected exceptions --------------------------------------------------------------------

def test_unexpected_exception_is_a_generic_500(api_env, telemetry_events):
    app = create_app()

    @app.get("/api/boom")
    def boom():
        raise RuntimeError("secret internal detail")

    r = TestClient(app).get("/api/boom", headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500 and r.headers["X-Request-ID"] == "boom-1"
    assert r.json() == {"error": {"code": "INTERNAL_ERROR", "details": None,
                                  "message": "Something went wrong inside Atomwright. Please try again."}}
    assert "secret" not in r.text
    err = [e for e in telemetry_events if (e.component, e.event) == ("api", "request.error")]
    assert len(err) == 1 and err[0].level == "error" and err[0].request_id == "boom-1"
    assert "RuntimeError: secret internal detail" in err[0].data["exception"]
    assert rejected(telemetry_events) == []  # 5xx is not a request.rejected


def test_parse_failure_mapping_for_other_routes(api_env, telemetry_events):
    """A body model on any other route gives VALIDATION_FAILED; POST /api/projects gives PROJECT_NAME_INVALID."""
    from atomwright.contracts.models import ProjectCreate
    app = create_app()

    @app.post("/api/projects")
    def projects(body: ProjectCreate):
        return {}

    @app.post("/api/other")
    def other(body: ProjectCreate):
        return {}

    c = TestClient(app)
    r = c.post("/api/projects", json={"name": "bad name!"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "PROJECT_NAME_INVALID"
    r = c.post("/api/other", json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_FAILED"
    assert [c for c, _, _ in rejected(telemetry_events)] == ["PROJECT_NAME_INVALID", "VALIDATION_FAILED"]


# --- lifespan (P1-E5) --------------------------------------------------------------------------

def test_lifespan_events(api_env, telemetry_events):
    with TestClient(create_app()) as c:
        c.get("/api/config")
        started = [e for e in telemetry_events if e.component in ("startup", "store")]
        assert [(e.component, e.event, e.code) for e in started] == [
            ("store", "workspace.check", None), ("startup", "app.startup", None)]
        data = started[-1].data
        assert data["version"] == "1.0.0" and data["ollama"] == "online"
        assert data["lammps"] == {"ok": True, "eam": True, "potentials": ["Cu_u3.eam", "Ni_u3.eam"]}
        assert data["workspace"]["writable"] is True
    assert (telemetry_events[-1].component, telemetry_events[-1].event) == ("startup", "app.shutdown")


def test_lifespan_reports_missing_workspace(api_env, monkeypatch, tmp_path, telemetry_events):
    monkeypatch.setenv("ATOMWRIGHT_WORKSPACE", str(tmp_path / "gone"))
    with TestClient(create_app()):
        pass
    check = [e for e in telemetry_events if e.event == "workspace.check"]
    assert [(e.level, e.code) for e in check] == [("warning", "WORKSPACE_UNAVAILABLE")]
