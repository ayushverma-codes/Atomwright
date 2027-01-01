"""Unit tests for atomwright.config and atomwright.store.atomic (Phase 1 task 4.2)."""
import json
import os
from pathlib import Path

import pytest

from atomwright import config
from atomwright.contracts.models import ConfigUpdate, Limits
from atomwright.store import atomic as atomic_mod
from atomwright.store import atomic_write_text
from atomwright.validation import ATOMS_MAX, ATOMS_MIN, RUN_MAX_PS, RUN_MIN_PS, T_MAX_K

FILE_URL, ENV_URL = "http://file-host:1111", "http://env-host:2222"
FILE_MODEL, ENV_MODEL = "file-model:1b", "env-model:2b"


def write_settings(ws: Path, data) -> Path:
    path = ws / ".atomwright" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


# --- defaults and env (MERGE_CONTRACT §6) ------------------------------------------------------

def test_defaults(workspace):
    s = config.load_settings()
    assert (s.ollama_url, s.ollama_model) == ("http://127.0.0.1:11434", "qwen3:4b-instruct")
    assert (s.port, s.workspace) == (8000, workspace)
    assert (s.lmp_path, s.potentials_dir, s.static_dir) == (
        Path("/opt/lammps/bin/lmp"), Path("/opt/lammps/potentials"), Path("/app/static"))
    assert (s.parse_timeout_s, s.summary_timeout_s) == (45.0, 60.0)
    assert (s.telemetry_file, s.log_level) == (None, "info")


def test_workspace_default_is_slash_workspace():
    assert config.workspace_dir() == Path("/workspace")


def test_env_overrides(workspace, monkeypatch):
    env = {"ATOMWRIGHT_OLLAMA_URL": ENV_URL, "ATOMWRIGHT_OLLAMA_MODEL": ENV_MODEL, "ATOMWRIGHT_PORT": "8123",
           "ATOMWRIGHT_LMP_PATH": "/x/lmp", "ATOMWRIGHT_POTENTIALS_DIR": "/x/pot", "ATOMWRIGHT_STATIC_DIR": "/x/static",
           "ATOMWRIGHT_PARSE_TIMEOUT_S": "2.5", "ATOMWRIGHT_SUMMARY_TIMEOUT_S": "7",
           "ATOMWRIGHT_TELEMETRY_FILE": "/tmp/t.jsonl", "ATOMWRIGHT_LOG_LEVEL": "debug"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = config.load_settings()
    assert (s.ollama_url, s.ollama_model, s.port) == (ENV_URL, ENV_MODEL, 8123)
    assert (s.lmp_path, s.potentials_dir, s.static_dir) == (Path("/x/lmp"), Path("/x/pot"), Path("/x/static"))
    assert (s.parse_timeout_s, s.summary_timeout_s, s.telemetry_file, s.log_level) == (2.5, 7.0, "/tmp/t.jsonl", "debug")


def test_empty_env_value_means_unset(workspace, monkeypatch):
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", "")
    assert config.load_settings().ollama_url == "http://127.0.0.1:11434"


@pytest.mark.parametrize("name, value", [
    ("ATOMWRIGHT_PORT", "abc"), ("ATOMWRIGHT_PORT", "0"), ("ATOMWRIGHT_PORT", "70000"),
    ("ATOMWRIGHT_PARSE_TIMEOUT_S", "soon"), ("ATOMWRIGHT_PARSE_TIMEOUT_S", "0"),
    ("ATOMWRIGHT_SUMMARY_TIMEOUT_S", "-1"), ("ATOMWRIGHT_SUMMARY_TIMEOUT_S", "inf"),
])
def test_invalid_numeric_env_fails_loudly(workspace, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(config.ConfigError):
        config.load_settings()


# --- precedence matrix: settings.json → env → default, per field ---------------------------

@pytest.mark.parametrize("in_file", [True, False])
@pytest.mark.parametrize("in_env", [True, False])
def test_precedence_matrix(workspace, monkeypatch, in_file, in_env):
    if in_file:
        write_settings(workspace, {"ollama_url": FILE_URL, "ollama_model": FILE_MODEL})
    if in_env:
        monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", ENV_URL)
        monkeypatch.setenv("ATOMWRIGHT_OLLAMA_MODEL", ENV_MODEL)
    s = config.load_settings()
    expected_url = FILE_URL if in_file else ENV_URL if in_env else "http://127.0.0.1:11434"
    expected_model = FILE_MODEL if in_file else ENV_MODEL if in_env else "qwen3:4b-instruct"
    assert (s.ollama_url, s.ollama_model) == (expected_url, expected_model)


def test_precedence_is_per_field(workspace, monkeypatch):
    write_settings(workspace, {"ollama_model": FILE_MODEL})
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", ENV_URL)
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_MODEL", ENV_MODEL)
    s = config.load_settings()
    assert (s.ollama_url, s.ollama_model) == (ENV_URL, FILE_MODEL)


@pytest.mark.parametrize("content", [
    "{not json", "[1, 2]", json.dumps({"ollama_url": "ftp://nope"}), json.dumps({"ollama_model": "has space"}),
])
def test_invalid_settings_file_is_ignored_with_warning(workspace, monkeypatch, telemetry_events, content):
    write_settings(workspace, content)
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", ENV_URL)
    s = config.load_settings()
    assert (s.ollama_url, s.ollama_model) == (ENV_URL, "qwen3:4b-instruct")
    assert [(e.component, e.event, e.level) for e in telemetry_events] == [("store", "settings.invalid", "warning")]


def test_unknown_keys_in_settings_file_are_ignored(workspace):
    write_settings(workspace, {"ollama_model": FILE_MODEL, "theme": "dark"})
    assert config.load_settings().ollama_model == FILE_MODEL


# --- PUT /api/config: parse, save, immediate effect ----------------------------------------

def test_save_update_takes_effect_immediately(workspace, monkeypatch):
    monkeypatch.setenv("ATOMWRIGHT_OLLAMA_URL", ENV_URL)
    s = config.save_update(ConfigUpdate(ollama_model=FILE_MODEL))
    assert (s.ollama_url, s.ollama_model) == (ENV_URL, FILE_MODEL)
    assert config.load_settings().ollama_model == FILE_MODEL
    saved = json.loads(config.settings_path().read_text(encoding="utf-8"))
    assert saved == {"ollama_model": FILE_MODEL}


def test_save_update_merges_and_none_leaves_unchanged(workspace):
    config.save_update(ConfigUpdate(ollama_url=FILE_URL, ollama_model=FILE_MODEL))
    config.save_update(ConfigUpdate(ollama_model="other:7b"))
    assert json.loads(config.settings_path().read_text(encoding="utf-8")) == {
        "ollama_url": FILE_URL, "ollama_model": "other:7b"}
    assert sorted(p.name for p in config.settings_path().parent.iterdir()) == ["settings.json"]  # no temp files


def test_save_update_without_workspace_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOMWRIGHT_WORKSPACE", str(tmp_path / "does-not-exist"))
    with pytest.raises(config.ConfigWriteError):
        config.save_update(ConfigUpdate(ollama_model=FILE_MODEL))
    assert not (tmp_path / "does-not-exist").exists()


@pytest.mark.parametrize("body, field", [
    ({"ollama_url": "ftp://x"}, "ollama_url"), ({"ollama_url": "not a url"}, "ollama_url"),
    ({"ollama_model": "bad model"}, "ollama_model"), ({"ollama_model": ""}, "ollama_model"),
    ({"ollama_url": 5}, "ollama_url"), ([], "body"), ("x", "body"),
])
def test_invalid_config_update_rejected(body, field):
    with pytest.raises(config.ConfigInvalid) as exc:
        config.parse_config_update(body)
    assert exc.value.field == field


def test_valid_config_update():
    u = config.parse_config_update({"ollama_url": "http://127.0.0.1:11500", "ollama_model": "qwen3:4b-instruct"})
    assert (u.ollama_url, u.ollama_model) == ("http://127.0.0.1:11500", "qwen3:4b-instruct")
    assert config.parse_config_update({}) == ConfigUpdate()


def test_config_response_has_limits_and_units(workspace):
    r = config.config_response()
    assert (r.ollama_url, r.ollama_model) == ("http://127.0.0.1:11434", "qwen3:4b-instruct")
    assert r.limits == Limits()
    assert r.units == {"temperature": ["K", "C", "F"], "run_length": ["fs", "ps", "ns"],
                       "pressure": ["atm", "bar", "Pa", "kPa", "MPa", "GPa"]}


def test_limits_agree_with_the_validator():
    lim = Limits()
    assert lim.temperature_K == {"min_exclusive": 0, "max_inclusive": T_MAX_K}
    assert lim.atoms == {"min": ATOMS_MIN, "max": ATOMS_MAX}
    assert lim.run_length_ps == {"min": RUN_MIN_PS, "max": RUN_MAX_PS}


# --- atomic write -------------------------------------------------------------------------------

def test_atomic_write_replaces_whole_file(tmp_path):
    path = tmp_path / "f.json"
    path.write_text("old", encoding="utf-8")
    atomic_write_text(path, "new\n")
    assert path.read_text(encoding="utf-8") == "new\n"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]


def test_atomic_write_failure_keeps_original_and_cleans_up(tmp_path, monkeypatch, telemetry_events):
    path = tmp_path / "f.json"
    path.write_text("old", encoding="utf-8")

    def broken_replace(src, dst):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(atomic_mod.os, "replace", broken_replace)
    with pytest.raises(PermissionError):
        atomic_write_text(path, "new")
    assert path.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]
    assert [(e.component, e.event) for e in telemetry_events] == [("store", "atomic_write.failed")]
    assert "PermissionError" in telemetry_events[0].data["os_error"]


def test_atomic_write_uses_same_directory(tmp_path, monkeypatch):
    seen = {}
    real_replace = os.replace

    def spy(src, dst):
        seen["src_dir"] = Path(src).parent
        real_replace(src, dst)

    monkeypatch.setattr(atomic_mod.os, "replace", spy)
    atomic_write_text(tmp_path / "f.txt", "x")
    assert seen["src_dir"] == tmp_path
