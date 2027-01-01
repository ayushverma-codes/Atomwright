"""Runtime configuration (MERGE_CONTRACT §6; PROJECT_SPEC §5.1).

Every ATOMWRIGHT_* variable of §6 with its default. `ollama_url` and `ollama_model` follow the
precedence `<workspace>/.atomwright/settings.json` → env → default, field by field. Values are read
fresh on every call to `load_settings()`, so a `PUT /api/config` takes effect on the next request.

- An invalid numeric env value (port, timeouts) raises ConfigError: the server refuses to start
  rather than silently using a default.
- An unreadable or invalid settings.json is ignored (env/default apply) and reported as the
  telemetry warning `store/settings.invalid`; the next successful PUT rewrites it.
- settings.json is written atomically (temp file + os.replace) via atomwright.store.
"""
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from atomwright import telemetry
from atomwright.contracts.models import ConfigResponse, ConfigUpdate, Limits
from atomwright.store import atomic_write_text
from atomwright.validation import UNITS

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"
DEFAULT_PORT = 8000
DEFAULT_WORKSPACE = "/workspace"
DEFAULT_LMP_PATH = "/opt/lammps/bin/lmp"
DEFAULT_POTENTIALS_DIR = "/opt/lammps/potentials"
DEFAULT_STATIC_DIR = "/app/static"
DEFAULT_PARSE_TIMEOUT_S = 45.0
DEFAULT_SUMMARY_TIMEOUT_S = 60.0
DEFAULT_LOG_LEVEL = "info"

SETTINGS_DIR = ".atomwright"
SETTINGS_FILE = "settings.json"
SAVED_KEYS = ("ollama_url", "ollama_model")


class ConfigError(ValueError):
    """An environment variable holds a value the app cannot use."""


class ConfigInvalid(ValueError):
    """A PUT /api/config body is invalid; `field` names the first offending setting (CONFIG_INVALID)."""

    def __init__(self, field: str):
        super().__init__(field)
        self.field = field


class ConfigWriteError(OSError):
    """settings.json could not be written (workspace missing or not writable)."""


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    ollama_model: str
    port: int
    workspace: Path
    lmp_path: Path
    potentials_dir: Path
    static_dir: Path
    parse_timeout_s: float
    summary_timeout_s: float
    telemetry_file: str | None
    log_level: str


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else None


def _env_port() -> int:
    raw = _env("ATOMWRIGHT_PORT")
    if raw is None:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        raise ConfigError(f"ATOMWRIGHT_PORT must be an integer, got {raw!r}") from None
    if not 1 <= port <= 65535:
        raise ConfigError(f"ATOMWRIGHT_PORT must be 1..65535, got {port}")
    return port


def _env_seconds(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number of seconds, got {raw!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} must be a positive number of seconds, got {raw!r}")
    return value


def workspace_dir() -> Path:
    return Path(_env("ATOMWRIGHT_WORKSPACE") or DEFAULT_WORKSPACE)


def settings_path(workspace: Path | None = None) -> Path:
    return (workspace or workspace_dir()) / SETTINGS_DIR / SETTINGS_FILE


def read_saved(workspace: Path | None = None) -> dict[str, str]:
    """The saved ollama_url/ollama_model ({} if there is no usable settings.json)."""
    path = settings_path(workspace)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("settings.json must contain a JSON object")
        saved = ConfigUpdate.model_validate({k: data[k] for k in SAVED_KEYS if k in data})
    except (OSError, ValueError, ValidationError) as exc:
        telemetry.emit("store", "settings.invalid", level="warning",
                       data={"path": str(path), "reason": f"{type(exc).__name__}: {exc}"[:500]})
        return {}
    return {k: v for k, v in saved.model_dump().items() if v is not None}


def load_settings() -> Settings:
    """Current settings. Cheap; call per request."""
    workspace = workspace_dir()
    saved = read_saved(workspace)
    return Settings(
        ollama_url=saved.get("ollama_url") or _env("ATOMWRIGHT_OLLAMA_URL") or DEFAULT_OLLAMA_URL,
        ollama_model=saved.get("ollama_model") or _env("ATOMWRIGHT_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
        port=_env_port(),
        workspace=workspace,
        lmp_path=Path(_env("ATOMWRIGHT_LMP_PATH") or DEFAULT_LMP_PATH),
        potentials_dir=Path(_env("ATOMWRIGHT_POTENTIALS_DIR") or DEFAULT_POTENTIALS_DIR),
        static_dir=Path(_env("ATOMWRIGHT_STATIC_DIR") or DEFAULT_STATIC_DIR),
        parse_timeout_s=_env_seconds("ATOMWRIGHT_PARSE_TIMEOUT_S", DEFAULT_PARSE_TIMEOUT_S),
        summary_timeout_s=_env_seconds("ATOMWRIGHT_SUMMARY_TIMEOUT_S", DEFAULT_SUMMARY_TIMEOUT_S),
        telemetry_file=_env(telemetry.ENV_TELEMETRY_FILE),
        log_level=telemetry.min_level(),
    )


def parse_config_update(payload: Any) -> ConfigUpdate:
    """Validate a PUT /api/config body. Raises ConfigInvalid(field) → 422 CONFIG_INVALID."""
    if not isinstance(payload, dict):
        raise ConfigInvalid("body")
    try:
        return ConfigUpdate.model_validate(payload)
    except ValidationError as exc:
        loc = exc.errors()[0].get("loc") or ("body",)
        raise ConfigInvalid(str(loc[0])) from None


def save_update(update: ConfigUpdate, workspace: Path | None = None) -> Settings:
    """Merge `update` (None = leave unchanged) into settings.json atomically; return the new settings.
    `workspace` defaults to ATOMWRIGHT_WORKSPACE (an app built with fixed Settings passes its own)."""
    workspace = workspace or workspace_dir()
    merged = read_saved(workspace)
    merged.update({k: v for k, v in update.model_dump().items() if v is not None})
    path = settings_path(workspace)
    try:
        path.parent.mkdir(exist_ok=True)  # never creates the workspace root itself
        atomic_write_text(path, json.dumps(merged, indent=2, sort_keys=True) + "\n")
    except OSError as exc:
        raise ConfigWriteError(f"cannot write {path}: {exc}") from exc
    return load_settings()


def config_response(settings: Settings | None = None) -> ConfigResponse:
    """GET/PUT /api/config body: AI settings plus the limits and accepted units the UI mirrors."""
    s = settings or load_settings()
    return ConfigResponse(ollama_url=s.ollama_url, ollama_model=s.ollama_model, limits=Limits(),
                          units={k: list(v) for k, v in UNITS.items()})
