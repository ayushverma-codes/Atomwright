"""GET /api/health parts (Phase 1 task 7.2; backend-lammps-skill §10). Each part reports, never raises.

- workspace: {"mounted": the path is a directory, "writable": a temp file can be created and removed
  there, "path": the configured path};
- lammps: {"ok": the binary exists and is executable, "version": first line of <root>/VERSION where
  <root> = dirname(dirname(lmp_path)) (/opt/lammps/VERSION in the image; "unknown" if absent),
  "eam": `lmp -h` lists the eam pair style (cached per binary path; refreshed at startup),
  "potentials": which of Cu_u3.eam / Ni_u3.eam exist in ATOMWRIGHT_POTENTIALS_DIR};
- ollama: atomwright.ai.probe (2 s).
"""
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from atomwright import __version__, telemetry
from atomwright.ai import probe
from atomwright.config import Settings
from atomwright.contracts import codes
from atomwright.contracts.models import HealthResponse

POTENTIAL_FILES = ("Cu_u3.eam", "Ni_u3.eam")
LMP_HELP_TIMEOUT_S = 10.0
_EAM_RE = re.compile(r"\beam\b")

_eam_cache: dict[str, bool] = {}
_eam_lock = threading.Lock()


def workspace_status(path: Path) -> dict:
    try:
        mounted = path.is_dir()
    except OSError:
        mounted = False
    writable = False
    if mounted:
        try:
            with tempfile.NamedTemporaryFile(dir=path, prefix=".atomwright-probe-"):
                writable = True
        except OSError:
            writable = False
    return {"mounted": mounted, "writable": writable, "path": str(path)}


def check_workspace(path: Path) -> dict:
    """workspace_status plus the `store/workspace.check` event (MERGE_CONTRACT §9.2 F-13); run at startup."""
    status = workspace_status(path)
    ok = status["mounted"] and status["writable"]
    telemetry.emit("store", "workspace.check", level="info" if ok else "warning",
                   code=None if ok else codes.WORKSPACE_UNAVAILABLE, data=status)
    return status


def lammps_version(lmp_path: Path) -> str:
    try:
        lines = (lmp_path.parent.parent / "VERSION").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return "unknown"
    return lines[0].strip() if lines and lines[0].strip() else "unknown"


def is_executable(lmp_path: Path) -> bool:
    try:
        return lmp_path.is_file() and os.access(lmp_path, os.X_OK)
    except OSError:
        return False


def lists_eam(lmp_path: Path) -> bool:
    """Run `<lmp> -h` (argument list, no shell) and look for the eam pair style."""
    if not is_executable(lmp_path):
        return False
    try:
        out = subprocess.run([str(lmp_path), "-h"], stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, errors="replace", timeout=LMP_HELP_TIMEOUT_S,
                             env={**os.environ, "OMP_NUM_THREADS": "1"})
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(_EAM_RE.search(out.stdout + out.stderr))


def eam_supported(lmp_path: Path, *, refresh: bool = False) -> bool:
    key = str(lmp_path)
    with _eam_lock:
        if not refresh and key in _eam_cache:
            return _eam_cache[key]
    value = lists_eam(lmp_path)
    with _eam_lock:
        _eam_cache[key] = value
    return value


def lammps_status(lmp_path: Path, potentials_dir: Path, *, refresh: bool = False) -> dict:
    return {
        "ok": is_executable(lmp_path),
        "version": lammps_version(lmp_path),
        "eam": eam_supported(lmp_path, refresh=refresh),
        "potentials": [name for name in POTENTIAL_FILES if _is_file(potentials_dir / name)],
    }


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def health_response(settings: Settings) -> HealthResponse:
    return HealthResponse(
        app="ok",
        version=__version__,
        workspace=workspace_status(settings.workspace),
        lammps=lammps_status(settings.lmp_path, settings.potentials_dir),
        ollama=probe(settings.ollama_url, settings.ollama_model),
        active_run=None,  # the run manager arrives in Phase 2
    )
