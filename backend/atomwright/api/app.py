"""The FastAPI app factory and lifespan (Phase 1 task 7.1; backend-lammps-skill §2, §9).

create_app(settings=None):
- settings None (production, `python -m atomwright`): every request reads `config.load_settings()`,
  i.e. settings.json → env → default, fresh each time;
- settings given (tests): that Settings object is used as is, except `ollama_url` / `ollama_model`,
  which a settings.json in its workspace still overrides (the same precedence; PUT /api/config writes
  there).
Lifespan: `store/workspace.check`, the `lmp -h` eam check (cached for /api/health), a first Ollama
probe, then `startup/app.startup`; on shutdown `startup/app.shutdown`. Run recovery and the static UI
arrive in Phase 2. `/openapi.json` stays enabled (MERGE_CONTRACT §3.6).
"""
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from atomwright import __version__, telemetry
from atomwright.ai import probe
from atomwright.config import Settings, load_settings, read_saved

from .errors import EXCEPTION_HANDLERS, RequestContextMiddleware
from .health import check_workspace, lammps_status
from .routes import router


def settings_provider(fixed: Settings | None) -> Callable[[], Settings]:
    if fixed is None:
        return load_settings

    def current() -> Settings:
        saved = read_saved(fixed.workspace)
        return replace(fixed, ollama_url=saved.get("ollama_url") or fixed.ollama_url,
                       ollama_model=saved.get("ollama_model") or fixed.ollama_model)

    return current


def _startup_checks(s: Settings) -> dict:
    workspace = check_workspace(s.workspace)
    lammps = lammps_status(s.lmp_path, s.potentials_dir, refresh=True)
    ollama = probe(s.ollama_url, s.ollama_model)
    return {"version": __version__, "port": s.port, "workspace": workspace,
            "lammps": {"ok": lammps["ok"], "eam": lammps["eam"], "potentials": lammps["potentials"]},
            "ollama": ollama.status}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = app.state.current_settings()
    data = await run_in_threadpool(_startup_checks, s)
    telemetry.emit("startup", "app.startup", data=data)
    try:
        yield
    finally:
        telemetry.emit("startup", "app.shutdown", data={"version": __version__})


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Atomwright", version=__version__, lifespan=lifespan)
    app.state.current_settings = settings_provider(settings)
    for exc_class, handler in EXCEPTION_HANDLERS.items():
        app.add_exception_handler(exc_class, handler)
    app.include_router(router)
    app.add_middleware(RequestContextMiddleware)
    return app
