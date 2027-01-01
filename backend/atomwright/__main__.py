"""`python -m atomwright`: serve the API on 127.0.0.1:$ATOMWRIGHT_PORT (Phase 1 task 0.3; MERGE_CONTRACT §6).

The bind host is always 127.0.0.1 and is not configurable. Before uvicorn starts, the port is test-bound;
if that fails, `startup/app.bind_failed` is emitted and the process exits 1 with a clear message on
stderr. A bad ATOMWRIGHT_* value (config.ConfigError) exits 2. Uvicorn's own log lines go to stderr
and its access log is off, so stdout carries only telemetry JSON lines (MERGE_CONTRACT §9.1).
"""
import socket
import sys

import uvicorn

from atomwright import telemetry
from atomwright.api import create_app
from atomwright.config import ConfigError, load_settings

HOST = "127.0.0.1"


def port_is_free(host: str, port: int) -> OSError | None:
    """None if host:port can be bound now, else the OSError from bind()."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # same option uvicorn uses
        try:
            sock.bind((host, port))
        except OSError as exc:
            return exc
    return None


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        sys.stderr.write(f"atomwright: configuration error: {exc}\n")
        return 2
    error = port_is_free(HOST, settings.port)
    if error is not None:
        telemetry.emit("startup", "app.bind_failed", level="error",
                       data={"host": HOST, "port": settings.port, "os_error": str(error)})
        sys.stderr.write(f"atomwright: cannot listen on {HOST}:{settings.port} ({error.strerror or error}). "
                         f"Is another Atomwright already running? Stop it or set ATOMWRIGHT_PORT.\n")
        return 1
    uvicorn.run(create_app(), host=HOST, port=settings.port, access_log=False, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
