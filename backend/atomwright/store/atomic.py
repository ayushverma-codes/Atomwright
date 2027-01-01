"""Atomic file writes: write a temp file in the same directory, fsync, then os.replace (MERGE_CONTRACT §13.4).

A reader never sees a half-written file: it sees either the old content or the new content. On failure
the temp file is removed, the original is left untouched, `store/atomic_write.failed` is emitted
(F-14, `data.os_error`) and the OSError is re-raised for the caller to map to an API error.
"""
import os
import tempfile
from pathlib import Path

from atomwright import telemetry


def atomic_write_text(path: Path, text: str, *, run_id: str | None = None, project: str | None = None) -> None:
    path = Path(path)
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    except OSError as exc:
        telemetry.emit("store", "atomic_write.failed", level="error", run_id=run_id, project=project,
                       data={"path": str(path), "os_error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass  # mkstemp or the write never created it; nothing to clean up
