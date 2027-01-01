"""Unit tests for atomwright.telemetry (Phase 1 task 2.2; supports P1-E5)."""
import json
import re
import threading

import pytest
from pydantic import ValidationError

from atomwright import telemetry
from atomwright.contracts.telemetry import TelemetryEvent

TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")


def _stdout_events(out: str) -> list[TelemetryEvent]:
    return [TelemetryEvent.model_validate_json(line) for line in out.splitlines() if line.strip()]


def test_emit_builds_valid_event(telemetry_events):
    ev = telemetry.emit("ai.extract", "extract.failed", level="warning", code="AI_BAD_OUTPUT",
                        duration_ms=812, data={"attempts": 2, "model": "qwen3:4b-instruct"})
    assert ev is not None
    assert telemetry_events == [ev]
    assert TS.match(ev.ts)
    assert (ev.schema_version, ev.component, ev.event, ev.code, ev.level) == \
        (1, "ai.extract", "extract.failed", "AI_BAD_OUTPUT", "warning")
    assert ev.data == {"attempts": 2, "model": "qwen3:4b-instruct"}
    assert ev.run_id is None and ev.project is None and ev.request_id is None


def test_stdout_gets_one_valid_json_line_per_event(capsys):
    telemetry.emit("startup", "app.startup")
    telemetry.emit("validator", "validate.completed", data={"ok": False, "error_codes": ["ATOMS_TOO_MANY"]})
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 2
    for line in lines:
        json.loads(line)  # plain JSON, one object per line
    events = _stdout_events(out)
    assert [e.event for e in events] == ["app.startup", "validate.completed"]


def test_file_sink_appends(tmp_path, monkeypatch, capsys):
    path = tmp_path / "tel.jsonl"
    path.write_text('{"pre":"existing"}\n', encoding="utf-8")
    monkeypatch.setenv("ATOMWRIGHT_TELEMETRY_FILE", str(path))
    telemetry.emit("startup", "app.startup")
    telemetry.emit("startup", "app.shutdown")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"pre":"existing"}'
    assert [TelemetryEvent.model_validate_json(x).event for x in lines[1:]] == ["app.startup", "app.shutdown"]
    # stdout always receives the events too (§9.1)
    assert [e.event for e in _stdout_events(capsys.readouterr().out)] == ["app.startup", "app.shutdown"]


def test_no_file_written_when_env_unset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    telemetry.emit("startup", "app.startup")
    assert list(tmp_path.iterdir()) == []


def test_file_sink_failure_does_not_raise(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ATOMWRIGHT_TELEMETRY_FILE", str(tmp_path))  # a directory: open() fails
    ev = telemetry.emit("store", "atomic_write.failed", data={"os_error": "x"})
    assert ev is not None
    captured = capsys.readouterr()
    assert "cannot append to" in captured.err
    assert [e.event for e in _stdout_events(captured.out)] == ["atomic_write.failed"]


@pytest.mark.parametrize("configured, emitted", [
    (None, {"info", "warning", "error"}),
    ("debug", {"debug", "info", "warning", "error"}),
    ("info", {"info", "warning", "error"}),
    ("warning", {"warning", "error"}),
    ("error", {"error"}),
    ("ERROR", {"error"}),
    ("nonsense", {"info", "warning", "error"}),
])
def test_level_filter(configured, emitted, monkeypatch, telemetry_events):
    if configured is not None:
        monkeypatch.setenv("ATOMWRIGHT_LOG_LEVEL", configured)
    results = {lvl: telemetry.emit("api", "test.level", level=lvl) for lvl in ("debug", "info", "warning", "error")}
    assert {e.level for e in telemetry_events} == emitted
    assert {lvl for lvl, ev in results.items() if ev is not None} == emitted


def test_request_id_propagates_from_context(telemetry_events):
    token = telemetry.set_request_id("X-MAL-01")
    try:
        telemetry.emit("ai.extract", "extract.retry", level="warning", code="AI_BAD_OUTPUT")
    finally:
        telemetry.reset_request_id(token)
    telemetry.emit("ai.extract", "extract.completed")
    assert [e.request_id for e in telemetry_events] == ["X-MAL-01", None]
    assert telemetry.current_request_id() is None


def test_request_id_is_per_thread_context(telemetry_events):
    seen: dict[str, str | None] = {}

    def worker(name: str) -> None:
        token = telemetry.set_request_id(name)
        try:
            seen[name] = telemetry.emit("api", "test.thread").request_id
        finally:
            telemetry.reset_request_id(token)

    threads = [threading.Thread(target=worker, args=(f"req-{i}",)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {f"req-{i}": f"req-{i}" for i in range(5)}


def test_concurrent_file_writes_are_whole_lines(tmp_path, monkeypatch):
    path = tmp_path / "tel.jsonl"
    monkeypatch.setenv("ATOMWRIGHT_TELEMETRY_FILE", str(path))

    def worker(i: int) -> None:
        for j in range(50):
            telemetry.emit("runner", "test.concurrent", data={"worker": i, "n": j, "pad": "x" * 200})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 400
    events = [TelemetryEvent.model_validate_json(x) for x in lines]
    assert sorted((e.data["worker"], e.data["n"]) for e in events) == [(i, j) for i in range(8) for j in range(50)]


def test_invalid_component_or_level_raises():
    with pytest.raises(ValidationError):
        telemetry.emit("frontend", "x")
    with pytest.raises(KeyError):
        telemetry.emit("api", "x", level="critical")


def test_data_is_copied_not_shared(telemetry_events):
    payload = {"a": 1}
    telemetry.emit("api", "one", data=payload)
    telemetry.emit("api", "two")
    payload["a"] = 2
    assert telemetry_events[0].data == {"a": 1}
    assert telemetry_events[1].data == {}


def test_capture_stops_after_block():
    with telemetry.capture() as events:
        telemetry.emit("api", "inside")
    telemetry.emit("api", "outside")
    assert [e.event for e in events] == ["inside"]


def test_utc_timestamp_format():
    assert TS.match(telemetry.utc_timestamp())
