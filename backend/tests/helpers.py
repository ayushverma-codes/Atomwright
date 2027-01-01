"""Shared test helpers: repo paths, normative doc lookup, JSONL loading, the MERGE_CONTRACT §8.1
matching semantics for fixtures/validation_cases.jsonl (used by the unit and HTTP dataset tests), and a
handle on a running tools/fake_ollama process."""
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from atomwright.contracts.models import Issue

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "fixtures"
VALIDATION_CASES = FIXTURES / "validation_cases.jsonl"
FLOAT_TOL = 1e-9


def doc_text(name: str) -> str:
    """A normative doc from repo-root docs/, or the local handoff/docs/ copy until docs/ lands.
    If both exist they must be byte-identical (MERGE_CONTRACT §1.5)."""
    found = [p for p in (REPO_ROOT / "docs" / name, REPO_ROOT / "handoff" / "docs" / name) if p.is_file()]
    if not found:
        pytest.fail(f"docs/{name} is missing (and there is no handoff/docs/ copy)")
    if len(found) == 2:
        assert found[0].read_bytes() == found[1].read_bytes(), f"docs/{name} and handoff/docs/{name} differ"
    return found[0].read_text(encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                obj = json.loads(line)
                assert isinstance(obj, dict), f"{path.name}:{n} is not a JSON object"
                rows.append(obj)
    return rows


def validate_rows() -> list[dict[str, Any]]:
    return [r for r in load_jsonl(VALIDATION_CASES) if r.get("target", "validate") == "validate"]


def normalize_rows() -> list[dict[str, Any]]:
    return [r for r in load_jsonl(VALIDATION_CASES) if r.get("target") == "normalize"]


def subset_mismatches(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Differences where `expected` is not contained in `actual` (dicts: subset by key, recursively;
    lists/tuples: same length, element-wise; floats: |a - b| <= 1e-9)."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path or '.'}: expected an object, got {actual!r}"]
        out: list[str] = []
        for key, value in expected.items():
            if key not in actual:
                out.append(f"{path}.{key}: missing")
            else:
                out.extend(subset_mismatches(value, actual[key], f"{path}.{key}"))
        return out
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return [f"{path}: expected {expected!r}, got {actual!r}"]
        out = []
        for i, (e, a) in enumerate(zip(expected, actual)):
            out.extend(subset_mismatches(e, a, f"{path}[{i}]"))
        return out
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return [] if expected == actual else [f"{path}: expected {expected!r}, got {actual!r}"]
    if isinstance(expected, (int, float)):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return [f"{path}: expected {expected!r}, got {actual!r}"]
        if math.isclose(expected, actual, rel_tol=0, abs_tol=FLOAT_TOL):
            return []
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return [] if expected == actual else [f"{path}: expected {expected!r}, got {actual!r}"]


def issue_mismatches(expect: dict[str, Any], errors: list[Issue], warnings: list[Issue]) -> list[str]:
    """§8.1: errors = EXACT set match on (code, field), message exact when given; warnings = subset match."""
    out: list[str] = []
    want = [(e["code"], e.get("field")) for e in expect.get("errors", [])]
    got = [(e.code, e.field) for e in errors]
    if sorted(want, key=str) != sorted(got, key=str):
        out.append(f"errors: expected {want}, got {got}")
    else:
        for e in expect.get("errors", []):
            if "message" in e:
                actual = next(x.message for x in errors if (x.code, x.field) == (e["code"], e.get("field")))
                if actual != e["message"]:
                    out.append(f"message for {e['code']}: expected {e['message']!r}, got {actual!r}")
    for w in expect.get("warnings", []):
        if not any(x.code == w["code"] and ("message" not in w or x.message == w["message"]) for x in warnings):
            out.append(f"warning not found: {w} in {[(x.code, x.message) for x in warnings]}")
    return out


# --- fake Ollama process (tools/fake_ollama) ------------------------------------------------------

class FakeOllama:
    """A running `python -m tools.fake_ollama` subprocess on a free port."""

    def __init__(self, *args: str):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "tools.fake_ollama", "--port", "0", *args],
            cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        first = self.proc.stdout.readline().strip()
        if not first.startswith("fake_ollama listening on "):
            self.proc.kill()
            _, err = self.proc.communicate(timeout=5)
            raise RuntimeError(f"fake_ollama did not start: {first!r} {err!r}")
        self.url = first.rsplit(" ", 1)[1]

    def set_scenario(self, scenario: str, extraction: dict | None = None) -> None:
        body: dict[str, Any] = {"scenario": scenario}
        if extraction is not None:
            body["extraction"] = extraction
        httpx.post(f"{self.url}/__scenario", json=body, timeout=5).raise_for_status()

    def last_request(self) -> Any:
        return httpx.get(f"{self.url}/__last_request", timeout=5).json()

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream:
                stream.close()
