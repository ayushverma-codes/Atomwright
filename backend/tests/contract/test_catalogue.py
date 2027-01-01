"""P1-A5: contracts/codes.py equals the API_AND_SCHEMA §6 catalogue, character for character.

The expectations are parsed from the document itself, never from codes.py. The document is read
from the repo-root `docs/` (the shared copy). In a clone where the shared docs have not landed yet,
the local handoff copy (`handoff/docs/`, byte-identical by contract) is used instead. If both exist
they must be byte-identical (MERGE_CONTRACT §1.5, §13.7).
"""
import re
from pathlib import Path

import pytest

from atomwright.contracts import codes

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC_CANDIDATES = [REPO_ROOT / "docs" / "API_AND_SCHEMA.md", REPO_ROOT / "handoff" / "docs" / "API_AND_SCHEMA.md"]

_TICKS = re.compile(r"`([^`]*)`")


def _doc_lines() -> list[str]:
    found = [p for p in DOC_CANDIDATES if p.is_file()]
    if not found:
        pytest.fail("docs/API_AND_SCHEMA.md is missing (and there is no handoff/docs/ copy)")
    if len(found) == 2:
        assert found[0].read_bytes() == found[1].read_bytes(), \
            "docs/API_AND_SCHEMA.md and handoff/docs/API_AND_SCHEMA.md differ: the copies must be byte-identical"
    return found[0].read_text(encoding="utf-8").split("\n")


def _section(lines: list[str], heading: str) -> list[str]:
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(("## ", "### "))), len(lines))
    return lines[start + 1:end]


def _rows(section: list[str]) -> list[list[str]]:
    return [[c.strip() for c in line.strip().strip("|").split(" | ")] for line in section if line.startswith("| `")]


def _parse_catalogue():
    lines = _doc_lines()
    entries: dict[str, dict] = {}

    def add(code_cell: str, msg_cell: str, severity, http):
        code_list, msg_list = _TICKS.findall(code_cell), _TICKS.findall(msg_cell)
        assert len(code_list) == len(msg_list), f"cannot pair codes and messages in: {code_cell} | {msg_cell}"
        for code, message in zip(code_list, msg_list):
            assert code not in entries, f"duplicate code in API §6: {code}"
            entries[code] = {"message": message, "severity": severity, "http": http}

    for code_cell, _field, msg_cell in _rows(_section(lines, "### 6.1")):
        add(code_cell, msg_cell, "error", None)
    for code_cell, msg_cell in _rows(_section(lines, "### 6.2")):
        add(code_cell, msg_cell, "warning", None)
    for code_cell, http_cell, msg_cell in _rows(_section(lines, "### 6.3")):
        add(code_cell, msg_cell, None, int(http_cell) if http_cell.isdigit() else None)

    intro = _section(lines, "## 6.")
    labels = {r[0].strip("`"): (r[1].strip("`"), r[2].strip("`")) for r in _rows(intro)}

    status_line = next(line for line in _section(lines, "### 6.3") if line.startswith("Fixed UI status text"))
    status_texts = _TICKS.findall(status_line)
    return entries, labels, status_texts


def test_catalogue_document_parses():
    entries, labels, status_texts = _parse_catalogue()
    assert len(entries) >= 40 and len(labels) == 5 and len(status_texts) == 2


def test_every_doc_code_is_in_codes_py_and_vice_versa():
    entries, _, _ = _parse_catalogue()
    user_facing = {c for c, s in codes.CATALOGUE.items() if not s.telemetry_only}
    assert set(entries) - user_facing == set(), "in API §6 but missing from codes.py"
    assert user_facing - set(entries) == set(), "in codes.py but not in API §6"


def test_messages_match_exactly():
    entries, _, _ = _parse_catalogue()
    mismatches = {c: (codes.CATALOGUE[c].message, e["message"]) for c, e in entries.items()
                  if codes.CATALOGUE[c].message != e["message"]}
    assert mismatches == {}, "codes.py message != API §6 message (codes.py, doc)"


def test_severity_and_http_status_match():
    entries, _, _ = _parse_catalogue()
    for code, e in entries.items():
        spec = codes.CATALOGUE[code]
        assert spec.severity == e["severity"], code
        assert spec.http_status == e["http"], code


def test_field_labels_match():
    _, labels, _ = _parse_catalogue()
    assert labels == codes.FIELD_LABELS


def test_fixed_status_texts_match():
    _, _, status_texts = _parse_catalogue()
    assert status_texts == [codes.STATUS_TEXT_STOPPED, codes.STATUS_TEXT_INTERRUPTED]


def test_telemetry_only_codes_are_not_user_facing():
    entries, _, _ = _parse_catalogue()
    assert codes.TELEMETRY_ONLY_CODES == {"SUMMARY_FIDELITY_FAILED", "SUMMARY_LENGTH_INVALID"}
    assert not (codes.TELEMETRY_ONLY_CODES & set(entries))
