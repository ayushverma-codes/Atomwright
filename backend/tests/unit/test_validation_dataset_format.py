"""fixtures/validation_cases.jsonl: format (MERGE_CONTRACT §8.1), required content (CHECKLIST §2.1–§2.2)
and independence of its expectations (P1-C1, P1-C3, P1-C4). Needs no validator code: behaviour is tested in
test_validation_dataset.py (validate rows) and with the AI layer (normalize rows).
"""
import re

from atomwright.contracts import codes
from atomwright.contracts.models import Extraction
from helpers import (
    VALIDATION_CASES,
    doc_text,
    load_jsonl,
    validate_rows,
)
from tools.oracles.lattice_oracle import atoms_for, best_box

ROWS = load_jsonl(VALIDATION_CASES)
TOP_KEYS = {"id", "checklist", "description", "blocking", "target", "settings", "extraction", "expect"}
EXPECT_KEYS = {"validate": {"ok", "errors", "warnings", "resolved", "preview"},
               "normalize": {"errors", "warnings", "prefill"}}
REQUIRED_IDS = ([f"V-{i:02d}" for i in range(1, 23)] + [f"B-{i:02d}" for i in range(1, 8)]
                + ["B-08a", "B-08b", "B-08c", "B-08d", "B-09"])


def _template_regex(code: str) -> re.Pattern[str]:
    parts = re.split(r"(\{ \(from \{orig\}\)\}|\{[^{}]+\})", codes.CATALOGUE[code].message)
    out = []
    for p in parts:
        if p == codes.OPTIONAL_FROM_FRAGMENT:
            out.append(r"(?: \(from .+\))?")
        elif p.startswith("{") and p.endswith("}"):
            out.append(".+")
        else:
            out.append(re.escape(p))
    return re.compile("^" + "".join(out) + "$")


# --- format -----------------------------------------------------------------------------------

def test_g1_acceptance_every_line_is_json():
    with open(VALIDATION_CASES, encoding="utf-8") as fh:
        lines = [line for line in fh if line.strip()]
    assert len(lines) == len(ROWS) >= 46


def test_ids_unique_and_format_exact():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for r in ROWS:
        assert set(r) <= TOP_KEYS, f"{r['id']}: unexpected keys {set(r) - TOP_KEYS}"
        assert {"id", "checklist", "description", "blocking", "expect"} <= set(r), r["id"]
        assert isinstance(r["blocking"], bool) and isinstance(r["description"], str), r["id"]
        assert r["checklist"] is None or isinstance(r["checklist"], str), r["id"]
        target = r.get("target", "validate")
        assert target in EXPECT_KEYS, r["id"]
        assert set(r["expect"]) <= EXPECT_KEYS[target], f"{r['id']}: expect keys {set(r['expect'])}"
        if target == "validate":
            assert isinstance(r.get("settings"), dict) and "extraction" not in r, r["id"]
            assert isinstance(r["expect"].get("ok"), bool), f"{r['id']}: validate rows need expect.ok"
        else:
            assert isinstance(r.get("extraction"), dict) and "settings" not in r, r["id"]
            Extraction.model_validate(r["extraction"])


def test_required_content_present_and_blocking():
    by_id = {r["id"]: r for r in ROWS}
    missing = [i for i in REQUIRED_IDS if i not in by_id]
    assert missing == []
    for i in REQUIRED_IDS:
        assert by_id[i]["blocking"] is True, i
        assert by_id[i]["checklist"] and i[:4] in by_id[i]["checklist"], i
    extra = [r for r in ROWS if r["id"] not in REQUIRED_IDS]
    assert len(extra) >= 15
    normalize_codes = {i["code"] for r in ROWS if r.get("target") == "normalize"
                       for i in r["expect"].get("errors", []) + r["expect"].get("warnings", [])}
    assert {"UNIT_UNSUPPORTED", "REQUEST_PARTS_IGNORED"} <= normalize_codes
    for r in ROWS:
        if r["id"].startswith("V-"):
            assert r["expect"]["ok"] is False and all("message" in e for e in r["expect"]["errors"]), r["id"]
        if r["id"].startswith("B-"):
            assert r["expect"]["ok"] is True, r["id"]


def test_v_row_messages_equal_checklist_text():
    """Every single-error V row carries exactly the code and message of CHECKLIST §2.1."""
    table = {}
    for line in doc_text("CHECKLIST.md").split("\n"):
        m = re.match(r"^\| \[ \] (V-\d\d) \| .* \| `([A-Z_]+)` \| `(.+)` \|$", line)
        if m:
            table[m.group(1)] = (m.group(2), m.group(3))
    assert len(table) == 21, f"parsed {len(table)} CHECKLIST rows"
    by_id = {r["id"]: r for r in ROWS}
    for vid, (code, message) in table.items():
        errors = by_id[vid]["expect"]["errors"]
        assert [(e["code"], e["message"]) for e in errors] == [(code, message)], vid
    assert {e["field"] for e in by_id["V-22"]["expect"]["errors"]} == {"material", "temperature", "atoms", "run_length"}


def test_every_expected_message_fits_its_catalogue_template():
    for r in ROWS:
        for issue in r["expect"].get("errors", []) + r["expect"].get("warnings", []):
            if "message" in issue:
                assert _template_regex(issue["code"]).match(issue["message"]), f"{r['id']}: {issue['message']!r}"


def test_lattice_expectations_come_from_the_oracle():
    """P1-C4: resolved.cells / atoms_actual agree with the brute-force oracle (which never imports atomwright)."""
    checked = 0
    for r in validate_rows():
        resolved = r["expect"].get("resolved", {})
        if "cells" in resolved or "atoms_actual" in resolved:
            box = best_box(int(r["settings"]["atoms"]))
            if "cells" in resolved:
                assert resolved["cells"] == list(box), r["id"]
            if "atoms_actual" in resolved:
                assert resolved["atoms_actual"] == atoms_for(box), r["id"]
            checked += 1
    assert checked >= 6


def test_oracle_does_not_import_atomwright():
    import ast
    from pathlib import Path

    import tools.oracles.lattice_oracle as oracle
    tree = ast.parse(Path(oracle.__file__).read_text(encoding="utf-8"))
    imported = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    imported += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert imported and not [m for m in imported if m.split(".")[0] == "atomwright"]
