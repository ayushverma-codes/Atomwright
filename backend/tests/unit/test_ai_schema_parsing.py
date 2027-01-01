"""extraction_json_schema(), strip_think() and parse_extraction() (Phase 1 tasks 6.1, 6.2; adherence
matrix "schema shape", ai-ds-quality-skill §2.5)."""
import json

import pytest

from atomwright.ai import extraction_json_schema, parse_extraction, strip_think
from atomwright.contracts.llm import LLMBadOutput
from atomwright.contracts.models import Extraction

ROOT_KEYS = ["material_requested", "material_source", "temperature", "atoms", "run_length", "pressure",
             "unsupported_requests"]
OK = {
    "material_requested": "copper", "material_source": "explicit",
    "temperature": {"value": 300, "unit": "K", "source": "explicit"},
    "atoms": {"value": 500, "unit": None, "source": "explicit"},
    "run_length": {"value": 20, "unit": "ps", "source": "explicit"},
    "pressure": {"value": None, "unit": None, "source": "absent"},
    "unsupported_requests": [],
}


# --- schema shape -----------------------------------------------------------------------------

def _quantity_schema(schema: dict, prop: str) -> dict:
    node = schema["properties"][prop]
    ref = node["$ref"].split("/")[-1]
    return schema["$defs"][ref]


def test_root_is_closed_and_fully_required():
    s = extraction_json_schema()
    assert s["type"] == "object" and s["additionalProperties"] is False
    assert s["required"] == ROOT_KEYS and list(s["properties"]) == ROOT_KEYS


@pytest.mark.parametrize("prop", ["temperature", "atoms", "run_length", "pressure"])
def test_quantity_objects_are_closed_and_fully_required(prop):
    q = _quantity_schema(extraction_json_schema(), prop)
    assert q["type"] == "object" and q["additionalProperties"] is False
    assert q["required"] == ["value", "unit", "source"]
    assert q["properties"]["value"]["type"] == ["number", "null"]
    assert q["properties"]["unit"]["type"] == ["string", "null"]
    assert q["properties"]["source"]["enum"] == ["explicit", "inferred", "absent"]


def test_material_requested_is_open_vocabulary():
    m = extraction_json_schema()["properties"]["material_requested"]
    assert m == {"maxLength": 80, "type": ["string", "null"]}
    assert "enum" not in json.dumps(m)


def test_unsupported_requests_limits():
    u = extraction_json_schema()["properties"]["unsupported_requests"]
    assert u["type"] == "array" and u["maxItems"] == 5
    assert u["items"] == {"type": "string", "maxLength": 120}


def test_no_command_path_or_script_field():  # C3.1
    text = json.dumps(extraction_json_schema()).lower()
    for word in ("command", "path", "script", "shell", "file"):
        assert word not in text


def test_schema_is_a_fresh_copy_and_json_serialisable():
    a = extraction_json_schema()
    a["properties"].clear()
    b = extraction_json_schema()
    assert list(b["properties"]) == ROOT_KEYS
    assert json.loads(json.dumps(b)) == b


def test_extra_key_rejected_by_model():
    with pytest.raises(Exception):
        Extraction.model_validate({**OK, "command": "shell rm -rf ~"})


# --- strip_think --------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ('{"a": 1}', '{"a": 1}'),
    ('<think>hmm</think>{"a": 1}', '{"a": 1}'),
    ('<THINK>\nmulti\nline\n</Think>\n  {"a": 1}  ', '{"a": 1}'),
    ('<think>a</think>x<think>b</think>y', "xy"),
    ('<think>never closed {"a": 1}', '{"a": 1}'),
    ('<think>never closed and no json', ""),
    ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ('<think>t</think>\n```\n{"a": 1}\n```\n', '{"a": 1}'),
    ("  plain summary text.  ", "plain summary text."),
])
def test_strip_think(raw, expected):
    assert strip_think(raw) == expected


# --- parse_extraction ----------------------------------------------------------------------------

def test_parse_ok():
    e = parse_extraction(json.dumps(OK))
    assert e.material_requested == "copper" and e.temperature.value == 300 and e.atoms.unit is None


@pytest.mark.parametrize("text", [
    "not json",
    "[1, 2]",
    json.dumps({"material": "copper", "temp": 300}),                            # off_schema
    json.dumps({k: v for k, v in OK.items() if k != "pressure"}),              # missing key
    json.dumps({**OK, "command": "shell rm -rf ~"}),                            # extra key
    json.dumps({**OK, "temperature": {"value": 300, "unit": "K"}}),            # quantity key missing
    json.dumps({**OK, "temperature": {"value": 300, "unit": "K", "source": "explicit", "x": 1}}),
    json.dumps({**OK, "temperature": 300}),                                     # not an object
    json.dumps({**OK, "temperature": {"value": "300", "unit": "K", "source": "explicit"}}),  # strict
    json.dumps({**OK, "atoms": {"value": True, "unit": None, "source": "explicit"}}),        # strict
    json.dumps({**OK, "temperature": {"value": 300, "unit": "K", "source": "stated"}}),
    json.dumps({**OK, "material_requested": "x" * 81}),
    json.dumps({**OK, "unsupported_requests": ["a"] * 6}),
    json.dumps({**OK, "unsupported_requests": ["x" * 121]}),
    json.dumps({**OK, "unsupported_requests": [5]}),
    json.dumps({**OK, "unsupported_requests": "plot the RDF"}),
])
def test_parse_rejects_off_schema(text):
    with pytest.raises(LLMBadOutput):
        parse_extraction(text)


def test_parse_keeps_unknown_metal_verbatim():
    e = parse_extraction(json.dumps({**OK, "material_requested": "aluminium"}))
    assert e.material_requested == "aluminium"
