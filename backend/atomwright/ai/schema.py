"""The JSON Schema sent to Ollama as `format` (MERGE_CONTRACT §5.2 seam; API_AND_SCHEMA §4.2).

Built from Extraction.model_json_schema() and post-processed, because Pydantic does not list defaulted
fields as required:
- every object gets `additionalProperties: false` and `required` = all of its properties;
- nullable `anyOf [X, null]` is flattened to `type: [X, "null"]` (the API §4.2 shape);
- `unsupported_requests` items get `maxLength: 120` (the model only documents that limit);
- `title` and `default` keys are dropped (noise for the grammar).
`material_requested` keeps `maxLength: 80` and never gets an enum (ADR-02: unsupported metals must be
refused by Python, not coerced by the model).
"""
import copy
from functools import lru_cache
from typing import Any

from atomwright.contracts.models import Extraction

UNSUPPORTED_ITEM_MAX_LENGTH = 120


def _clean(node: Any) -> Any:
    if isinstance(node, list):
        return [_clean(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {k: _clean(v) for k, v in node.items() if k not in ("title", "default")}
    any_of = out.get("anyOf")
    if isinstance(any_of, list) and len(any_of) == 2 and {"type": "null"} in any_of:
        other = next(o for o in any_of if o != {"type": "null"})
        if isinstance(other.get("type"), str):
            merged = {k: v for k, v in other.items() if k != "type"}
            merged["type"] = [other["type"], "null"]
            out.pop("anyOf")
            out = {**merged, **out}
    if "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out["properties"])
    return out


@lru_cache(maxsize=1)
def _schema() -> dict:
    schema = _clean(Extraction.model_json_schema())
    schema["properties"]["unsupported_requests"]["items"]["maxLength"] = UNSUPPORTED_ITEM_MAX_LENGTH
    return schema


def extraction_json_schema() -> dict:
    """A fresh copy of the post-processed schema (callers may not mutate the cached one)."""
    return copy.deepcopy(_schema())
