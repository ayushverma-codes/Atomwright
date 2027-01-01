"""Model-reply clean-up and strict extraction parsing (Phase 1 task 6.2).

strip_think() removes reasoning blocks and wrappers; parse_extraction() turns the cleaned text into an
Extraction or raises LLMBadOutput. The model output is untrusted: keys must match the schema exactly
(never filled with defaults), values are validated strictly (no "300" → 300, no true → 1.0).
"""
import json
import re

from pydantic import ValidationError

from atomwright.contracts.llm import LLMBadOutput
from atomwright.contracts.models import Extraction

ROOT_KEYS = frozenset({"material_requested", "material_source", "temperature", "atoms", "run_length",
                       "pressure", "unsupported_requests"})
QUANTITY_KEYS = frozenset({"value", "unit", "source"})
QUANTITY_FIELDS = ("temperature", "atoms", "run_length", "pressure")
MAX_UNSUPPORTED_ITEMS = 5
MAX_UNSUPPORTED_ITEM_LENGTH = 120

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_OPEN_THINK = re.compile(r"^\s*<think>", re.IGNORECASE)
_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n(.*)\n```$", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove every <think>…</think> block (non-greedy, case-insensitive), an unterminated leading
    <think> up to the first "{", surrounding whitespace and one surrounding code fence."""
    out = _THINK_BLOCK.sub("", text)
    if _OPEN_THINK.match(out):
        brace = out.find("{")
        out = out[brace:] if brace != -1 else ""
    out = out.strip()
    fenced = _FENCE.match(out)
    if fenced:
        out = fenced.group(1).strip()
    return out


def parse_extraction(text: str) -> Extraction:
    """Cleaned model text → Extraction. Any deviation from the schema raises LLMBadOutput."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise LLMBadOutput(f"reply is not JSON: {exc}") from None
    if not isinstance(data, dict):
        raise LLMBadOutput("reply is not a JSON object")
    if set(data) != ROOT_KEYS:
        raise LLMBadOutput(f"root keys differ from the schema: missing {sorted(ROOT_KEYS - set(data))}, "
                           f"extra {sorted(set(data) - ROOT_KEYS)}")
    for field in QUANTITY_FIELDS:
        q = data[field]
        if not isinstance(q, dict) or set(q) != QUANTITY_KEYS:
            raise LLMBadOutput(f"{field} must be an object with exactly value, unit, source")
    items = data["unsupported_requests"]
    if not isinstance(items, list) or len(items) > MAX_UNSUPPORTED_ITEMS:
        raise LLMBadOutput("unsupported_requests must be a list of at most 5 items")
    if any(not isinstance(i, str) or len(i) > MAX_UNSUPPORTED_ITEM_LENGTH for i in items):
        raise LLMBadOutput("unsupported_requests items must be strings of at most 120 characters")
    try:
        return Extraction.model_validate(data, strict=True)
    except ValidationError as exc:
        raise LLMBadOutput(f"reply does not validate: {exc.error_count()} error(s)") from None
