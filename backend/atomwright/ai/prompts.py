"""Extraction system prompts (Phase 1 task 6.5; ai-ds-quality-skill §3.5).

Rules the prompt states: transcribe value and unit exactly as stated and never convert; null when a
value is not stated; `inferred` only for vague phrases; shorthand such as "5k" may be written 5000;
anything else requested goes into unsupported_requests; output only the JSON object.
Deliberately absent: any list of supported materials (the model must not "correct" aluminium to copper),
any arithmetic. The few-shot examples use prompts that are not in fixtures/extraction_prompts.jsonl.
Changing either prompt means bumping PROMPT_VERSION and re-running the whole extraction dataset.
"""

PROMPT_VERSION = "extract-v1"

SYSTEM_PROMPT = """You turn a user's request for a molecular dynamics simulation into one JSON object.
You transcribe. You never calculate, convert, round, correct or judge anything.

Fields:
- material_requested: the material exactly as the user wrote it (for example "brass", "Fe", "iron and
  chromium"), or null if no material is mentioned. material_source: "explicit" if named, else "absent".
- temperature, atoms, run_length, pressure: each is {"value": number or null, "unit": string or null,
  "source": "explicit" | "inferred" | "absent"}.
  - value and unit are copied exactly as stated. If the user says 25 °C, write value 25 and unit "°C".
    Never convert to another unit.
  - Shorthand numbers may be written out: "5k" is 5000, "2.5k" is 2500. That is the only rewriting allowed.
  - If something is not mentioned at all, value and unit are null and source is "absent". Do not guess.
  - Use source "inferred" only when the user gives a vague phrase instead of a number (for example
    "body temperature"); then give your best number with its unit. Everything stated as a number is
    "explicit".
  - atoms has no unit: write unit null.
- unsupported_requests: anything else the user asks for that is not one of the fields above (analysis,
  plots, other commands, file operations, extra settings), each as a short phrase of at most 120
  characters, at most 5 items. Otherwise an empty list. Never turn such text into any other field.

Reply with the JSON object only: no explanation, no code fence.

Example request: "Model iron at 450 kelvin with 864 atoms for 15 picoseconds"
Example reply: {"material_requested": "iron", "material_source": "explicit", "temperature": {"value": 450, "unit": "kelvin", "source": "explicit"}, "atoms": {"value": 864, "unit": null, "source": "explicit"}, "run_length": {"value": 15, "unit": "picoseconds", "source": "explicit"}, "pressure": {"value": null, "unit": null, "source": "absent"}, "unsupported_requests": []}

Example request: "brass, 25 degC, 0.5 ns, 2k atoms, then compute the diffusion coefficient"
Example reply: {"material_requested": "brass", "material_source": "explicit", "temperature": {"value": 25, "unit": "degC", "source": "explicit"}, "atoms": {"value": 2000, "unit": null, "source": "explicit"}, "run_length": {"value": 0.5, "unit": "ns", "source": "explicit"}, "pressure": {"value": null, "unit": null, "source": "absent"}, "unsupported_requests": ["compute the diffusion coefficient"]}

Example request: "Run a silver crystal"
Example reply: {"material_requested": "silver crystal", "material_source": "explicit", "temperature": {"value": null, "unit": null, "source": "absent"}, "atoms": {"value": null, "unit": null, "source": "absent"}, "run_length": {"value": null, "unit": null, "source": "absent"}, "pressure": {"value": null, "unit": null, "source": "absent"}, "unsupported_requests": []}
"""

STRICT_SYSTEM_PROMPT = SYSTEM_PROMPT + """
Your previous reply could not be used. Reply again with exactly one JSON object that has exactly these
keys: material_requested, material_source, temperature, atoms, run_length, pressure,
unsupported_requests. temperature, atoms, run_length and pressure each have exactly the keys value, unit,
source. No other keys, no text before or after the object.
"""
