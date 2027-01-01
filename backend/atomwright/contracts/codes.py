"""Error and message catalogue: every code of docs/API_AND_SCHEMA.md §6 with its exact message template.

Contract v1.1.0 (MERGE_CONTRACT §5.1). Frozen after G0: change only through a `contract: vX.Y.Z` PR.
User-facing text is rendered only from these templates (guardrails §5). The templates are stored
exactly as printed in API §6, including the optional fragment `{ (from {orig})}`, so that
backend/tests/contract/test_catalogue.py can compare them with the document character for character.
"""
import re
from typing import Literal, NamedTuple


class CodeSpec(NamedTuple):
    code: str
    message: str | None                           # template as printed in API §6; None only for telemetry-only codes
    http_status: int | None                       # HTTP status (API §6.3); None for field issues and run statuses
    severity: Literal["error", "warning"] | None  # §6.1 = "error", §6.2 = "warning", §6.3 = None
    telemetry_only: bool = False                  # MERGE_CONTRACT §9.3: never returned to clients


# --- §6.1 Validation (field-level, severity "error") ---------------------------------------
MATERIAL_MISSING = "MATERIAL_MISSING"
MATERIAL_UNSUPPORTED = "MATERIAL_UNSUPPORTED"
MATERIAL_MULTIPLE = "MATERIAL_MULTIPLE"
TEMPERATURE_MISSING = "TEMPERATURE_MISSING"
TEMPERATURE_TOO_HIGH = "TEMPERATURE_TOO_HIGH"
TEMPERATURE_TOO_LOW = "TEMPERATURE_TOO_LOW"
ATOMS_MISSING = "ATOMS_MISSING"
ATOMS_TOO_MANY = "ATOMS_TOO_MANY"
ATOMS_TOO_FEW = "ATOMS_TOO_FEW"
ATOMS_NOT_INTEGER = "ATOMS_NOT_INTEGER"
RUN_LENGTH_MISSING = "RUN_LENGTH_MISSING"
RUN_TOO_LONG = "RUN_TOO_LONG"
RUN_TOO_SHORT = "RUN_TOO_SHORT"
PRESSURE_UNSUPPORTED = "PRESSURE_UNSUPPORTED"
UNIT_UNSUPPORTED = "UNIT_UNSUPPORTED"
VALUE_NOT_FINITE = "VALUE_NOT_FINITE"

# --- §6.2 Validation warnings (severity "warning") -----------------------------------------
VALUE_INFERRED = "VALUE_INFERRED"
ATOMS_ADJUSTED = "ATOMS_ADJUSTED"
REQUEST_PARTS_IGNORED = "REQUEST_PARTS_IGNORED"
DENSITY_IMPLAUSIBLE = "DENSITY_IMPLAUSIBLE"
LAMMPS_WARNING = "LAMMPS_WARNING"

# --- §6.3 AI, run and system errors ---------------------------------------------------------
OLLAMA_UNREACHABLE = "OLLAMA_UNREACHABLE"
MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
AI_TIMEOUT = "AI_TIMEOUT"
AI_BAD_OUTPUT = "AI_BAD_OUTPUT"
PROMPT_INVALID = "PROMPT_INVALID"
VALIDATION_FAILED = "VALIDATION_FAILED"
RUN_BUSY = "RUN_BUSY"
PROJECT_LOCKED = "PROJECT_LOCKED"
RUN_NOT_COMPLETED = "RUN_NOT_COMPLETED"
TEMPLATE_GUARD_FAILED = "TEMPLATE_GUARD_FAILED"
LAMMPS_FAILED = "LAMMPS_FAILED"
LAMMPS_EXITED = "LAMMPS_EXITED"
LAMMPS_HUNG = "LAMMPS_HUNG"
RESULTS_PARSE_FAILED = "RESULTS_PARSE_FAILED"
WORKSPACE_UNAVAILABLE = "WORKSPACE_UNAVAILABLE"
PROJECT_NOT_WRITABLE = "PROJECT_NOT_WRITABLE"
PROJECT_NAME_INVALID = "PROJECT_NAME_INVALID"
PATH_OUTSIDE_WORKSPACE = "PATH_OUTSIDE_WORKSPACE"
PROJECT_NOT_FOUND = "PROJECT_NOT_FOUND"
RUN_NOT_FOUND = "RUN_NOT_FOUND"
CONFIG_INVALID = "CONFIG_INVALID"
NOT_FOUND = "NOT_FOUND"

# --- Telemetry-only codes (MERGE_CONTRACT §9.3): never returned to clients or shown in the UI
SUMMARY_FIDELITY_FAILED = "SUMMARY_FIDELITY_FAILED"
SUMMARY_LENGTH_INVALID = "SUMMARY_LENGTH_INVALID"


_E, _W = "error", "warning"

CATALOGUE: dict[str, CodeSpec] = {s.code: s for s in (
    # §6.1
    CodeSpec(MATERIAL_MISSING, 'Material is not specified. Choose copper (Cu) or nickel (Ni).', None, _E),
    CodeSpec(MATERIAL_UNSUPPORTED, 'Unsupported material: "{raw}". Only copper (Cu) and nickel (Ni) crystals are supported.', None, _E),
    CodeSpec(MATERIAL_MULTIPLE, 'Only one material per run is supported (got "{raw}"). Choose copper (Cu) or nickel (Ni).', None, _E),
    CodeSpec(TEMPERATURE_MISSING, 'Temperature is not specified. Enter a value above 0 K and up to 1000 K.', None, _E),
    CodeSpec(TEMPERATURE_TOO_HIGH, 'Temperature {v} K{ (from {orig})} is above the 1000 K limit.', None, _E),
    CodeSpec(TEMPERATURE_TOO_LOW, 'Temperature must be above 0 K (got {v} K{ (from {orig})}).', None, _E),
    CodeSpec(ATOMS_MISSING, 'Number of atoms is not specified. Enter a value from 108 to 5000.', None, _E),
    CodeSpec(ATOMS_TOO_MANY, '{v} atoms is above the 5000-atom limit.', None, _E),
    CodeSpec(ATOMS_TOO_FEW, '{v} atoms is below the 108-atom minimum.', None, _E),
    CodeSpec(ATOMS_NOT_INTEGER, 'Number of atoms must be a whole number (got {raw}).', None, _E),
    CodeSpec(RUN_LENGTH_MISSING, 'Run length is not specified. Enter a value from 1 to 50 ps.', None, _E),
    CodeSpec(RUN_TOO_LONG, 'Run length {v} ps{ (from {orig})} is above the 50 ps limit.', None, _E),
    CodeSpec(RUN_TOO_SHORT, 'Run length {v} ps{ (from {orig})} is below the 1 ps minimum.', None, _E),
    CodeSpec(PRESSURE_UNSUPPORTED, 'Only 1 atm pressure is supported (got {orig}).', None, _E),
    CodeSpec(UNIT_UNSUPPORTED, 'Unrecognised unit "{raw}" for {field}.', None, _E),
    CodeSpec(VALUE_NOT_FINITE, '{Field} must be a finite number.', None, _E),
    # §6.2
    CodeSpec(VALUE_INFERRED, '{Field} was inferred by the AI rather than stated. Please confirm it.', None, _W),
    CodeSpec(ATOMS_ADJUSTED, 'Adjusted {requested} → {actual} atoms ({nx}×{ny}×{nz} FCC unit cells) to fit a crystal lattice.', None, _W),
    CodeSpec(REQUEST_PARTS_IGNORED, 'Not supported and ignored: {items}.', None, _W),
    CodeSpec(DENSITY_IMPLAUSIBLE, 'Density {v} g/cm³ is outside the physically plausible range (7.5–9.5 g/cm³). Check the log.', None, _W),
    CodeSpec(LAMMPS_WARNING, 'LAMMPS warning: {line}', None, _W),
    # §6.3
    CodeSpec(OLLAMA_UNREACHABLE, 'AI assistant is offline (could not reach Ollama at {url}). You can still fill in the form manually.', 503, None),
    CodeSpec(MODEL_NOT_FOUND, 'Model "{model}" is not installed in Ollama. Run: ollama pull {model}', 503, None),
    CodeSpec(AI_TIMEOUT, 'The AI assistant did not respond within {s} s. Try again or fill in the form manually.', 504, None),
    CodeSpec(AI_BAD_OUTPUT, 'The AI response could not be understood. Please fill in or correct the form manually.', 502, None),
    CodeSpec(PROMPT_INVALID, 'Please enter a request between 1 and 2000 characters.', 422, None),
    CodeSpec(VALIDATION_FAILED, 'The simulation settings are not valid. Fix the highlighted fields.', 422, None),
    CodeSpec(RUN_BUSY, 'Another simulation is already running. Stop it or wait for it to finish.', 409, None),
    CodeSpec(PROJECT_LOCKED, 'This project folder is in use by another run or app instance.', 409, None),
    CodeSpec(RUN_NOT_COMPLETED, 'A summary is only available for completed runs.', 409, None),
    CodeSpec(TEMPLATE_GUARD_FAILED, 'Internal safety check failed while preparing the input file. The run was not started.', 500, None),
    CodeSpec(LAMMPS_FAILED, 'LAMMPS failed: {first ERROR line, verbatim}', None, None),
    CodeSpec(LAMMPS_EXITED, 'LAMMPS exited unexpectedly (exit code {code}).', None, None),
    CodeSpec(LAMMPS_HUNG, 'LAMMPS produced no output for 120 s and was stopped.', None, None),
    CodeSpec(RESULTS_PARSE_FAILED, 'The run finished but its results could not be read from log.lammps.', None, None),
    CodeSpec(WORKSPACE_UNAVAILABLE, 'No writable workspace is mounted at /workspace. Start the container with -v <host-folder>:/workspace.', 503, None),
    CodeSpec(PROJECT_NOT_WRITABLE, 'Cannot write to project folder {path}: {os_error}.', 403, None),
    CodeSpec(PROJECT_NAME_INVALID, 'Project names may contain only letters, digits, ".", "_" and "-" (max 64).', 400, None),
    CodeSpec(PATH_OUTSIDE_WORKSPACE, 'That folder is outside the workspace and cannot be used.', 400, None),
    CodeSpec(PROJECT_NOT_FOUND, 'Project "{name}" was not found.', 404, None),
    CodeSpec(RUN_NOT_FOUND, 'Run "{run_id}" was not found.', 404, None),
    CodeSpec(CONFIG_INVALID, 'Invalid setting: {field}.', 422, None),
    CodeSpec(NOT_FOUND, 'Not found.', 404, None),
    # MERGE_CONTRACT §9.3 (telemetry only; no user-facing message)
    CodeSpec(SUMMARY_FIDELITY_FAILED, None, None, None, telemetry_only=True),
    CodeSpec(SUMMARY_LENGTH_INVALID, None, None, None, telemetry_only=True),
)}

TELEMETRY_ONLY_CODES: frozenset[str] = frozenset(c for c, s in CATALOGUE.items() if s.telemetry_only)

# Fixed UI status text, not errors (API §6.3, last paragraph).
STATUS_TEXT_STOPPED = "Stopped by user. No averages are reported for incomplete runs."
STATUS_TEXT_INTERRUPTED = "This run was interrupted (the app stopped while it was running)."

# {Field} (sentence case) / {field} (lower case) display labels (API §6; MERGE_CONTRACT §5.1).
FIELD_LABELS: dict[str, tuple[str, str]] = {
    "material": ("Material", "material"),
    "temperature": ("Temperature", "temperature"),
    "atoms": ("Number of atoms", "number of atoms"),
    "run_length": ("Run length", "run length"),
    "pressure": ("Pressure", "pressure"),
}

# The optional " (from {orig})" fragment exactly as API §6 prints it inside a template.
OPTIONAL_FROM_FRAGMENT = "{ (from {orig})}"

# Placeholders whose printed name is not a Python identifier: printed name -> render() keyword.
PLACEHOLDER_KEYWORDS: dict[str, str] = {"first ERROR line, verbatim": "line"}

_TOKEN = re.compile(r"\{ \(from \{orig\}\)\}|\{([^{}]+)\}")


def labels(field: str) -> dict[str, str]:
    """Keyword arguments for the {Field}/{field} placeholders: render(code, **labels("atoms"), ...).
    Not for CONFIG_INVALID, whose {field} is the ConfigUpdate field name (API §6.3)."""
    sentence, lower = FIELD_LABELS[field]
    return {"Field": sentence, "field": lower}


def render(code: str, **kw: object) -> str:
    """Render the exact user-facing message for `code`.

    - Placeholders are filled from keyword arguments; a missing one raises KeyError.
    - The optional fragment " (from {orig})" is included only when `orig` is given and not None,
      i.e. only when a unit conversion happened (API §6).
    - LAMMPS_FAILED's `{first ERROR line, verbatim}` is filled from the keyword `line`.
    - Telemetry-only codes have no message and raise ValueError.
    """
    spec = CATALOGUE[code]
    if spec.message is None:
        raise ValueError(f"{code} is telemetry-only and has no user-facing message")

    def fill(m: re.Match[str]) -> str:
        if m.group(1) is None:  # the optional " (from {orig})" fragment
            orig = kw.get("orig")
            return "" if orig is None else f" (from {orig})"
        key = PLACEHOLDER_KEYWORDS.get(m.group(1), m.group(1))
        if key not in kw:
            raise KeyError(f"render({code}): missing placeholder {key!r}")
        return str(kw[key])

    return _TOKEN.sub(fill, spec.message)
