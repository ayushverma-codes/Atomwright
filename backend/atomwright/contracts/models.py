"""Normative API models, copied verbatim from docs/API_AND_SCHEMA.md §4.1–§4.6 (contract v1.1.0).

Frozen after G0: change only through a `contract: vX.Y.Z` PR (MERGE_CONTRACT §1).
Do not add validators, fields or model_config here. The only model_config is the
extra="forbid" that API §4.2 puts on StatedQuantity and Extraction.
"""

# --- §4.1 Shared types ------------------------------------------------------
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Material      = Literal["Cu", "Ni"]
RunStatus     = Literal["running", "completed", "failed", "stopped", "interrupted"]
ValueSource   = Literal["explicit", "inferred", "absent"]
TempUnit      = Literal["K", "C", "F"]
TimeUnit      = Literal["fs", "ps", "ns"]
PressureUnit  = Literal["atm", "bar", "Pa", "kPa", "MPa", "GPa"]

class Issue(BaseModel):
    code: str                       # from the catalogue in §6
    field: str | None = None        # "material" | "temperature" | "atoms" | "run_length" | "pressure" | None
    message: str                    # exact user-facing text (§6)
    severity: Literal["error", "warning"]
    value: str | None = None        # offending value as displayed
    limit: str | None = None        # e.g. "1000 K"


# --- §4.2 AI extraction (model output; untrusted) ---------------------------
class StatedQuantity(BaseModel):
    model_config = ConfigDict(extra="forbid")   # off-schema keys fail validation
    value: float | None = None      # number exactly as stated; NO conversion by the model
    unit: str | None = None         # unit exactly as stated ("K", "°C", "celsius", "ns", ...)
    source: ValueSource = "absent"

class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")   # off-schema keys fail validation
    material_requested: str | None = Field(None, max_length=80)
                                    # verbatim, e.g. "copper", "aluminium", "copper and nickel"
    material_source: ValueSource = "absent"
    temperature: StatedQuantity = StatedQuantity()
    atoms: StatedQuantity = StatedQuantity()       # unit ignored
    run_length: StatedQuantity = StatedQuantity()
    pressure: StatedQuantity = StatedQuantity()    # normally "absent"
    unsupported_requests: list[str] = Field(default_factory=list, max_length=5)
                                    # each item ≤ 120 chars; displayed as a warning only


# --- §4.3 Form, validation and resolved settings ----------------------------
class SimulationSettings(BaseModel):
    """What the editable form submits. Raw, user-editable, never trusted."""
    material: str | None = None                 # "Cu" | "Ni" | free text carried over from AI
    temperature: float | None = None
    temperature_unit: TempUnit = "K"
    atoms: float | None = None                  # float so that 500.5 can be refused explicitly
    run_length: float | None = None
    run_length_unit: TimeUnit = "ps"
    pressure: float | None = None               # None => 1 atm
    pressure_unit: PressureUnit = "atm"
    sources: dict[str, ValueSource] = {}        # carried from extraction, for "inferred" warnings

class ResolvedSettings(BaseModel):
    """Output of validation. The ONLY input to the template renderer."""
    material: Material
    potential_file: Literal["Cu_u3.eam", "Ni_u3.eam"]
    lattice: Literal["fcc"] = "fcc"
    lattice_constant_A: float                   # 3.615 (Cu) | 3.52 (Ni)
    temperature_K: float                        # 0 < T <= 1000
    pressure_bar: float = 1.01325               # 1 atm
    atoms_requested: int                        # 108..5000
    atoms_actual: int                           # 4*nx*ny*nz <= 5000
    cells: tuple[int, int, int]                 # (nx, ny, nz)
    run_length_ps: float                        # 1..50
    timestep_ps: float = 0.001
    total_steps: int
    thermo_every: int = 50
    ensemble: Literal["npt"] = "npt"
    t_damp_ps: float = 0.1
    p_damp_ps: float = 1.0
    seed: int = 4928459
    template_version: str                       # e.g. "md-npt-v1"

class ValidationResult(BaseModel):
    ok: bool
    errors: list[Issue]                         # severity == "error"; ok is False if non-empty
    warnings: list[Issue]                       # VALUE_INFERRED, ATOMS_ADJUSTED, REQUEST_PARTS_IGNORED
    resolved: ResolvedSettings | None           # present only when ok
    preview: dict | None                        # {"atoms": "Requested 500 → actual 500 atoms (5×5×5 FCC unit cells)", "steps": 20000, "est_runtime_s": 15}
                                                # est_runtime_s = round(atoms_actual * total_steps * 1.5e-6), display-only heuristic


# --- §4.4 Parse -------------------------------------------------------------
class ParseRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)

class ParseResponse(BaseModel):
    extraction: Extraction                      # raw (already schema-validated) model output, for transparency
    prefill: SimulationSettings                 # normalised by Python (units mapped, material alias mapped if supported)
    validation: ValidationResult                # advisory; the run re-validates
    model: str
    latency_ms: int


# --- §4.5 Runs, results, summary --------------------------------------------
class RunRequest(BaseModel):
    settings: SimulationSettings
    prompt: str | None = None                   # stored in request.json for audit only
    extraction: Extraction | None = None        # stored in request.json for audit only

class RunAccepted(BaseModel):
    run_id: str
    project: str
    status: Literal["running"]
    stream_url: str
    folder: str                                 # host-relative display path, e.g. "my-study/runs/<run_id>"

class ProgressEvent(BaseModel):
    run_id: str
    step: int
    total_steps: int
    sim_time_ps: float
    percent: float
    elapsed_s: float
    eta_s: float | None
    temperature_K: float                        # live readout only, not a result
    pe_per_atom_eV: float
    density_g_cm3: float

class ResultRow(BaseModel):
    quantity: Literal["temperature", "pe_per_atom", "density"]
    label: str                                  # "Temperature" | "Potential energy per atom" | "Density"
    unit: str                                   # "K" | "eV/atom" | "g/cm³"
    mean: float
    std: float                                  # sample std dev (ddof = 1)
    n_samples: int
    display_mean: str                           # T: 1 dp, PE: 4 dp, density: 3 dp
    display_std: str                            # the UI shows display_* verbatim and never re-formats mean/std

class AveragingWindow(BaseModel):
    rule: Literal["second_half"] = "second_half"   # samples with time >= total_time/2
    from_step: int
    to_step: int
    from_ps: float
    to_ps: float
    n_samples: int
    display: str                                # backend-formatted with fmt_v, e.g. "second half (10–20 ps), 201 samples";
                                                # identical to SummaryResponse.facts["averaging"]; the UI shows it verbatim

class RunError(BaseModel):
    code: str                                   # LAMMPS_FAILED | LAMMPS_EXITED | LAMMPS_HUNG | RESULTS_PARSE_FAILED | ...
    message: str
    lammps_error_lines: list[str] = []          # verbatim "ERROR ..." lines
    exit_code: int | None = None
    log_tail: list[str] = []                    # last 20 lines

class Versions(BaseModel):
    app: str
    lammps: str
    template: str
    python: str

class RunRecord(BaseModel):                     # == results.json
    schema_version: Literal[1] = 1
    run_id: str
    project: str
    status: RunStatus
    created_at: str
    started_at: str | None
    finished_at: str | None
    wall_seconds: float | None
    settings: ResolvedSettings
    versions: Versions
    last_progress: ProgressEvent | None
    averaging_window: AveragingWindow | None    # completed only
    results: list[ResultRow] | None             # completed only; None for failed/stopped/interrupted
    warnings: list[Issue]
    error: RunError | None
    stop_reason: Literal["user", "shutdown", "watchdog"] | None
    files: dict[str, str]                       # {"input": "input.lammps", "log": "log.lammps", ...}

class RunRequestRecord(BaseModel):              # == request.json (written once, before launch)
    schema_version: Literal[1] = 1
    run_id: str
    project: str
    created_at: str
    prompt: str | None                          # from RunRequest (audit only)
    extraction: Extraction | None               # from RunRequest (audit only)
    model: str | None                           # Ollama model configured when the run was accepted
    ollama_url: str | None                      # Ollama URL configured when the run was accepted
    submitted_settings: SimulationSettings      # RunRequest.settings as received
    resolved_settings: ResolvedSettings         # the only input to the template (includes seed)
    template_version: str                       # e.g. "md-npt-v1"
    template_sha256: str                        # SHA-256 of the template source file
    input_sha256: str                           # SHA-256 of the rendered input.lammps
    versions: Versions

class SummarizeRequest(BaseModel):
    regenerate: bool = False

class SummaryResponse(BaseModel):
    text: str                                   # 80–150 words, plain English
    source: Literal["ai", "deterministic"]
    model: str | None
    fidelity_check: Literal["passed", "failed_fallback", "skipped_offline"]
    facts: dict[str, str]                       # exact strings the model was given


# --- §4.6 System, config and envelope ---------------------------------------
class OllamaHealth(BaseModel):
    status: Literal["online", "offline", "model_missing"]
    url: str
    model: str
    latency_ms: int | None
    detail: str | None                          # user-facing reason when not online

class HealthResponse(BaseModel):
    app: Literal["ok"]
    version: str
    workspace: dict                             # {"mounted": bool, "writable": bool, "path": "/workspace"}
    lammps: dict                                # {"ok": bool, "version": str, "eam": bool, "potentials": ["Cu_u3.eam","Ni_u3.eam"]}
    ollama: OllamaHealth
    active_run: str | None

class Limits(BaseModel):
    materials: list[Material] = ["Cu", "Ni"]
    temperature_K: dict = {"min_exclusive": 0, "max_inclusive": 1000}
    atoms: dict = {"min": 108, "max": 5000}
    run_length_ps: dict = {"min": 1, "max": 50}
    pressure_atm: float = 1.0

class ConfigResponse(BaseModel):
    ollama_url: str                             # default "http://127.0.0.1:11434"
    ollama_model: str                           # default "qwen3:4b-instruct"
    limits: Limits
    units: dict                                 # {"temperature": ["K","C","F"], "run_length": ["fs","ps","ns"], ...}

class ConfigUpdate(BaseModel):
    ollama_url: str | None = Field(None, pattern=r"^https?://[^\s/]+(:\d+)?/?$")
    ollama_model: str | None = Field(None, pattern=r"^[A-Za-z0-9._:/-]{1,100}$")

class ProjectCreate(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    # A parse failure here is returned as 400 PROJECT_NAME_INVALID (not FastAPI's default 422).
    # "." and ".." (and names resolving outside /workspace) are rejected with 400 PATH_OUTSIDE_WORKSPACE.

class Project(BaseModel):
    name: str
    path: str                                   # container path
    created: bool                               # False if it already existed (select)
    run_count: int

class ProjectList(BaseModel):
    projects: list[Project]

class RunList(BaseModel):
    runs: list[RunRecord]                       # newest first

class ActiveRun(BaseModel):
    run: RunRecord | None                       # None when idle

class ErrorEnvelope(BaseModel):
    error: "ErrorBody"

class ErrorBody(BaseModel):
    code: str
    message: str                                # exact text from §6
    details: dict | None = None                 # e.g. ValidationResult for VALIDATION_FAILED


# ErrorEnvelope refers to ErrorBody before it is defined (API §4.6).
ErrorEnvelope.model_rebuild()
