"""Shared contracts between Jiban's backend and Ayush's summary module, UI types and QA tooling.

Contract v1.1.0. Frozen after G0: change only through a `contract: vX.Y.Z` PR (MERGE_CONTRACT §1).
Import path for both engineers (MERGE_CONTRACT §4):

    from atomwright.contracts import (RunRecord, ResultRow, AveragingWindow, ResolvedSettings,
        SimulationSettings, ValidationResult, Issue, SummaryResponse, Extraction, RunError, Material)

Every model is re-exported so that `getattr(atomwright.contracts, "<ModelName>")` works for the
`model` names in fixtures/api/index.json (MERGE_CONTRACT §8.5).
"""
from .models import (
    ActiveRun,
    AveragingWindow,
    ConfigResponse,
    ConfigUpdate,
    ErrorBody,
    ErrorEnvelope,
    Extraction,
    HealthResponse,
    Issue,
    Limits,
    Material,
    OllamaHealth,
    ParseRequest,
    ParseResponse,
    PressureUnit,
    ProgressEvent,
    Project,
    ProjectCreate,
    ProjectList,
    ResolvedSettings,
    ResultRow,
    RunAccepted,
    RunError,
    RunList,
    RunRecord,
    RunRequest,
    RunRequestRecord,
    RunStatus,
    SimulationSettings,
    StatedQuantity,
    SummarizeRequest,
    SummaryResponse,
    TempUnit,
    TimeUnit,
    ValidationResult,
    ValueSource,
    Versions,
)
from .telemetry import TelemetryEvent

__all__ = [
    "ActiveRun", "AveragingWindow", "ConfigResponse", "ConfigUpdate", "ErrorBody", "ErrorEnvelope",
    "Extraction", "HealthResponse", "Issue", "Limits", "Material", "OllamaHealth", "ParseRequest",
    "ParseResponse", "PressureUnit", "ProgressEvent", "Project", "ProjectCreate", "ProjectList",
    "ResolvedSettings", "ResultRow", "RunAccepted", "RunError", "RunList", "RunRecord", "RunRequest",
    "RunRequestRecord", "RunStatus", "SimulationSettings", "StatedQuantity", "SummarizeRequest",
    "SummaryResponse", "TelemetryEvent", "TempUnit", "TimeUnit", "ValidationResult", "ValueSource",
    "Versions",
]
