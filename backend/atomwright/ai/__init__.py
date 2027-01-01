"""AI layer: Ollama transport, extraction schema and parsing, prompts and retry policy, normalisation,
the parse pipeline and the health probe.

Seams (MERGE_CONTRACT §5.2, stable at G1): normalize_extraction(), extraction_json_schema().
"""
from .extract import run_extraction
from .health import probe
from .normalize import normalize_extraction
from .ollama import OllamaClient
from .parsing import parse_extraction, strip_think
from .pipeline import check_model_ready, emit_validate_completed, error_for, parse_prompt
from .prompts import PROMPT_VERSION, STRICT_SYSTEM_PROMPT, SYSTEM_PROMPT
from .schema import extraction_json_schema

__all__ = ["PROMPT_VERSION", "STRICT_SYSTEM_PROMPT", "SYSTEM_PROMPT", "OllamaClient", "check_model_ready",
           "emit_validate_completed", "error_for", "extraction_json_schema", "normalize_extraction",
           "parse_extraction", "parse_prompt", "probe", "run_extraction", "strip_think"]
