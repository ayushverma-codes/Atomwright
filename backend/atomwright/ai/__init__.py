"""AI layer: Ollama transport, extraction schema and parsing, normalisation, health probe.

Seams (MERGE_CONTRACT §5.2, stable at G1): normalize_extraction(), extraction_json_schema().
"""
from .health import probe
from .normalize import normalize_extraction
from .ollama import OllamaClient
from .parsing import parse_extraction, strip_think
from .schema import extraction_json_schema

__all__ = ["OllamaClient", "extraction_json_schema", "normalize_extraction", "parse_extraction", "probe",
           "strip_think"]
