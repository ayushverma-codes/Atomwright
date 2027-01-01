"""LLM transport seam shared by Jiban's AI layer and Ayush's summary module.

Copied from MERGE_CONTRACT.md §5.1 (contract v1.1.0). Frozen after G0.
"""
from typing import Protocol, runtime_checkable


class LLMError(Exception):
    """Base class for model-transport failures. `code` is an API_AND_SCHEMA §6.3 code."""
    code: str = "AI_BAD_OUTPUT"


class LLMUnavailable(LLMError):  code = "OLLAMA_UNREACHABLE"   # connection refused / DNS / reset
class LLMModelMissing(LLMError): code = "MODEL_NOT_FOUND"      # Ollama says the model is not installed
class LLMTimeout(LLMError):      code = "AI_TIMEOUT"           # no complete reply within timeout_s
class LLMBadOutput(LLMError):    code = "AI_BAD_OUTPUT"        # non-2xx other than the above, or empty text


@runtime_checkable
class LLMTextClient(Protocol):
    @property
    def model(self) -> str: ...
    def generate_text(self, *, system: str, prompt: str, timeout_s: float) -> str:
        """One non-streaming chat completion with the §4 Ollama options.
        Returns the reply with every <think>...</think> block removed and whitespace stripped.
        Raises only LLMError subclasses. Never retries internally: retry policy belongs to the caller."""
        ...
