"""Ollama transport (Phase 1 task 6.3). Implements the LLMTextClient protocol (MERGE_CONTRACT §5.1).

One non-streaming `POST {url}/api/chat` per call with the §4 options (`stream: false`,
`options.temperature: 0`, `options.seed: 42`, `keep_alive: "10m"`). Never retries: retry policy belongs
to the caller (ai/extract.py for extraction, atomwright.summary for summaries).

Error mapping: connection refused / DNS / reset / bad URL → LLMUnavailable; HTTP 404 whose error says
"not found" → LLMModelMissing; any httpx timeout → LLMTimeout; any other non-2xx, a body that is not the
Ollama reply shape, or empty text after strip_think → LLMBadOutput.
"""
import httpx

from atomwright.contracts.llm import LLMBadOutput, LLMModelMissing, LLMTimeout, LLMUnavailable

from .parsing import strip_think
from .schema import extraction_json_schema

OLLAMA_OPTIONS = {"temperature": 0, "seed": 42}
KEEP_ALIVE = "10m"


class OllamaClient:
    def __init__(self, url: str, model: str, *, transport: httpx.BaseTransport | None = None):
        self._url = url.rstrip("/")
        self._model = model
        self._transport = transport  # tests only (httpx.MockTransport)

    @property
    def model(self) -> str:
        return self._model

    @property
    def url(self) -> str:
        return self._url

    def generate_text(self, *, system: str, prompt: str, timeout_s: float) -> str:
        """Free-text completion (summaries). No `format`."""
        return self._chat(system=system, prompt=prompt, timeout_s=timeout_s, fmt=None)

    def extract(self, *, system: str, prompt: str, timeout_s: float) -> str:
        """Schema-constrained completion: `format` = extraction_json_schema()."""
        return self._chat(system=system, prompt=prompt, timeout_s=timeout_s, fmt=extraction_json_schema())

    def _chat(self, *, system: str, prompt: str, timeout_s: float, fmt: dict | None) -> str:
        body: dict = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": dict(OLLAMA_OPTIONS),
            "keep_alive": KEEP_ALIVE,
        }
        if fmt is not None:
            body["format"] = fmt
        try:
            with httpx.Client(transport=self._transport, timeout=timeout_s) as client:
                response = client.post(f"{self._url}/api/chat", json=body)
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"no complete reply within {timeout_s} s ({type(exc).__name__})") from None
        except (httpx.TransportError, httpx.InvalidURL) as exc:
            raise LLMUnavailable(f"cannot reach {self._url}: {type(exc).__name__}: {exc}") from None

        if response.status_code == 404 and "not found" in _error_text(response).lower():
            raise LLMModelMissing(f'model "{self._model}" is not installed')
        if not response.is_success:
            raise LLMBadOutput(f"HTTP {response.status_code}: {_error_text(response)[:200]}")
        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError):
            raise LLMBadOutput("reply is not an Ollama chat response") from None
        if not isinstance(content, str):
            raise LLMBadOutput("reply content is not text")
        text = strip_think(content)
        if not text:
            raise LLMBadOutput("empty reply")
        return text


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text
    return str(data.get("error", "")) if isinstance(data, dict) else response.text
