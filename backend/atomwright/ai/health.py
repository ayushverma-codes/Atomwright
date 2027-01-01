"""Ollama health probe (Phase 1 task 6.4): GET {url}/api/tags with a 2 s timeout → OllamaHealth.

- offline:        the server cannot be reached or does not answer /api/tags properly;
- model_missing:  the server answers but the configured model is not listed;
- online:         the model is listed. Names without a tag compare as `<name>:latest`.
`detail` is the exact API §6.3 message when not online. Emits `ai.health/health.probe`: failures at
`warning` with the code; success at `debug` (the UI polls health, so successes would flood `info`).
"""
import time

import httpx

from atomwright import telemetry
from atomwright.contracts import codes
from atomwright.contracts.models import OllamaHealth

DEFAULT_TIMEOUT_S = 2.0


def normalise_model_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def probe(url: str, model: str, timeout_s: float = DEFAULT_TIMEOUT_S, *,
          transport: httpx.BaseTransport | None = None) -> OllamaHealth:
    base = url.rstrip("/")
    start = time.monotonic()
    names: list[str] | None = None
    reason = None
    try:
        with httpx.Client(transport=transport, timeout=timeout_s) as client:
            response = client.get(f"{base}/api/tags")
        if response.is_success:
            models = response.json().get("models", [])
            names = [str(m.get("name") or m.get("model") or "") for m in models if isinstance(m, dict)]
        else:
            reason = f"HTTP {response.status_code}"
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, AttributeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    latency_ms = round((time.monotonic() - start) * 1000)

    if names is None:
        health = OllamaHealth(status="offline", url=url, model=model, latency_ms=None,
                              detail=codes.render(codes.OLLAMA_UNREACHABLE, url=url))
        code, level = codes.OLLAMA_UNREACHABLE, "warning"
    elif normalise_model_name(model) in {normalise_model_name(n) for n in names}:
        health = OllamaHealth(status="online", url=url, model=model, latency_ms=latency_ms, detail=None)
        code, level = None, "debug"
    else:
        health = OllamaHealth(status="model_missing", url=url, model=model, latency_ms=latency_ms,
                              detail=codes.render(codes.MODEL_NOT_FOUND, model=model))
        code, level = codes.MODEL_NOT_FOUND, "warning"
    data = {"status": health.status, "url": url, "model": model}
    if reason:
        data["reason"] = reason[:300]
    telemetry.emit("ai.health", "health.probe", level=level, code=code, duration_ms=latency_ms, data=data)
    return health
