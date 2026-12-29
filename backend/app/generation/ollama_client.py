"""Minimal zero-dependency HTTP client for a local Ollama server."""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3:latest"
DEFAULT_TIMEOUT_SECONDS = 120.0


class OllamaError(Exception):
    """Raised when the local Ollama server is unreachable or returns invalid output."""


@dataclass(frozen=True)
class OllamaResponse:
    """Structured response metadata from Ollama's `/api/chat` endpoint."""

    text: str
    model: str
    total_duration_ms: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class OllamaClient:
    """Thin client calling local Ollama REST endpoints via Python stdlib."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        num_gpu: int | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if num_gpu is not None and num_gpu < 0:
            raise ValueError("num_gpu must be >= 0.")

        resolved_url = (
            base_url
            if base_url is not None
            else os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        )
        if not resolved_url or not resolved_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        self.model = model.strip()
        self.base_url = resolved_url.strip().rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.num_gpu = num_gpu

    def list_models(self) -> list[str]:
        """Return model names currently available in the local Ollama server."""
        url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise OllamaError(
                f"Cannot reach local Ollama server at {self.base_url}: {error}. "
                "Start Ollama locally and retry."
            ) from error
        except json.JSONDecodeError as error:
            raise OllamaError(f"Ollama returned invalid JSON from /api/tags: {error}") from error

        models = payload.get("models")
        if not isinstance(models, list):
            raise OllamaError("Unexpected /api/tags response format from Ollama.")
        return [
            str(entry["name"])
            for entry in models
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        ]

    def is_available(self) -> bool:
        """Return True if the local Ollama server responds to /api/tags."""
        try:
            self.list_models()
            return True
        except OllamaError:
            return False

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        num_predict: int = 512,
    ) -> OllamaResponse:
        """Send a non-streaming chat request to local Ollama `/api/chat`."""
        if not messages:
            raise ValueError("messages must not be empty.")
        if temperature < 0.0:
            raise ValueError("temperature must be >= 0.0.")
        if num_predict < 1:
            raise ValueError("num_predict must be >= 1.")

        options: dict[str, int | float] = {
            "temperature": temperature,
            "num_predict": num_predict,
        }
        if self.num_gpu is not None:
            options["num_gpu"] = self.num_gpu

        url = f"{self.base_url}/api/chat"
        body = json.dumps(
            {
                "model": self.model,
                "messages": list(messages),
                "stream": False,
                "options": options,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            raise OllamaError(
                f"Ollama HTTP {error.code} for model '{self.model}': {detail or error.reason}"
            ) from error
        except urllib.error.URLError as error:
            raise OllamaError(
                f"Cannot reach local Ollama server at {self.base_url}: {error}. "
                "Start Ollama locally and retry."
            ) from error
        except TimeoutError as error:
            raise OllamaError(
                f"Ollama request timed out after {self.timeout_seconds}s for model '{self.model}'."
            ) from error
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except json.JSONDecodeError as error:
            raise OllamaError(f"Ollama returned invalid JSON: {error}") from error

        if not isinstance(payload, dict):
            raise OllamaError("Ollama returned a non-object JSON payload.")
        if "error" in payload and payload["error"]:
            raise OllamaError(f"Ollama error: {payload['error']}")

        message = payload.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise OllamaError("Ollama response is missing message.content text.")

        prompt_count = payload.get("prompt_eval_count")
        eval_count = payload.get("eval_count")
        return OllamaResponse(
            text=content.strip(),
            model=str(payload.get("model", self.model)),
            total_duration_ms=elapsed_ms,
            prompt_eval_count=int(prompt_count) if isinstance(prompt_count, int) else None,
            eval_count=int(eval_count) if isinstance(eval_count, int) else None,
        )

