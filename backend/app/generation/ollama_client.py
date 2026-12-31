"""Local-first zero-dependency HTTP client for an Ollama server."""

import ipaddress
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3:latest"
DEFAULT_TIMEOUT_SECONDS = 120.0
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_LOOPBACK_HOSTNAMES = frozenset({"localhost"})


class OllamaError(Exception):
    """Raised when the Ollama endpoint is disallowed, unreachable, or returns invalid output."""


@dataclass(frozen=True)
class OllamaResponse:
    """Structured response metadata from Ollama's `/api/chat` endpoint."""

    text: str
    model: str
    total_duration_ms: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    done: bool = True
    done_reason: str | None = None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects so document excerpts can never be redirected off-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise OllamaError(
            f"Blocked HTTP redirect ({code}) from Ollama endpoint to prevent unintended data exposure."
        )


def _is_loopback_host(hostname: str) -> bool:
    """Return True only for genuine loopback hostnames or loopback IP addresses."""
    lowered = hostname.lower().rstrip(".")
    if lowered in _LOOPBACK_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def validate_ollama_base_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Validate and normalize an Ollama base URL with local-only enforcement by default."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")
    raw = base_url.strip()
    if any(ch.isspace() for ch in raw):
        raise OllamaError("Invalid Ollama base URL: whitespace is not allowed.")

    try:
        parsed = urllib.parse.urlparse(raw)
        port = parsed.port
    except ValueError as error:
        raise OllamaError(f"Invalid Ollama base URL: {error}") from error
    if port is not None and not (1 <= port <= 65535):
        raise OllamaError(f"Invalid Ollama URL port {port}.")
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise OllamaError(
            f"Unsupported Ollama URL scheme '{parsed.scheme or '(none)'}'. Use http or https."
        )
    if not parsed.hostname:
        raise OllamaError("Invalid Ollama base URL: missing hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise OllamaError("Ollama base URL must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise OllamaError("Ollama base URL must not contain query parameters or fragments.")
    if not allow_remote and not _is_loopback_host(parsed.hostname):
        raise OllamaError(
            f"Refusing non-loopback Ollama endpoint host '{parsed.hostname}' in local-only mode. "
            "Use http://127.0.0.1:11434 or explicitly opt in with allow_remote=True / --allow-remote."
        )

    return raw.rstrip("/")


class OllamaClient:
    """Thin client calling local Ollama REST endpoints via Python stdlib.

    Local-only by default: blocks non-loopback hosts, HTTP redirects, and
    external HTTP proxies unless `allow_remote=True` is explicitly opted into.
    """

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        num_gpu: int | None = None,
        allow_remote: bool | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if num_gpu is not None and num_gpu < 0:
            raise ValueError("num_gpu must be >= 0.")

        resolved_allow_remote = (
            os.environ.get("OLLAMA_ALLOW_REMOTE", "").strip() == "1"
            if allow_remote is None
            else allow_remote
        )
        resolved_url = (
            base_url
            if base_url is not None
            else os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        )

        self.model = model.strip()
        self.allow_remote = resolved_allow_remote
        self.base_url = validate_ollama_base_url(
            resolved_url, allow_remote=self.allow_remote
        )
        self.timeout_seconds = timeout_seconds
        self.num_gpu = num_gpu

    def _open(self, req: urllib.request.Request, *, timeout: float | None = None):
        """Open a request with redirects blocked and proxies bypassed in local-only mode."""
        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if not self.allow_remote:
            handlers.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        return opener.open(req, timeout=self.timeout_seconds if timeout is None else timeout)

    def list_models(self) -> list[str]:
        """Return model names currently available in the Ollama server."""
        url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._open(req) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except OllamaError:
            raise
        except UnicodeDecodeError as error:
            raise OllamaError(f"Ollama returned invalid UTF-8 from /api/tags: {error}") from error
        except urllib.error.HTTPError as error:
            raise OllamaError(
                f"Ollama HTTP {error.code} while listing models at {self.base_url}."
            ) from error
        except urllib.error.URLError as error:
            raise OllamaError(
                f"Cannot reach Ollama server at {self.base_url}: {error.reason}."
            ) from error
        except TimeoutError as error:
            raise OllamaError(
                f"Ollama /api/tags request timed out after {self.timeout_seconds}s."
            ) from error
        except json.JSONDecodeError as error:
            raise OllamaError(f"Ollama returned invalid JSON from /api/tags: {error}") from error

        if not isinstance(payload, dict):
            raise OllamaError("Unexpected /api/tags response format from Ollama.")
        models = payload.get("models")
        if not isinstance(models, list):
            raise OllamaError("Unexpected /api/tags response format from Ollama.")
        return [
            str(entry["name"])
            for entry in models
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        ]

    def is_available(self) -> bool:
        """Return True if the configured Ollama server responds to /api/tags."""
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
        timeout_seconds: float | None = None,
    ) -> OllamaResponse:
        """Send a non-streaming chat request to Ollama `/api/chat`."""
        if not messages:
            raise ValueError("messages must not be empty.")
        if temperature < 0.0:
            raise ValueError("temperature must be >= 0.0.")
        if num_predict < 1:
            raise ValueError("num_predict must be >= 1.")
        effective_timeout = (
            float(timeout_seconds) if timeout_seconds is not None else self.timeout_seconds
        )
        if effective_timeout <= 0:
            raise OllamaError("Ollama request deadline expired (timeout <= 0).")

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
            open_cm = (
                self._open(req, timeout=effective_timeout)
                if timeout_seconds is not None
                else self._open(req)
            )
            with open_cm as resp:
                raw_bytes = resp.read()
        except OllamaError:
            raise
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise OllamaError(
                    f"Ollama model '{self.model}' is not installed (HTTP 404). "
                    f"Pull it locally with: ollama pull {self.model}"
                ) from error
            raise OllamaError(
                f"Ollama HTTP {error.code} for model '{self.model}': {error.reason}."
            ) from error
        except urllib.error.URLError as error:
            raise OllamaError(
                f"Cannot reach Ollama server at {self.base_url}: {error.reason}. "
                "Start Ollama locally and retry."
            ) from error
        except TimeoutError as error:
            raise OllamaError(
                f"Ollama request timed out after {self.timeout_seconds}s for model '{self.model}'."
            ) from error
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except UnicodeDecodeError as error:
            raise OllamaError(f"Ollama returned invalid UTF-8 in response: {error}") from error
        except json.JSONDecodeError as error:
            raise OllamaError(f"Ollama returned invalid JSON: {error}") from error

        if not isinstance(payload, dict):
            raise OllamaError("Ollama returned a non-object JSON payload.")
        if payload.get("error"):
            raise OllamaError(f"Ollama returned an error for model '{self.model}'.")

        message = payload.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise OllamaError("Ollama response is missing message.content text.")

        prompt_count = payload.get("prompt_eval_count")
        eval_count = payload.get("eval_count")
        done = payload.get("done", True)
        if not isinstance(done, bool):
            raise OllamaError("Ollama returned malformed 'done' completion metadata.")
        done_reason = payload.get("done_reason")
        return OllamaResponse(
            text=content.strip(),
            model=str(payload.get("model", self.model)),
            total_duration_ms=elapsed_ms,
            prompt_eval_count=int(prompt_count) if isinstance(prompt_count, int) else None,
            eval_count=int(eval_count) if isinstance(eval_count, int) else None,
            done=done,
            done_reason=str(done_reason) if isinstance(done_reason, str) else None,
        )
