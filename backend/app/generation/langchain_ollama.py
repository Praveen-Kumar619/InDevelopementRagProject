"""LangChain BaseChatModel adapter wrapping the hardened local-only OllamaClient."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict

from app.generation.ollama_client import OllamaClient, OllamaError

T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _messages_to_ollama_dicts(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    converted: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            role = "system"
        elif isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            role = "user"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        converted.append({"role": role, "content": content})
    return converted


class LocalOllamaChatModel(BaseChatModel):
    """Genuine LangChain `BaseChatModel` preserving OllamaClient's local-only guards.

    Enforces loopback-only endpoints by default, disables HTTP redirects and proxies,
    preserves timeout and truncation metadata, and never falls back to a remote API.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Any  # OllamaClient or test fake satisfying `.model` and `.chat(...)`
    temperature: float = 0.0
    num_predict: int = 512

    @property
    def _llm_type(self) -> str:
        return "local-ollama-hardened"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model": getattr(self.client, "model", "unknown"),
            "temperature": self.temperature,
            "num_predict": self.num_predict,
        }

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        ollama_msgs = _messages_to_ollama_dicts(messages)
        temp = float(kwargs.get("temperature", self.temperature))
        num_pred = int(kwargs.get("num_predict", self.num_predict))
        resp = self.client.chat(ollama_msgs, temperature=temp, num_predict=num_pred)
        ai_msg = AIMessage(
            content=resp.text,
            response_metadata={
                "model": resp.model,
                "total_duration_ms": resp.total_duration_ms,
                "prompt_eval_count": resp.prompt_eval_count,
                "eval_count": resp.eval_count,
                "done": resp.done,
                "done_reason": resp.done_reason,
                "truncated": (not resp.done) or (resp.done_reason == "length"),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a single JSON object from raw model output (handling markdown fences)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty response cannot be parsed as JSON.")
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        candidate = match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in model output.")
        candidate = text[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from model output.")
    return parsed


def invoke_structured_prompt(
    chat_model: BaseChatModel,
    prompt: ChatPromptTemplate,
    variables: dict[str, Any],
    schema: type[T],
    *,
    num_predict: int = 384,
) -> tuple[T, dict[str, Any]]:
    """Render a LangChain ChatPromptTemplate, invoke the local model, and validate via Pydantic."""
    messages = prompt.format_messages(**variables)
    ai_msg = chat_model.invoke(messages, num_predict=num_predict)
    meta = dict(getattr(ai_msg, "response_metadata", {}) or {})
    if meta.get("truncated"):
        raise ValueError("Structured model output was truncated before completion.")
    content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
    data = extract_json_object(content)
    return schema.model_validate(data), meta


__all__ = [
    "LocalOllamaChatModel",
    "OllamaClient",
    "OllamaError",
    "extract_json_object",
    "invoke_structured_prompt",
]

