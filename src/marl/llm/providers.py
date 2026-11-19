"""HTTP clients for chat-completion APIs (OpenAI-compatible and Anthropic)."""

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from .client import ChatMessage, Completion, LLMConfigError, LLMRequestError, LLMUnavailableError

RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
MAX_BACKOFF_S = 60.0
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_base_url(base_url: str):
    """
    Refuse to send credentials over plain HTTP, except to the local machine (e.g. a vLLM or Ollama server).

    @ai-generated
    """
    url = urlparse(base_url)
    if url.scheme == "https" and url.hostname:
        return
    if url.scheme == "http" and url.hostname in LOCAL_HOSTS:
        return
    raise LLMConfigError(f"Invalid LLM base URL {base_url!r}: expected https:// (or http:// on localhost).")


class HTTPChatClient(ABC):
    """
    Synchronous chat client with retries on transient failures.

    Subclasses only describe the provider's wire format (`_headers`, `_payload`, `_parse`).
    """

    endpoint: str

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        *,
        temperature: float | None,
        max_tokens: int,
        timeout_s: float,
        max_retries: int,
        extra_params: Mapping[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        validate_base_url(base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.extra_params = dict(extra_params or {})
        self._http = httpx.Client(base_url=base_url, headers=self._headers(api_key), timeout=timeout_s, transport=transport)

    @abstractmethod
    def _headers(self, api_key: str | None) -> dict[str, str]: ...

    @abstractmethod
    def _payload(self, messages: Sequence[ChatMessage], seed: int | None) -> dict[str, Any]: ...

    @abstractmethod
    def _parse(self, data: dict[str, Any]) -> tuple[str, int, int]:
        """Return the response text, the number of input tokens and the number of output tokens."""

    def complete(self, messages: Sequence[ChatMessage], *, seed: int | None = None) -> Completion:
        """@ai-generated"""
        payload = self._payload(messages, seed) | self.extra_params
        start = time.perf_counter()
        data = self._post(payload).json()
        latency = time.perf_counter() - start
        text, input_tokens, output_tokens = self._parse(data)
        return Completion(text, str(data.get("model", self.model)), input_tokens, output_tokens, latency)

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        """
        POST the payload, retrying with exponential backoff on timeouts, connection errors and retryable status codes.
        Non-retryable HTTP errors (e.g. 401, 400) are raised immediately as `LLMRequestError`.

        @ai-generated
        """
        reason = ""
        for attempt in range(self.max_retries + 1):
            delay = min(2.0**attempt, MAX_BACKOFF_S)
            try:
                response = self._http.post(self.endpoint, json=payload)
            except httpx.TransportError as e:
                reason = type(e).__name__
            else:
                if response.is_success:
                    return response
                reason = f"HTTP {response.status_code}"
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    # Error bodies describe the problem (unknown model, bad parameter) and never echo the key.
                    raise LLMRequestError(f"{reason} from {self.endpoint}: {response.text[:500]}")
                delay = _retry_after(response) or delay
            if attempt < self.max_retries:
                time.sleep(min(delay, MAX_BACKOFF_S))
        raise LLMUnavailableError(f"{self.endpoint} failed after {self.max_retries + 1} attempts (last error: {reason})")

    def close(self):
        self._http.close()


def _retry_after(response: httpx.Response) -> float | None:
    """@ai-generated"""
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


class OpenAICompatibleClient(HTTPChatClient):
    """
    Client for the `/chat/completions` endpoint shared by OpenAI, Mistral and most self-hosted servers (vLLM, Ollama, ...).
    """

    endpoint = "/chat/completions"
    seed_param: str | None = "seed"
    max_tokens_param = "max_tokens"

    def _headers(self, api_key: str | None):
        return {} if api_key is None else {"Authorization": f"Bearer {api_key}"}

    def _payload(self, messages: Sequence[ChatMessage], seed: int | None):
        """@ai-generated"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            self.max_tokens_param: self.max_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if seed is not None and self.seed_param is not None:
            payload[self.seed_param] = seed
        return payload

    def _parse(self, data: dict[str, Any]):
        """@ai-generated"""
        content = data["choices"][0]["message"].get("content") or ""
        # Some models (e.g. Mistral reasoning models) return a list of typed chunks instead of a string.
        if isinstance(content, list):
            content = "".join(chunk.get("text", "") for chunk in content if chunk.get("type") == "text")
        usage = data.get("usage") or {}
        return content, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


class OpenAIClient(OpenAICompatibleClient):
    """OpenAI's reasoning models only accept `max_completion_tokens`, which all OpenAI chat models support."""

    max_tokens_param = "max_completion_tokens"


class MistralClient(OpenAICompatibleClient):
    seed_param = "random_seed"


class AnthropicClient(HTTPChatClient):
    """Client for Anthropic's Messages API (`/v1/messages`). Anthropic does not support seeding."""

    endpoint = "/messages"
    API_VERSION = "2023-06-01"

    def _headers(self, api_key: str | None):
        if api_key is None:
            raise LLMConfigError("The Anthropic API requires an API key.")
        return {"x-api-key": api_key, "anthropic-version": self.API_VERSION}

    def _payload(self, messages: Sequence[ChatMessage], seed: int | None):
        """@ai-generated"""
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages if m.role != "system"],
        }
        if system:
            payload["system"] = system
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        return payload

    def _parse(self, data: dict[str, Any]):
        """@ai-generated"""
        text = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
        usage = data.get("usage") or {}
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
