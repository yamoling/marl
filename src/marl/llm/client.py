"""Provider-agnostic types shared by every LLM client."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

ControlMode = Literal["joint", "independent"]
FallbackStrategy = Literal["random", "noop", "raise"]


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    """Model identifier reported by the provider (may differ from the requested alias)."""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class LLMClient(Protocol):
    def complete(self, messages: Sequence[ChatMessage], *, seed: int | None = None) -> Completion: ...


class LLMError(Exception):
    """Base class for LLM-related errors."""


class LLMConfigError(LLMError):
    """Missing or invalid configuration (e.g. an unset API key variable)."""


class LLMRequestError(LLMError):
    """The provider rejected the request (authentication, bad parameters, ...). Retrying will not help."""


class LLMUnavailableError(LLMError):
    """The provider could not be reached or kept failing after all retries (timeouts, 429, 5xx)."""


class LLMBudgetExceededError(LLMError):
    """The agent reached its maximal number of API calls."""
