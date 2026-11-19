"""
Clients, configuration and prompting utilities for LLM-based agents.

Providers are reached over HTTP: OpenAI, Mistral and self-hosted servers through the OpenAI-compatible
`/chat/completions` endpoint, Anthropic through its Messages API.
"""

from .client import (
    ChatMessage,
    Completion,
    ControlMode,
    FallbackStrategy,
    LLMBudgetExceededError,
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMRequestError,
    LLMUnavailableError,
)
from .config import LLMConfig, Provider
from .prompting import ActionParseError, GenericFormatter, LLELayeredFormatter, ObservationFormatter, parse_actions
from .providers import AnthropicClient, HTTPChatClient, MistralClient, OpenAIClient, OpenAICompatibleClient
from .scripted import ScriptedClient

__all__ = [
    "ActionParseError",
    "AnthropicClient",
    "ChatMessage",
    "Completion",
    "ControlMode",
    "FallbackStrategy",
    "GenericFormatter",
    "HTTPChatClient",
    "LLELayeredFormatter",
    "LLMBudgetExceededError",
    "LLMClient",
    "LLMConfig",
    "LLMConfigError",
    "LLMError",
    "LLMRequestError",
    "LLMUnavailableError",
    "MistralClient",
    "ObservationFormatter",
    "OpenAIClient",
    "OpenAICompatibleClient",
    "Provider",
    "ScriptedClient",
    "parse_actions",
]
