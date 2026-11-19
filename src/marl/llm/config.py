import os
from dataclasses import KW_ONLY, Field, dataclass, field
from typing import Any, Literal

from marl.utils import Serializable

from .client import LLMConfigError
from .providers import AnthropicClient, HTTPChatClient, MistralClient, OpenAIClient, OpenAICompatibleClient

Provider = Literal["openai", "mistral", "anthropic", "openai-compatible"]

DEFAULT_BASE_URLS: dict[Provider, str] = {
    "openai": "https://api.openai.com/v1",
    "mistral": "https://api.mistral.ai/v1",
    "anthropic": "https://api.anthropic.com/v1",
}
ENV_PREFIXES: dict[Provider, str] = {
    "openai": "OPENAI",
    "mistral": "MISTRAL",
    "anthropic": "ANTHROPIC",
    "openai-compatible": "LLM",
}
CLIENT_TYPES: dict[Provider, type[HTTPChatClient]] = {
    "openai": OpenAIClient,
    "mistral": MistralClient,
    "anthropic": AnthropicClient,
    "openai-compatible": OpenAICompatibleClient,
}


@dataclass
class LLMConfig(Serializable):
    """
    Serializable description of an LLM endpoint.

    Secrets are never stored: only the *names* of the environment variables that hold them. By default, the API key
    and the base URL are read from `<PREFIX>_API_KEY` and `<PREFIX>_BASE_URL` where the prefix is `OPENAI`,
    `MISTRAL`, `ANTHROPIC` or `LLM` (for `openai-compatible`). Variables are loaded from the `.env` file when the client
    is created. If the base URL variable is unset, the provider's official endpoint is used.
    """

    provider: Provider
    model: str
    """Prefer pinned snapshots (e.g. `mistral-large-2411`) over `-latest` aliases for reproducibility."""
    _: KW_ONLY
    api_key_env: str | None = None
    base_url_env: str | None = None
    temperature: float | None = 0.0
    """`None` omits the parameter (some reasoning models only accept the default temperature)."""
    max_tokens: int = 512
    timeout_s: float = 60.0
    max_retries: int = 4
    """Retries on transient errors (timeouts, 429, 5xx)."""
    extra_params: dict[str, Any] = field(default_factory=dict)
    """Additional provider-specific body parameters, e.g. `{"reasoning_effort": "low"}`."""

    @property
    def api_key_var(self) -> str:
        return self.api_key_env or f"{ENV_PREFIXES[self.provider]}_API_KEY"

    @property
    def base_url_var(self) -> str:
        return self.base_url_env or f"{ENV_PREFIXES[self.provider]}_BASE_URL"

    def make_client(self) -> HTTPChatClient:
        """
        Resolve the credentials from the environment (and the `.env` file) and build the client.

        @ai-generated
        """
        import dotenv

        dotenv.load_dotenv()
        api_key = os.environ.get(self.api_key_var) or None
        # A local OpenAI-compatible server usually does not need a key, unless one was explicitly requested.
        if api_key is None and (self.provider != "openai-compatible" or self.api_key_env is not None):
            raise LLMConfigError(f"Environment variable {self.api_key_var} is not set (provider {self.provider}).")
        base_url = os.environ.get(self.base_url_var) or DEFAULT_BASE_URLS.get(self.provider)
        if base_url is None:
            raise LLMConfigError(f"Environment variable {self.base_url_var} is not set (provider {self.provider}).")
        client_type = CLIENT_TYPES[self.provider]
        return client_type(
            base_url,
            api_key,
            self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            extra_params=self.extra_params,
        )

    @classmethod
    def deserialize_field(cls, f: Field, value: Any):
        """`extra_params` is a plain dictionary, not a serialized object. @ai-generated"""
        if f.name == "extra_params":
            return value
        return super().deserialize_field(f, value)
