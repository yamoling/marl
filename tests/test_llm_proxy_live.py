"""Opt-in subscription smoke tests against locally running proxies."""

import os

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LIVE_LLM_TESTS") != "1", reason="requires local proxies and subscription credentials")


@pytest.mark.parametrize(
    ("provider", "port", "default_model"),
    [("claude", 4321, "claude-haiku-4-5"), ("vibe", 4322, "mistral-vibe-cli-latest"), ("codex", 4323, "gpt-6.2-sol")],
    ids=["claude", "vibe", "codex"],
)
def test_hello(provider: str, port: int, default_model: str):
    """Send one Hello and require a non-empty assistant reply. @ai-generated"""
    base_url = os.environ.get(f"{provider.upper()}_PROXY_TEST_URL", f"http://127.0.0.1:{port}/v1").rstrip("/")
    model = os.environ.get(f"{provider.upper()}_PROXY_TEST_MODEL", default_model)
    payload = {"model": model, "max_tokens": 128, "messages": [{"role": "user", "content": "Hello"}]}
    claude = provider == "claude"
    with httpx.Client(base_url=base_url, timeout=130, trust_env=False) as client:
        reply = client.post("/messages" if claude else "/chat/completions", json=payload)
    assert reply.status_code == 200, f"{provider} proxy returned {reply.status_code}: {reply.text[:500]}"
    data = reply.json()
    text = (
        "".join(block["text"] for block in data["content"] if block["type"] == "text")
        if claude
        else data["choices"][0]["message"]["content"]
    )
    assert text.strip(), f"{provider} proxy returned no assistant text"
