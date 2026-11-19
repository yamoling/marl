"""Serve Claude Code, Vibe, or Codex subscriptions through a local API."""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response, StreamingResponse

Provider = Literal["claude", "vibe", "codex"]
PORTS: dict[Provider, int] = {"claude": 4321, "vibe": 4322, "codex": 4323}
ANTHROPIC_URL = "https://api.anthropic.com"
SYSTEM_PREFIX = "You are Claude Code, Anthropic's official CLI for Claude."
BETAS = (
    "claude-code-20250219",
    "oauth-2025-04-20",
    "fine-grained-tool-streaming-2025-05-14",
    "interleaved-thinking-2025-05-14",
)
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
CODEX_URL = "https://chatgpt.com/backend-api/codex/responses"


def valid_token(value: object) -> bool:
    return isinstance(value, str) and bool(value) and all("!" <= char <= "~" for char in value)


def claude_token() -> str:
    """Load the Claude Code setup token from the environment or saved file. @ai-generated"""
    load_dotenv()
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip()
    if not token:
        try:
            token = (Path.home() / ".config/claude-oauth-proxy/token").read_text().strip()
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError) as exc:
            raise ValueError("Could not read the saved Claude OAuth token.") from exc
    if not token:
        raise ValueError("Run `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN.")
    if not valid_token(token):
        raise ValueError("CLAUDE_CODE_OAUTH_TOKEN must be a single ASCII token.")
    return token


def claude_version() -> str:
    """Use the installed CLI version when available. @ai-generated"""
    try:
        return subprocess.check_output(["claude", "--version"], text=True, stderr=subprocess.DEVNULL, timeout=5).split()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return "2.1.2"


def vibe_token() -> str:
    """Reuse Vibe's saved cloud login, not the agent's MISTRAL_API_KEY. @ai-generated"""
    home = Path(os.environ.get("VIBE_HOME") or Path.home() / ".vibe").expanduser()
    token = os.environ.get("VIBE_PROXY_TOKEN") or dotenv_values(home / ".env", interpolate=False).get("MISTRAL_API_KEY")
    if token is None:
        vibe = shutil.which("vibe")
        sibling = Path(vibe).resolve().with_name("keyring") if vibe else None
        keyring = str(sibling) if sibling and sibling.is_file() else shutil.which("keyring")
        if keyring:
            for service in ("ai.mistral.vibe", "vibe"):
                try:
                    token = subprocess.check_output(
                        [keyring, "get", service, "MISTRAL_API_KEY"], stderr=subprocess.DEVNULL, text=True, timeout=10
                    ).strip()
                except (OSError, subprocess.SubprocessError):
                    continue
                if token:
                    break
    if not isinstance(token, str) or not valid_token(token):
        raise ValueError("Sign in to Vibe with the browser, or set VIBE_PROXY_TOKEN to its saved credential.")
    return token


def codex_headers() -> dict[str, str]:
    """Read the current file-backed CLI login without refreshing or writing it. @ai-generated"""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()
    try:
        auth = json.loads((home / "auth.json").read_text())
        tokens = auth["tokens"]
        token, account = tokens["access_token"], tokens["account_id"]
        if auth.get("auth_mode") in (None, "chatgpt") and valid_token(token) and valid_token(account):
            return {
                "authorization": f"Bearer {token}",
                "chatgpt-account-id": account,
                "originator": "codex_cli_rs",
                "accept": "text/event-stream",
            }
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise HTTPException(401, "Run `codex login` with ChatGPT and file-backed credentials.")


def codex_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Translate MARL's text chat history into a tool-free Codex request. @ai-generated"""
    instructions, messages = [], []
    for message in body["messages"]:
        role, text = message.get("role"), message.get("content")
        if role in ("system", "developer"):
            instructions.append(text)
        else:
            content_type = "output_text" if role == "assistant" else "input_text"
            messages.append({"role": role, "content": [{"type": content_type, "text": text}]})
    # ponytail: Codex does not expose Chat Completions sampling or output-length controls here.
    return {
        "model": body["model"],
        "instructions": "\n\n".join(instructions) or "You are a helpful assistant.",
        "input": messages,
        "store": False,
        "stream": True,
        "tools": [],
    }


def check_status(response: httpx.Response, provider: Provider) -> None:
    """Keep upstream error bodies private and preserve retry status and hints. @ai-generated"""
    if response.is_success:
        return
    retry_after = response.headers.get("retry-after")
    detail = f"{provider} upstream returned HTTP {response.status_code}."
    if response.status_code == 401 and provider == "codex":
        detail += " Refresh the CLI login with `codex login`."
    raise HTTPException(response.status_code if response.is_error else 502, detail, {"retry-after": retry_after} if retry_after else None)


async def codex_completion(client: httpx.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
    """Collect Codex's completed Responses event and return a Chat Completion. @ai-generated"""
    async with client.stream("POST", CODEX_URL, headers=codex_headers(), json=codex_payload(body)) as upstream:
        check_status(upstream, "codex")
        try:
            async for line in upstream.aiter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                event = json.loads(line[5:])
                if event["type"] in ("response.failed", "response.incomplete", "error"):
                    break
                if event["type"] != "response.completed":
                    continue
                result = event["response"]
                text = "".join(
                    block.get("text", block.get("refusal", ""))
                    for item in result["output"]
                    if item["type"] == "message"
                    for block in item["content"]
                    if block["type"] in ("output_text", "refusal")
                )
                usage = result.get("usage") or {}
                return {
                    "id": result["id"],
                    "object": "chat.completion",
                    "created": result.get("created_at", int(time.time())),
                    "model": result.get("model", body["model"]),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": usage.get("input_tokens", 0),
                        "completion_tokens": usage.get("output_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                    },
                }
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(502, "Invalid Codex response event.") from exc
    raise HTTPException(502, "Codex ended the stream without a completed response.")


async def read_json(request: Request) -> dict[str, Any]:
    """Validate local API requests before dispatching them upstream. @ai-generated"""
    if "origin" in request.headers:
        raise HTTPException(403, "Browser requests are not supported by this local proxy.")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Expected application/json.")
    try:
        body = await request.json()
        json.dumps(body, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "Invalid JSON.") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected a JSON object.")
    return body


def prepare_message(body: dict[str, Any]) -> None:
    """Apply the Claude Code compatibility changes used by the reference proxy. @ai-generated"""
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "adaptive":
        thinking.pop("block_binding", None)

    prefix = {"type": "text", "text": SYSTEM_PREFIX, "cache_control": {"type": "ephemeral"}}
    system = body.get("system")
    if system is None:
        body["system"] = [prefix]
    elif isinstance(system, str) and not system.startswith(SYSTEM_PREFIX):
        body["system"] = [prefix, {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    elif isinstance(system, list):
        first_text = next((block.get("text") for block in system if isinstance(block, dict) and block.get("type") == "text"), None)
        if not isinstance(first_text, str) or not first_text.startswith(SYSTEM_PREFIX):
            body["system"] = [prefix, *system]


async def claude_completion(request: Request, client: httpx.AsyncClient, token: str | None, cli_version: str) -> StreamingResponse:
    """Forward Anthropic Messages requests and stream back the original response. @ai-generated"""
    body = await read_json(request)
    prepare_message(body)
    betas = (beta.strip() for header in request.headers.getlist("anthropic-beta") for beta in header.split(","))
    headers = {
        "authorization": f"Bearer {token}",
        "anthropic-version": request.headers.get("anthropic-version", "2023-06-01"),
        "anthropic-beta": ",".join(dict.fromkeys((*BETAS, *(beta for beta in betas if beta)))),
        "anthropic-dangerous-direct-browser-access": "true",
        "user-agent": f"claude-cli/{cli_version} (external, cli)",
        "x-app": "cli",
        "accept": "application/json",
        "content-type": "application/json",
    }
    try:
        outbound = client.build_request(
            "POST", ANTHROPIC_URL + request.url.path, params=request.query_params, headers=headers, content=json.dumps(body).encode()
        )
        response = await client.send(outbound, stream=True, follow_redirects=False)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Anthropic timed out.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Could not reach Anthropic.") from exc

    # ponytail: HTTPX decodes compression, so omit encoding and length.
    response_headers = {
        name: value
        for name, value in response.headers.items()
        if name in {"content-type", "retry-after", "request-id"} or name.startswith("anthropic-ratelimit-")
    }

    async def stream() -> AsyncIterator[bytes]:
        """Release the upstream connection when streaming ends. @ai-generated"""
        try:
            async for chunk in response.aiter_bytes():
                yield chunk
        finally:
            await response.aclose()

    return StreamingResponse(stream(), status_code=response.status_code, headers=response_headers)


def create_app(provider: Provider, client: httpx.AsyncClient, token: str | None = None, *, cli_version: str = "2.1.2") -> FastAPI:
    """Register only the selected provider's API routes. @ai-generated"""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    if provider == "claude":

        @app.post("/v1/messages")
        @app.post("/v1/messages/count_tokens")
        async def messages(request: Request):
            return await claude_completion(request, client, token, cli_version)

        return app

    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        """Validate the common text-only request and dispatch to the selected backend. @ai-generated"""
        body = await read_json(request)
        if not isinstance(body.get("model"), str) or not body["model"]:
            raise HTTPException(400, "Expected a model name.")
        messages = body.get("messages")
        if (
            not isinstance(messages, list)
            or not messages
            or not all(
                isinstance(message, dict)
                and message.get("role") in ("system", "developer", "user", "assistant")
                and isinstance(message.get("content"), str)
                for message in messages
            )
        ):
            raise HTTPException(400, "Expected a non-empty list of text chat messages.")
        if body.get("stream") or body.get("tools") or body.get("functions"):
            raise HTTPException(400, "Streaming and tools are not supported by this proxy.")
        try:
            if provider == "codex":
                return await codex_completion(client, body)
            payload = {key: body[key] for key in ("model", "temperature", "max_tokens", "random_seed", "top_p", "stop") if key in body}
            payload["messages"] = [{"role": m["role"], "content": m["content"]} for m in messages]
            response = await client.post(MISTRAL_URL, json=payload, headers={"authorization": f"Bearer {token}"})
            check_status(response, "vibe")
            return Response(response.content, media_type="application/json")
        except httpx.TimeoutException as exc:
            raise HTTPException(504, f"{provider} timed out.") from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, f"Could not reach {provider} upstream.") from exc

    return app


def main() -> None:
    """Start a separate loopback listener for the selected credential. @ai-generated"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=tuple(PORTS))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    try:
        token = claude_token() if args.provider == "claude" else vibe_token() if args.provider == "vibe" else None
    except ValueError as exc:
        parser.error(str(exc))

    async def serve() -> None:
        """Share a pool, without ambient proxy settings or redirects for credentials. @ai-generated"""
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10), trust_env=False) as client:
            version = claude_version() if args.provider == "claude" else "2.1.2"
            app = create_app(args.provider, client, token, cli_version=version)
            port = PORTS[args.provider] if args.port is None else args.port
            await uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False)).serve()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
