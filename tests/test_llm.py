"""Offline tests for LLM agents: parsing, formatting, providers (mocked HTTP), agent logic and serialization."""

import json

import httpx
import numpy as np
import pytest

from marl.agents import LLMAgent
from marl.env import LLEConfig
from marl.llm import (
    ActionParseError,
    AnthropicClient,
    ChatMessage,
    GenericFormatter,
    LLELayeredFormatter,
    LLMBudgetExceededError,
    LLMConfig,
    LLMConfigError,
    LLMError,
    LLMRequestError,
    LLMUnavailableError,
    MistralClient,
    OpenAIClient,
    OpenAICompatibleClient,
    ScriptedClient,
    parse_actions,
)
from marl.runners.simple_runner import seeded_rollout
from marl.utils import Serializable

LABELS = ["NORTH", "SOUTH", "EAST", "WEST", "STAY"]
ALL = np.ones((2, 5), dtype=bool)
LLM_ENV_VARS = [f"{p}_{s}" for p in ("OPENAI", "MISTRAL", "ANTHROPIC", "LLM") for s in ("API_KEY", "BASE_URL")]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Never use the developer's real keys nor their `.env` file."""
    for var in LLM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr("time.sleep", lambda _: None)


def lle_obs():
    env = LLEConfig(3).make()
    obs, _ = env.reset()
    return env, obs


def make_agent(answers, n_agents=2, **kwargs):
    client = ScriptedClient(answers)
    return LLMAgent(client, GenericFormatter(), LABELS, n_agents, **kwargs), client


class TestParseActions:
    def test_labels_and_indices(self):
        assert parse_actions('{"actions": ["north", 4]}', LABELS, ALL).tolist() == [0, 4]

    def test_markdown_fences_and_prose(self):
        text = 'Sure!\n```json\n{"actions": ["EAST", "WEST"]}\n```'
        assert parse_actions(text, LABELS, ALL).tolist() == [2, 3]

    @pytest.mark.parametrize(
        "text",
        ['{"actions": ["NORTH"]}', '{"action": ["NORTH", "STAY"]}', "NORTH STAY", '{"actions": ["UP", "STAY"]}', '{"actions": [true, 0]}'],
    )
    def test_invalid(self, text):
        with pytest.raises(ActionParseError):
            parse_actions(text, LABELS, ALL)

    def test_unavailable_action(self):
        available = ALL.copy()
        available[1, 0] = False
        with pytest.raises(ActionParseError, match="not available"):
            parse_actions('{"actions": ["NORTH", "NORTH"]}', LABELS, available)


class TestLLEFormatter:
    def test_matches_world(self):
        env = LLEConfig(3).make_base_env()
        obs, _ = env.reset()
        text = LLELayeredFormatter().format(obs, [0, 1])
        for agent, pos in enumerate(env.world.agents_positions):
            assert f"Agent {agent} is at {tuple(pos)}." in text
        for gem in env.world.gems:
            assert str(tuple(gem.pos)) in text

    def test_rejects_flat_observations(self):
        env = LLEConfig(3, obs_type="flattened").make()
        obs, _ = env.reset()
        with pytest.raises(ValueError):
            LLELayeredFormatter().format(obs, [0])


class TestAgent:
    def test_joint_mode_single_call(self):
        agent, client = make_agent(['{"actions": ["SOUTH", "STAY"]}'])
        _, obs = lle_obs()
        action = agent.choose_action(obs, with_details=True)
        assert np.asarray(action).tolist() == [1, 4]
        assert action["llm_retries"].tolist() == [0, 0]
        assert len(client.calls) == 1
        assert client.calls[0][0].role == "system"
        assert "Available actions" in client.calls[0][1].content

    def test_no_details_by_default(self):
        """Training forwards the details to `Transition`, which does not accept arbitrary keywords."""
        agent, _ = make_agent(['{"actions": ["SOUTH", "STAY"]}'])
        _, obs = lle_obs()
        assert agent.choose_action(obs).details == {}

    def test_independent_mode_one_call_per_agent(self):
        agent, client = make_agent(['{"actions": ["SOUTH"]}', '{"actions": ["EAST"]}'], mode="independent")
        _, obs = lle_obs()
        assert np.asarray(agent.choose_action(obs)).tolist() == [1, 2]
        assert len(client.calls) == 2
        assert "You control agent 1" in client.calls[1][0].content

    def test_retry_with_feedback(self):
        agent, client = make_agent(["I go north", '{"actions": ["SOUTH", "SOUTH"]}'])
        _, obs = lle_obs()
        action = agent.choose_action(obs, with_details=True)
        assert np.asarray(action).tolist() == [1, 1]
        assert action["llm_retries"].tolist() == [1, 1]
        assert client.calls[1][-1].content.startswith("Invalid answer")
        assert agent.stats["invalid_answers"] == 1

    @pytest.mark.parametrize("fallback", ["random", "noop"])
    def test_fallback_after_invalid_answers(self, fallback):
        agent, client = make_agent(lambda _: "nope", max_parse_retries=1, fallback=fallback)
        _, obs = lle_obs()
        agent.seed(0)
        action = agent.choose_action(obs, with_details=True)
        assert action["llm_fallback"].all()
        assert len(client.calls) == 2
        available = np.asarray(obs.available_actions)
        assert all(available[i, a] for i, a in enumerate(np.asarray(action)))
        if fallback == "noop":
            assert np.asarray(action).tolist() == [4, 4]

    def test_fallback_raise(self):
        agent, _ = make_agent(lambda _: "nope", max_parse_retries=0, fallback="raise")
        _, obs = lle_obs()
        with pytest.raises(LLMError):
            agent.choose_action(obs)

    def test_unavailable_provider_falls_back(self):
        agent, _ = make_agent([LLMUnavailableError("down")])
        _, obs = lle_obs()
        assert agent.choose_action(obs, with_details=True)["llm_fallback"].all()
        assert agent.stats["unavailable"] == 1

    def test_request_errors_propagate(self):
        agent, _ = make_agent([LLMRequestError("HTTP 401")])
        _, obs = lle_obs()
        with pytest.raises(LLMRequestError):
            agent.choose_action(obs)

    def test_budget(self):
        agent, _ = make_agent(lambda _: '{"actions": ["STAY", "STAY"]}', max_calls=1)
        _, obs = lle_obs()
        agent.choose_action(obs)
        with pytest.raises(LLMBudgetExceededError):
            agent.choose_action(obs)

    def test_seeded_rollout_and_save(self, tmp_path):
        env = LLEConfig(1).make()
        agent, client = make_agent(lambda _: '{"actions": ["STAY"]}', n_agents=1, log_prompts=True)
        episode, _, _ = seeded_rollout(env, agent, seed=7)
        assert len(client.calls) == len(episode)
        assert set(client.seeds) == {7}
        agent.save(tmp_path)
        lines = (tmp_path / "llm_trace.jsonl").read_text().splitlines()
        assert len(lines) == len(episode)
        assert "messages" in json.loads(lines[0])
        assert json.loads((tmp_path / "llm_stats.json").read_text())["calls"] == len(episode)

    def test_trace_flushed_after_tests(self, tmp_path):
        """The runner saves the agent before the test episodes and calls `set_training` after them."""
        env = LLEConfig(1).make()
        agent, _ = make_agent(lambda _: '{"actions": ["STAY"]}', n_agents=1)
        agent.save(tmp_path)
        episode, _, _ = seeded_rollout(env, agent, seed=0)
        agent.set_training()
        records = [json.loads(line) for line in (tmp_path / "llm_trace.jsonl").read_text().splitlines()]
        assert len(records) == len(episode)
        assert {r["phase"] for r in records} == {"test"}


def mock_transport(responses: list[httpx.Response], requests: list[httpx.Request]):
    def handler(request: httpx.Request):
        requests.append(request)
        return responses[len(requests) - 1]

    return httpx.MockTransport(handler)


def client_of[C: OpenAICompatibleClient | AnthropicClient](
    cls: type[C], base_url: str, responses: list[httpx.Response] | None = None, requests: list[httpx.Request] | None = None
) -> C:
    transport = None if responses is None else mock_transport(responses, [] if requests is None else requests)
    return cls(base_url, "secret", "m", temperature=0.0, max_tokens=64, timeout_s=5.0, max_retries=2, transport=transport)


MESSAGES = [ChatMessage("system", "rules"), ChatMessage("user", "obs")]
OPENAI_RESPONSE = {
    "model": "gpt-x-2025",
    "choices": [{"message": {"role": "assistant", "content": '{"actions": ["STAY"]}'}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
}


class TestProviders:
    def test_openai_compatible(self):
        requests = []
        client = client_of(MistralClient, "https://api.mistral.ai/v1", [httpx.Response(200, json=OPENAI_RESPONSE)], requests)
        completion = client.complete(MESSAGES, seed=3)
        assert completion.text == '{"actions": ["STAY"]}'
        assert (completion.model, completion.input_tokens, completion.output_tokens) == ("gpt-x-2025", 10, 3)
        request = requests[0]
        assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer secret"
        body = json.loads(request.content)
        assert body["random_seed"] == 3 and body["max_tokens"] == 64
        assert body["messages"][0] == {"role": "system", "content": "rules"}

    def test_openai_token_parameter(self):
        requests = []
        client_of(OpenAIClient, "https://api.openai.com/v1", [httpx.Response(200, json=OPENAI_RESPONSE)], requests).complete(
            MESSAGES, seed=1
        )
        body = json.loads(requests[0].content)
        assert body["max_completion_tokens"] == 64 and body["seed"] == 1

    def test_content_chunks(self):
        data = OPENAI_RESPONSE | {"choices": [{"message": {"content": [{"type": "thinking"}, {"type": "text", "text": "hi"}]}}]}
        client = client_of(OpenAICompatibleClient, "https://x.ai/v1", [httpx.Response(200, json=data)])
        assert client.complete(MESSAGES).text == "hi"

    def test_anthropic(self):
        requests = []
        data = {"model": "claude-x", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 5, "output_tokens": 1}}
        client = client_of(AnthropicClient, "https://api.anthropic.com/v1", [httpx.Response(200, json=data)], requests)
        completion = client.complete(MESSAGES, seed=3)
        assert (completion.text, completion.input_tokens) == ("ok", 5)
        request = requests[0]
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "secret"
        body = json.loads(request.content)
        assert body["system"] == "rules"
        assert body["messages"] == [{"role": "user", "content": "obs"}]
        assert "seed" not in body

    def test_retries_transient_errors(self):
        requests = []
        responses = [httpx.Response(429, headers={"retry-after": "1"}), httpx.Response(503), httpx.Response(200, json=OPENAI_RESPONSE)]
        client = client_of(OpenAICompatibleClient, "https://x.ai/v1", responses, requests)
        assert client.complete(MESSAGES).output_tokens == 3
        assert len(requests) == 3

    def test_gives_up_after_retries(self):
        responses = [httpx.Response(500)] * 3
        client = client_of(OpenAICompatibleClient, "https://x.ai/v1", responses)
        with pytest.raises(LLMUnavailableError):
            client.complete(MESSAGES)

    def test_request_errors_are_not_retried(self):
        requests = []
        responses = [httpx.Response(401, json={"error": "bad key"})]
        client = client_of(OpenAICompatibleClient, "https://x.ai/v1", responses, requests)
        with pytest.raises(LLMRequestError, match="401"):
            client.complete(MESSAGES)
        assert len(requests) == 1

    def test_refuses_plain_http(self):
        with pytest.raises(LLMConfigError):
            client_of(OpenAICompatibleClient, "http://example.com/v1")
        client_of(OpenAICompatibleClient, "http://localhost:8000/v1")


class TestConfig:
    def test_missing_key_names_the_variable(self):
        with pytest.raises(LLMConfigError, match="MISTRAL_API_KEY"):
            LLMConfig("mistral", "m").make_client()

    def test_env_resolution(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "k")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com/v1")
        client = LLMConfig("anthropic", "claude", api_key_env="MY_KEY").make_client()
        assert isinstance(client, AnthropicClient)
        assert str(client._http.base_url) == "https://proxy.example.com/v1/"

    def test_openai_compatible_requires_url_but_not_key(self, monkeypatch):
        with pytest.raises(LLMConfigError, match="LLM_BASE_URL"):
            LLMConfig("openai-compatible", "m").make_client()
        monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8000/v1")
        assert isinstance(LLMConfig("openai-compatible", "m").make_client(), OpenAICompatibleClient)

    def test_round_trip_without_secrets(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "super-secret-key")
        llm = LLMConfig("openai", "gpt-x", extra_params={"reasoning_effort": "low"})
        assert isinstance(llm.make_client(), OpenAIClient)
        data = llm.to_json()
        assert b"super-secret-key" not in data
        restored = Serializable.from_json(data)
        assert isinstance(restored, LLMConfig)
        assert restored == llm
