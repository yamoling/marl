"""
Play a few LLE episodes with a frozen LLM agent.

Set the credentials of the provider in the `.env` file, for instance:

    MISTRAL_API_KEY=...
    OPENAI_API_KEY=...
    ANTHROPIC_API_KEY=...
    # Optional: override the endpoints (e.g. a proxy, or a self-hosted OpenAI-compatible server).
    MISTRAL_BASE_URL=https://api.mistral.ai/v1
    LLM_BASE_URL=http://localhost:8000/v1   # used by provider="openai-compatible"

Every step costs one API call per decision (one per agent in `independent` mode).
"""

from pathlib import Path

from marl.agents import LLMAgent
from marl.env import LLEConfig
from marl.llm import LLELayeredFormatter, LLMConfig
from marl.runners.simple_runner import seeded_rollout


def main():
    """@ai-generated"""
    env = LLEConfig(3, obs_type="layered").make()
    llm = LLMConfig("mistral", "mistral-small-latest", temperature=0.0)
    # llm = LLMConfig("openai", "gpt-4.1-mini")
    # llm = LLMConfig("anthropic", "claude-haiku-4-5")
    agent = LLMAgent(llm.make_client(), LLELayeredFormatter(), env.action_space.labels, env.n_agents, mode="joint", max_calls=500)
    for seed in range(2):
        episode, _, _ = seeded_rollout(env, agent, seed)
        print(f"Seed {seed}: {episode.metrics}")
    # Writes `llm_trace.jsonl` (one record per call) and `llm_stats.json` (cumulative usage).
    agent.save(Path("logs/llm-lle3"))


if __name__ == "__main__":
    main()
