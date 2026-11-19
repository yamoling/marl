import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from marlenv import Observation

from marl.llm import (
    ActionParseError,
    ChatMessage,
    ControlMode,
    FallbackStrategy,
    LLMBudgetExceededError,
    LLMClient,
    LLMError,
    LLMUnavailableError,
    ObservationFormatter,
    parse_actions,
)
from marl.models import Action, Agent

NOOP_LABELS = frozenset({"STAY", "NOOP", "NO-OP", "NO_OP", "NONE", "IDLE"})


class LLMAgent(Agent):
    """
    Agent whose actions are chosen by a (frozen) LLM queried at every step.

    - `joint` mode: a single call chooses the actions of every agent (centralized control).
    - `independent` mode: one call per agent, each only seeing its own observation (decentralized control).

    Invalid answers are sent back to the LLM with an explanation, up to `max_parse_retries` times. When the answer is
    still invalid or the provider is unavailable, the `fallback` strategy applies: a random or no-op available action,
    or an exception. Request errors (authentication, invalid parameters) and budget overruns always raise.

    Calls are recorded in a trace that `save()` appends to `llm_trace.jsonl`. Prompts are only recorded when
    `log_prompts` is set.

    @ai-generated
    """

    def __init__(
        self,
        client: LLMClient,
        formatter: ObservationFormatter,
        action_labels: Sequence[str],
        n_agents: int,
        *,
        mode: ControlMode = "joint",
        system_prompt: str | None = None,
        max_parse_retries: int = 2,
        fallback: FallbackStrategy = "random",
        max_calls: int | None = None,
        log_prompts: bool = False,
    ):
        super().__init__()
        self.client = client
        self.formatter = formatter
        self.action_labels = list(action_labels)
        self.n_agents = n_agents
        self.mode = mode
        self.system_prompt = system_prompt
        self.max_parse_retries = max_parse_retries
        self.fallback = fallback
        self.max_calls = max_calls
        self.log_prompts = log_prompts
        self._rng = np.random.default_rng()
        self._api_seed: int | None = None
        self.stats = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "invalid_answers": 0, "unavailable": 0, "fallbacks": 0}
        self.trace = list[dict[str, Any]]()
        self._save_dir: Path | None = None

    def choose_action(self, observation: Observation, *, with_details: bool = False) -> Action:
        """@ai-generated"""
        available = np.asarray(observation.available_actions, dtype=np.bool)
        if not available.any(axis=-1).all():
            raise ValueError("At least one agent has no available action.")
        groups = [list(range(self.n_agents))] if self.mode == "joint" else [[agent] for agent in range(self.n_agents)]
        actions = np.zeros(self.n_agents, dtype=np.int64)
        retries = np.zeros(self.n_agents, dtype=np.int64)
        fallbacks = np.zeros(self.n_agents, dtype=np.bool)
        for agents in groups:
            actions[agents], retries[agents], fallbacks[agents] = self._decide(observation, agents, available[agents])
        # Details are only returned on demand: during training, they are forwarded to `Transition` as keyword arguments.
        if with_details:
            return Action(actions, llm_retries=retries, llm_fallback=fallbacks)
        return Action(actions)

    def _decide(self, observation: Observation, agents: list[int], available: npt.NDArray[np.bool]):
        """
        Query the LLM for the given agents and return (actions, number of retries, whether the fallback was used).
        """
        messages = [
            ChatMessage("system", self.system_prompt or self.default_system_prompt(agents)),
            ChatMessage("user", self._user_prompt(observation, agents, available)),
        ]
        for attempt in range(self.max_parse_retries + 1):
            try:
                text = self._query(messages)
            except LLMUnavailableError:
                self.stats["unavailable"] += 1
                return self._fallback(available), attempt, True
            try:
                return parse_actions(text, self.action_labels, available), attempt, False
            except ActionParseError as e:
                self.stats["invalid_answers"] += 1
                messages.append(ChatMessage("assistant", text))
                messages.append(ChatMessage("user", f"Invalid answer: {e} Reply again with only the JSON object."))
        return self._fallback(available), self.max_parse_retries, True

    def _query(self, messages: list[ChatMessage]) -> str:
        """@ai-generated"""
        if self.max_calls is not None and self.stats["calls"] >= self.max_calls:
            raise LLMBudgetExceededError(f"The LLM agent reached its budget of {self.max_calls} calls.")
        completion = self.client.complete(messages, seed=self._api_seed)
        self.stats["calls"] += 1
        self.stats["input_tokens"] += completion.input_tokens
        self.stats["output_tokens"] += completion.output_tokens
        record: dict[str, Any] = {
            "phase": "train" if self.is_training else "test",
            "model": completion.model,
            "latency_s": completion.latency_s,
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
            "answer": completion.text,
        }
        if self.log_prompts:
            record["messages"] = [{"role": m.role, "content": m.content} for m in messages]
        self.trace.append(record)
        return completion.text

    def _fallback(self, available: npt.NDArray[np.bool]) -> npt.NDArray[np.int64]:
        """@ai-generated"""
        if self.fallback == "raise":
            raise LLMError("The LLM did not provide a valid action and the fallback strategy is 'raise'.")
        self.stats["fallbacks"] += 1
        noops = [i for i, label in enumerate(self.action_labels) if label.upper() in NOOP_LABELS]
        actions = []
        for mask in available:
            if self.fallback == "noop" and noops and mask[noops[0]]:
                actions.append(noops[0])
            else:
                actions.append(self._rng.choice(np.flatnonzero(mask)))
        return np.array(actions, dtype=np.int64)

    def default_system_prompt(self, agents: Sequence[int]) -> str:
        """@ai-generated"""
        if len(agents) == 1:
            role = f"You control agent {agents[0]} in a cooperative multi-agent environment with {self.n_agents} agents."
            example = '{"actions": ["<action>"]}'
        else:
            role = f"You control all {self.n_agents} agents of a cooperative multi-agent environment."
            example = '{"actions": [' + ", ".join(f'"<action of agent {i}>"' for i in agents) + "]}"
        parts = [
            role,
            "At every step, you receive the current observation and must choose the next action.",
            self.formatter.rules(),
            f"Possible actions: {', '.join(self.action_labels)}.",
            f"Reply with a single JSON object and nothing else: {example}",
        ]
        return "\n\n".join(p for p in parts if p)

    def _user_prompt(self, observation: Observation, agents: list[int], available: npt.NDArray[np.bool]) -> str:
        """@ai-generated"""
        lines = [self.formatter.format(observation, agents), "", "Available actions:"]
        for agent, mask in zip(agents, available):
            lines.append(f"- Agent {agent}: {', '.join(label for label, ok in zip(self.action_labels, mask) if ok)}")
        return "\n".join(lines)

    def seed(self, seed: int):
        """Seed the fallback RNG and, when the provider supports it, the LLM sampling."""
        self._rng = np.random.default_rng(seed)
        self._api_seed = seed

    def save(self, to_directory: Path):
        """
        Append the calls made since the last flush to `llm_trace.jsonl` and write the cumulative `llm_stats.json`.

        The runner saves the agent *before* the test episodes, so the directory is remembered and flushed again when
        the tests end (`set_training`). The test calls therefore end up next to the checkpoint of their test step.

        @ai-generated
        """
        self._save_dir = Path(to_directory)
        self._flush(self._save_dir)

    def set_training(self):
        """@ai-generated"""
        super().set_training()
        if self._save_dir is not None:
            self._flush(self._save_dir)

    def _flush(self, directory: Path):
        """@ai-generated"""
        os.makedirs(directory, exist_ok=True)
        with open(directory / "llm_trace.jsonl", "a") as f:
            f.writelines(json.dumps(record) + "\n" for record in self.trace)
        self.trace.clear()
        with open(directory / "llm_stats.json", "w") as f:
            json.dump(self.stats, f, indent=2)

    def load(self, from_directory: Path):
        return

    def to(self, device: torch.device):
        self._device = device
        return self
