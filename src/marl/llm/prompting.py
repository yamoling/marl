"""Conversion of observations into text and of LLM answers into actions."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from marlenv import Observation

from marl.utils import Serializable


class ActionParseError(ValueError):
    """The LLM answer does not describe a valid joint action. The message is sent back to the LLM."""


@dataclass
class ObservationFormatter(Serializable):
    """Turns an observation into a textual description for an LLM."""

    def rules(self) -> str:
        """Description of the environment that does not change between steps (included in the system prompt)."""
        return ""

    def format(self, observation: Observation, agents: Sequence[int]) -> str:
        """Describe the observation of the given agents."""
        raise NotImplementedError


@dataclass
class GenericFormatter(ObservationFormatter):
    """Fallback formatter that prints the raw observation arrays. Works with any environment but is hard to interpret."""

    precision: int = 2

    def format(self, observation: Observation, agents: Sequence[int]) -> str:
        """@ai-generated"""
        lines = []
        for agent in agents:
            data = np.array2string(np.asarray(observation.data[agent]), precision=self.precision, threshold=10_000)
            lines.append(f"Agent {agent} observation:\n{data}")
            extras = np.asarray(observation.extras[agent])
            if extras.size > 0:
                lines.append(f"Agent {agent} extras: {np.array2string(extras, precision=self.precision)}")
        return "\n".join(lines)


@dataclass
class LLEFormatter(ObservationFormatter):
    def rules(self) -> str:
        return """The environment is a cooperative grid world. Cells are given as (row, column); row 0 is the top row and column 0 is the leftmost column.
NORTH decreases the row, SOUTH increases the row, EAST increases the column, WEST decreases the column, STAY does not move.
Legend: '.' floor, '@' wall (impassable), 'V' void (deadly), 'G' gem, 'X' exit, 'Ai' agent i, 'Si' laser source of colour i (impassable), '~i' active laser beam of colour i.
An agent that enters a laser beam of another colour dies and the episode ends. An agent of the same colour as a beam blocks it, which lets the other agents cross behind it safely.
Agents collect gems by walking on them. The episode is won when every agent stands on an exit and every gem is collected. Each collected gem and each agent reaching an exit gives a reward. Agents cannot share a cell."""


@dataclass
class LLELayeredFormatter(LLEFormatter):
    """
    Renders LLE "layered" observations as a text grid.

    The layered observation has `2 * n_colours + 4` channels: one agent layer per colour, one laser layer per colour
    (`-1` on sources, `1` on active beams), then walls, voids, gems and exits. Agent `i` is assumed to have colour `i`,
    which holds for the built-in levels.
    """

    def format(self, observation: Observation, agents: Sequence[int]) -> str:
        # All agents receive the same layered observation.
        data = np.asarray(observation.data[agents[0]])
        if data.ndim != 3:
            raise ValueError(f"LLELayeredFormatter expects layered observations of shape (C, H, W), got {data.shape}")
        n_colours = (data.shape[0] - 4) // 2
        laser0, wall = n_colours, 2 * n_colours
        void, gem, exit_ = wall + 1, wall + 2, wall + 3
        height, width = data.shape[1:]
        grid = np.full((height, width), ".", dtype=object)
        grid[data[wall] == 1] = "@"
        grid[data[void] == 1] = "V"
        grid[data[gem] == 1] = "G"
        grid[data[exit_] == 1] = "X"
        for colour in range(n_colours):
            grid[data[laser0 + colour] == 1] = f"~{colour}"
            grid[data[laser0 + colour] == -1] = f"S{colour}"
        agent_positions = dict[int, tuple[int, int]]()
        for colour in range(n_colours):
            for i, j in np.argwhere(data[colour] == 1):
                grid[i, j] = f"A{colour}"
                agent_positions[colour] = (int(i), int(j))

        lines = ["Grid:", "    " + "".join(f"{j:>3}" for j in range(width))]
        lines += [f"{i:>3} " + "".join(f"{cell:>3}" for cell in grid[i]) for i in range(height)]
        for agent, (i, j) in sorted(agent_positions.items()):
            lines.append(f"Agent {agent} is at {(i, j)}.")
        lines.append(f"Remaining gems: {_positions(data[gem])}.")
        lines.append(f"Exits: {_positions(data[exit_])}.")
        return "\n".join(lines)


def _positions(layer: npt.NDArray) -> str:
    """@ai-generated"""
    positions = [(int(i), int(j)) for i, j in np.argwhere(layer == 1)]
    return ", ".join(str(p) for p in positions) if positions else "none"


def parse_actions(text: str, action_labels: Sequence[str], available_actions: npt.NDArray[np.bool]) -> npt.NDArray[np.int64]:
    """
    Parse an answer of the form `{"actions": [...]}` with one entry per row of `available_actions`. Entries can be action
    labels (case-insensitive) or action indices.

    Raises:
        ActionParseError: with a message that explains the problem to the LLM.

    @ai-generated
    """
    answer = _extract_json(text)
    raw = answer.get("actions") if isinstance(answer, dict) else None
    if not isinstance(raw, list):
        raise ActionParseError('Expected a JSON object with an "actions" list.')
    if len(raw) != len(available_actions):
        raise ActionParseError(f'Expected exactly {len(available_actions)} action(s) in "actions", got {len(raw)}.')
    actions = []
    for n, (item, available) in enumerate(zip(raw, available_actions)):
        index = _action_index(item, action_labels)
        valid = ", ".join(label for label, ok in zip(action_labels, available) if ok)
        if index is None:
            raise ActionParseError(f"Entry {n}: unknown action {item!r}. Valid actions: {valid}.")
        if not available[index]:
            raise ActionParseError(f"Entry {n}: action {action_labels[index]} is not available. Available actions: {valid}.")
        actions.append(index)
    return np.array(actions, dtype=np.int64)


def _extract_json(text: str):
    """Parse the JSON object in the text, tolerating markdown fences and surrounding prose. @ai-generated"""
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ActionParseError("The answer is not a valid JSON object.")


def _action_index(item: object, action_labels: Sequence[str]) -> int | None:
    """@ai-generated"""
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return item if 0 <= item < len(action_labels) else None
    if isinstance(item, str):
        normalized = item.strip().upper()
        for index, label in enumerate(action_labels):
            if label.upper() == normalized:
                return index
        if normalized.isdigit():
            return _action_index(int(normalized), action_labels)
    return None
