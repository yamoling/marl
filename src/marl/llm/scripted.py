from collections.abc import Callable, Sequence

from .client import ChatMessage, Completion


class ScriptedClient:
    """
    Offline `LLMClient` that replays predefined answers, for tests and debugging.

    `answers` is either a sequence consumed in order (an `Exception` entry is raised instead of answered) or a function
    of the messages.
    """

    def __init__(self, answers: Sequence[str | Exception] | Callable[[Sequence[ChatMessage]], str], model: str = "scripted"):
        self.answers = answers
        self.model = model
        self.calls = list[list[ChatMessage]]()
        self.seeds = list[int | None]()

    def complete(self, messages: Sequence[ChatMessage], *, seed: int | None = None) -> Completion:
        """@ai-generated"""
        self.calls.append(list(messages))
        self.seeds.append(seed)
        if callable(self.answers):
            answer = self.answers(messages)
        else:
            answer = self.answers[len(self.calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return Completion(answer, self.model, input_tokens=sum(len(m.content) for m in messages), output_tokens=len(answer))
