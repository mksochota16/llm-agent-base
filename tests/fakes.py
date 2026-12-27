"""Shared fakes for agent tests: scripted chat completions, no network."""
import json
from types import SimpleNamespace

from llm_agent_base import AgentBase, LLMConnectionConfig


def text(content, finish_reason="stop", usage=None):
    msg = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def call(*calls, usage=None):
    """A response requesting structural tool calls, given as (name, arguments)."""
    tool_calls = [
        SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
        for i, (n, a) in enumerate(calls)
    ]
    msg = SimpleNamespace(content=None, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice], usage=usage)


def usage(prompt, completion):
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


class FakeCompletions:
    """Replays scripted responses; snapshots the kwargs of every request."""

    def __init__(self):
        self.responses: list = []
        self.requests: list[dict] = []

    def create(self, **kwargs):
        # The loop mutates `messages` in place, so copy it at request time.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def make_agent(**kwargs):
    kwargs.setdefault("system_prompt", "s")
    return AgentBase(llm_config=LLMConnectionConfig(model="m", api_key="k"), **kwargs)
