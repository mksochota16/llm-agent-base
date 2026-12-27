"""Performs the I/O requested by the tool loop.

The loop in ``tool_calling`` is a generator that never does I/O itself. It
yields the effects below and is resumed with the outcome, or has the exception
raised at the ``yield``. This lets one loop serve several execution styles.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Generator

from .results import RunResult


@dataclass
class LLMRequest:
    """Ask for a chat completion; resumed with the response."""

    kwargs: dict


@dataclass
class Invoke:
    """Call user code (a tool); resumed with its return value."""

    fn: Callable
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


Loop = Generator[Any, Any, RunResult]


def drive_sync(client, loop: Loop) -> RunResult:
    try:
        effect = next(loop)
        while True:
            try:
                if isinstance(effect, LLMRequest):
                    value = client.chat.completions.create(**effect.kwargs)
                else:
                    value = effect.fn(*effect.args, **effect.kwargs)
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        return stop.value
