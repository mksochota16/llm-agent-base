"""Public types describing what happened during an agent call."""
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Optional

from .planning import PlanStep
from .review import Review


@dataclass
class Usage:
    """Token counts summed over every model request of a call.

    Counts stay at zero when the provider does not report usage.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # True when some counts were estimated because the provider reported none.
    # Only happens on agents with ``limits`` or a ``context`` policy.
    estimated: bool = False

    def add(self, reported) -> None:
        """Add the ``usage`` object of one response; ``None`` is ignored."""
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            count = getattr(reported, name, None)
            if isinstance(count, int):
                setattr(self, name, getattr(self, name) + count)


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the model."""

    name: str
    arguments: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallRecord:
    """A finished tool call and the text that was reported back to the model."""

    name: str
    arguments: dict
    result: str
    status: Literal["ok", "error", "denied"]
    duration: float  # seconds spent in the tool itself
    # Runs of other agents that this call started, such as a specialist's.
    children: "list[RunResult]" = field(default_factory=list, repr=False, compare=False)


@dataclass
class RunResult:
    """Outcome of ``run_detailed()``, ``chat_detailed()`` or ``ask_detailed()``.

    ``stop_reason`` says why the call ended:

    - ``"completed"``: the model gave its final answer
    - ``"length"``: the answer was cut off by the provider's token limit
    - ``"max_iterations"``: the answer was forced once ``max_iterations`` was used up
    - ``"tool_call_limit"``: the answer was forced after too many inline tool
      calls, or by ``RunLimits.max_tool_calls``
    - ``"token_limit"``, ``"time_limit"``: the answer was forced by ``RunLimits``
    - ``"paused"``: there is no answer yet; ``state`` waits for ``agent.resume()``
    """

    text: str
    stop_reason: Literal[
        "completed", "length", "max_iterations", "tool_call_limit", "token_limit", "time_limit", "paused"
    ] = "completed"
    usage: Usage = field(default_factory=Usage)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_calls: int = 0
    parsed: Any = None
    state: Any = None  # a RunState when paused
    # The task list, on agents with ``planning``; None if the model made none.
    plan: Optional[list[PlanStep]] = None
    # The verdict on ``text``, on agents with a ``reviewer``, and the runs of
    # the reviewing agent.
    review: Optional[Review] = None
    review_runs: "list[RunResult]" = field(default_factory=list, repr=False)

    @property
    def total_usage(self) -> Usage:
        """``usage`` plus that of all agents that ran on behalf of this one."""
        total = replace(self.usage)
        for child in self._helpers():
            usage = child.total_usage
            total.add(usage)
            total.estimated = total.estimated or usage.estimated
        return total

    def _helpers(self) -> "list[RunResult]":
        return [child for record in self.tool_calls for child in record.children] + self.review_runs

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class StreamEvent:
    """One step of a streaming call. The field matching ``type`` is set:

    - ``"text"``: ``text`` holds the next piece of the model's text
    - ``"tool_start"``: ``call`` is about to run
    - ``"tool_end"``: ``record`` describes the finished call
    - ``"plan"``: ``plan`` is the new task list, on agents with ``planning``
    - ``"result"``: ``result`` is the :class:`RunResult`; always the last event
    """

    type: Literal["text", "tool_start", "tool_end", "plan", "result"]
    text: str = ""
    call: Optional[ToolCall] = None
    record: Optional[ToolCallRecord] = None
    result: Optional[RunResult] = None
    plan: Optional[list[PlanStep]] = None


class AgentHooks:
    """Callbacks fired during an agent call. Subclass and override what you need.

    Hooks run inline, so keep them quick. An exception raised by a hook is not
    swallowed: it aborts the call, which makes a hook a valid place to stop one.
    """

    def on_llm_start(self, messages: list) -> None:
        """Called before each model request with the messages being sent."""

    def on_llm_end(self, response) -> None:
        """Called with each raw chat completion response."""

    def on_tool_start(self, call: ToolCall) -> None:
        """Called when the model requests a tool, before it runs."""

    def on_tool_end(self, record: ToolCallRecord) -> None:
        """Called once a tool call has finished, failed or been denied."""
