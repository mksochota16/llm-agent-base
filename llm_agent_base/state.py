"""The progress of a run, kept apart from the loop that advances it."""
from dataclasses import dataclass, field
from typing import Optional

from .results import RunResult, ToolCallRecord


@dataclass
class PendingCall:
    """A tool call the model requested and that has no recorded result yet."""

    id: str
    name: str
    arguments: dict
    inline: bool = False
    # Why the arguments could not be decoded, if so.
    bad_arguments: Optional[str] = None
    # (status, text) to report instead of running the tool.
    preset: Optional[tuple[str, str]] = None
    status: str = "waiting"  # waiting -> ready -> started -> done
    record: Optional[ToolCallRecord] = None
    error: Optional[str] = None


@dataclass
class RunState:
    """Everything needed to continue a run from where it is."""

    messages: list
    result: RunResult = field(default_factory=lambda: RunResult(text=""))
    pending: list[PendingCall] = field(default_factory=list)
    iterations: int = 0
    text_tool_calls: int = 0
    overtime: int = 0
    output_retries: int = 0
    # Set once tool calling is over for good and the next text is the answer.
    forced: Optional[str] = None
    elapsed: float = 0.0  # seconds spent working, over all sessions
