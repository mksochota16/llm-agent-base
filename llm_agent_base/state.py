"""The progress of a run, kept apart from the loop that advances it."""
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, Optional

from .planning import PlanStep
from .results import RunResult, ToolCallRecord, Usage

_FORMAT_VERSION = 1


@dataclass
class PendingCall:
    """A tool call the model requested and that has no recorded result yet."""

    tool_call_id: str  # as sent by the provider, which may repeat ids
    name: str
    arguments: dict
    id: str = ""  # unique among the pending calls
    inline: bool = False
    # Why the arguments could not be decoded, if so.
    bad_arguments: Optional[str] = None
    # (status, text) to report instead of running the tool.
    preset: Optional[tuple[str, str]] = None
    # waiting -> (paused ->) ready -> started -> done
    status: str = "waiting"
    approved: bool = False
    record: Optional[ToolCallRecord] = None
    error: Optional[str] = None


@dataclass
class RunState:
    """Everything needed to continue a run from where it is.

    Passed to an agent's ``checkpoint`` function, and found in
    ``RunResult.state`` when a run pauses for approval. Store it with
    :meth:`to_json`, load it with :meth:`from_json`, and continue with
    ``agent.resume(state)``.

    It contains the whole conversation, including attachments and tool results,
    so protect it like the data the agent works on. Only resume states from a
    source you trust: pending tool calls in it are carried out.
    """

    messages: list
    result: RunResult = field(default_factory=lambda: RunResult(text=""))
    pending: list[PendingCall] = field(default_factory=list)
    kind: Literal["run", "chat", "ask"] = "run"
    # Position of the current request; for chats, the history precedes it.
    user_index: int = 0
    # Identifies the chat history that this run started from.
    history_digest: Optional[str] = None
    tool_names: list[str] = field(default_factory=list)
    iterations: int = 0
    text_tool_calls: int = 0
    overtime: int = 0
    output_retries: int = 0
    # Set once tool calling is over for good and the next text is the answer.
    forced: Optional[str] = None
    elapsed: float = 0.0  # seconds spent working, over all sessions
    # Size of the last request as reported by the provider, and how many
    # messages it covered. Unknown before the first one and after compaction.
    prompt_tokens: Optional[int] = None
    prompt_messages: int = 0
    history_compacted: bool = False
    summary_failed: bool = False
    plan_reminded: bool = False
    review_rounds: int = 0

    @property
    def awaiting_approval(self) -> list[PendingCall]:
        """The calls a person has to decide on, by ``id``, before resuming."""
        return [call for call in self.pending if call.status == "paused"]

    def to_json(self) -> str:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["messages"] = [message_to_dict(m) for m in self.messages]
        data["result"] = _result_to_dict(self.result)
        data["pending"] = [
            {**vars(call), "record": call.record and _record_to_dict(call.record)}
            for call in self.pending
        ]
        return json.dumps({"version": _FORMAT_VERSION, **data}, ensure_ascii=False, default=str)

    @classmethod
    def from_json(cls, text: str) -> "RunState":
        data = json.loads(text)
        version = data.pop("version", None)
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported run state version {version!r}, expected {_FORMAT_VERSION}")
        data["result"] = _result_from_dict(data["result"])
        data["pending"] = [
            PendingCall(**{
                **call,
                "record": call["record"] and _record_from_dict(call["record"]),
                "preset": call["preset"] and tuple(call["preset"]),
            })
            for call in data["pending"]
        ]
        return cls(**data)

    def copy(self) -> "RunState":
        """An independent copy, unaffected by the run moving on."""
        return self.from_json(self.to_json())


class RunPaused(Exception):
    """Raised by methods returning plain text when a run pauses for approval.

    ``state`` is the :class:`RunState` to pass to ``agent.resume()``.
    """

    def __init__(self, state: RunState):
        names = ", ".join(f"{call.name} ({call.id})" for call in state.awaiting_approval)
        super().__init__(f"run paused, waiting for approval of: {names}")
        self.state = state


def message_to_dict(message: Any) -> dict:
    """Plain-data form of a message, which may be an object from the SDK."""
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump(mode="json", exclude_unset=True)
    return {
        "role": "assistant",
        "content": getattr(message, "content", None),
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ],
    }


def digest(messages: list) -> str:
    """Fingerprint of a chat history."""
    data = json.dumps([message_to_dict(m) for m in messages], sort_keys=True, default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def _record_to_dict(record: ToolCallRecord) -> dict:
    return {**vars(record), "children": [_result_to_dict(child) for child in record.children]}


def _record_from_dict(data: dict) -> ToolCallRecord:
    return ToolCallRecord(**{**data, "children": [_result_from_dict(c) for c in data["children"]]})


def _result_to_dict(result: RunResult) -> dict:
    # ``parsed``, ``review`` and ``state`` are produced again at the end.
    return {
        "text": result.text,
        "stop_reason": result.stop_reason,
        "usage": asdict(result.usage),
        "tool_calls": [_record_to_dict(r) for r in result.tool_calls],
        "llm_calls": result.llm_calls,
        "plan": None if result.plan is None else [asdict(step) for step in result.plan],
        "review_runs": [_result_to_dict(r) for r in result.review_runs],
    }


def _result_from_dict(data: dict) -> RunResult:
    return RunResult(**{
        **data,
        "usage": Usage(**data["usage"]),
        "tool_calls": [_record_from_dict(r) for r in data["tool_calls"]],
        "plan": None if data["plan"] is None else [PlanStep(**step) for step in data["plan"]],
        "review_runs": [_result_from_dict(r) for r in data["review_runs"]],
    })
