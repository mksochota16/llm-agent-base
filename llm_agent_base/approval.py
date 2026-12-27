"""Markers for tools: which need approval, and which must run alone."""
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from .results import ToolCall

class _Pause:
    def __repr__(self) -> str:
        return "PAUSE"


# Returned by an approval handler to end the run for now and decide later.
PAUSE = _Pause()

# Receives the requested call. Returning exactly True approves it, PAUSE stops
# the run until agent.resume() supplies a decision, a string denies the call
# with that reason, and anything else denies it.
ApprovalHandler = Callable[["ToolCall"], Any]

_MARKER = "__requires_approval__"
_ALONE_MARKER = "__run_alone__"


def requires_approval(fn: Callable) -> Callable:
    """Mark a tool so that each call needs the agent's ``approval_handler`` to agree.

    Apply it to the function itself, below ``@agent.register_tool`` when both
    are used as decorators. Works for registered and per-call tools.
    """
    setattr(fn, _MARKER, True)
    return fn


def run_alone(fn: Callable) -> Callable:
    """Mark a tool that must not run at the same time as other tools.

    Only matters on agents with ``max_parallel_tools`` above 1.
    """
    setattr(fn, _ALONE_MARKER, True)
    return fn


def runs_alone(fn: Callable) -> bool:
    return getattr(fn, _ALONE_MARKER, False) is True


def needs_approval(fn: Callable) -> bool:
    return getattr(fn, _MARKER, False) is True


def check_approval_handler(tools: dict, handler: Optional[ApprovalHandler]) -> None:
    """Refuse to start when a marked tool has nobody to approve it."""
    if handler is not None:
        return
    marked = [name for name, (fn, _) in tools.items() if needs_approval(fn)]
    if marked:
        raise ValueError(f"tool(s) {marked} require approval but no approval_handler is set")
