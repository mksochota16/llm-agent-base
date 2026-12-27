"""Opt-in confirmation for tools that should not run unchecked."""
from typing import Any, Callable, Optional

from .results import ToolCall

# Receives the requested call. Returning exactly True approves it, a string
# denies it with that reason, and anything else denies it.
ApprovalHandler = Callable[[ToolCall], Any]

_MARKER = "__requires_approval__"


def requires_approval(fn: Callable) -> Callable:
    """Mark a tool so that each call needs the agent's ``approval_handler`` to agree.

    Apply it to the function itself, below ``@agent.register_tool`` when both
    are used as decorators. Works for registered and per-call tools.
    """
    setattr(fn, _MARKER, True)
    return fn


def needs_approval(fn: Callable) -> bool:
    return getattr(fn, _MARKER, False) is True


def check_approval_handler(tools: dict, handler: Optional[ApprovalHandler]) -> None:
    """Refuse to start when a marked tool has nobody to approve it."""
    if handler is not None:
        return
    marked = [name for name, (fn, _) in tools.items() if needs_approval(fn)]
    if marked:
        raise ValueError(f"tool(s) {marked} require approval but no approval_handler is set")
