"""Lets an agent notice that it is running inside a tool of another agent."""
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional

from .results import RunResult


class AgentDepthError(RuntimeError):
    """Agents used as tools are nested deeper than ``max_agent_depth`` allows."""


@dataclass
class ToolScope:
    """Surroundings of a running tool call."""

    # Results of the agent runs started inside, filled in as they progress.
    children: list[RunResult] = field(default_factory=list)
    # How many more levels of agents may start inside; None means no limit.
    depth_left: Optional[int] = None


# Set while a tool of some agent runs; None outside of agent runs.
current_scope: ContextVar[Optional[ToolScope]] = ContextVar("llm_agent_base_tool_scope", default=None)


def enter_run(result: RunResult, max_depth: Optional[int]) -> Optional[int]:
    """Register a starting run with the surrounding tool call, if there is one.

    Returns the depth limit that applies inside the tools of the new run.
    """
    scope = current_scope.get()
    if scope is None:
        return max_depth
    if scope.depth_left is not None and scope.depth_left < 1:
        raise AgentDepthError("agents are nested too deeply; do this part without delegating it")
    scope.children.append(result)
    if scope.depth_left is None:
        return max_depth
    inherited = scope.depth_left - 1
    return inherited if max_depth is None else min(inherited, max_depth)
