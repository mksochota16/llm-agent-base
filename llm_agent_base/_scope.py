"""Lets an agent notice that it is running inside a tool of another agent."""
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional


@dataclass
class ToolScope:
    """Surroundings of a running tool call."""


# Set while a tool of some agent runs; None outside of agent runs.
current_scope: ContextVar[Optional[ToolScope]] = ContextVar("llm_agent_base_tool_scope", default=None)
