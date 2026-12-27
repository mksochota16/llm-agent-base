"""Opt-in task list that the model keeps while it works."""
from dataclasses import dataclass
from typing import Any, Callable, Literal, get_args

from .approval import run_alone

Status = Literal["pending", "in_progress", "done"]

PLAN_TOOL = "update_plan"

PLANNING_INSTRUCTIONS = (
    f"For work that takes several steps, first call {PLAN_TOOL} with the steps you intend "
    "to take. Call it again whenever a step starts or is done, or when the plan changes, "
    "always with the complete list. Skip it for simple requests."
)

_SCHEMA = {
    "type": "function",
    "function": {
        "name": PLAN_TOOL,
        "description": "Create or replace the plan for the current task.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "The complete list of steps, in order.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": {"type": "string", "description": "What to do."},
                            "status": {"type": "string", "enum": list(get_args(Status))},
                        },
                        "required": ["step", "status"],
                    },
                },
            },
            "required": ["steps"],
        },
    },
}


@dataclass(frozen=True)
class PlanStep:
    step: str
    status: Status = "pending"


def plan_tool(save: Callable[[list[PlanStep]], None]) -> tuple[Callable, dict]:
    """The tool entry through which the model updates the plan of one run."""

    @run_alone
    def update_plan(steps: list) -> str:
        plan = [_parse_step(step) for step in steps]
        save(plan)
        return "Plan updated:\n" + format_plan(plan) if plan else "Plan cleared."

    return update_plan, _SCHEMA


def _parse_step(step: Any) -> PlanStep:
    if isinstance(step, str):
        return PlanStep(step)
    if not isinstance(step, dict) or not isinstance(step.get("step"), str):
        raise ValueError("each step must be an object with 'step' and 'status'")
    status = step.get("status", "pending")
    if status not in get_args(Status):
        raise ValueError(f"invalid status {status!r}, expected one of {list(get_args(Status))}")
    return PlanStep(step["step"], status)


def format_plan(plan: list[PlanStep]) -> str:
    return "\n".join(f"- [{step.status}] {step.step}" for step in plan)


def unfinished(plan: "list[PlanStep] | None") -> list[PlanStep]:
    return [step for step in plan or [] if step.status != "done"]
