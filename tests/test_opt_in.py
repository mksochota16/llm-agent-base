"""Every run feature is off by default, separate, and set per agent."""
import inspect

import pytest

from fakes import call, make_agent, text, usage
from llm_agent_base import AgentBase, ContextPolicy, Review, Reviewer, RunLimits

FEATURES = {
    "limits": lambda: RunLimits(10**9, 10**9, 10**9),
    "checkpoint": lambda: lambda state: None,
    "context": lambda: ContextPolicy(max_tokens=10**9),
    "max_parallel_tools": lambda: 4,
    "max_agent_depth": lambda: 9,
    "planning": lambda: True,
    "reviewer": lambda: Reviewer(lambda request, answer: Review(True)),
}
SCRIPT = [
    call(("worker", {"task": "t"}), usage=usage(1, 1)),
    call(("ping", {}), usage=usage(1, 1)), text("sub", usage=usage(1, 1)),
    text("done", usage=usage(1, 1)),
]


def _run(llm, **lead_settings):
    worker = make_agent(system_prompt="worker")

    @worker.register_tool
    def ping():
        return "pong"
    lead = make_agent(system_prompt="lead", **lead_settings)
    lead.register_tool(worker.as_tool("worker", "Works."))
    llm.responses, llm.requests = list(SCRIPT), []
    result = lead.run_detailed("hi")
    return result, llm.requests, worker


def test_defaults_are_off():
    defaults = {n: p.default for n, p in inspect.signature(AgentBase.__init__).parameters.items()}
    assert {name: defaults[name] for name in FEATURES} == {
        "limits": None, "checkpoint": None, "context": None, "max_parallel_tools": 1,
        "max_agent_depth": None, "planning": False, "reviewer": None,
    }


@pytest.mark.parametrize("name", FEATURES)
def test_each_feature_affects_only_its_own_agent(llm, name):
    plain, plain_requests, _ = _run(llm)
    result, requests, worker = _run(llm, **{name: FEATURES[name]()})

    assert (result.text, result.stop_reason, result.usage) == (plain.text, plain.stop_reason, plain.usage)
    # Requests 1 and 2 belong to the worker, which must not notice anything.
    assert requests[1:3] == plain_requests[1:3]
    for other in FEATURES:
        assert getattr(worker, other) == getattr(make_agent(), other)
    # Only planning adds something to the lead's own requests.
    if name != "planning":
        assert requests == plain_requests
    assert (result.plan, result.state) == (None, None)
    assert (result.review is not None) == (name == "reviewer")


def test_all_features_together(llm):
    result, requests, _ = _run(llm, **{name: make() for name, make in FEATURES.items()})
    assert (result.text, result.review.approved, result.total_usage.total_tokens) == ("done", True, 8)
