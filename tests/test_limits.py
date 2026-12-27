"""Tests for RunLimits."""
import time

import pytest

from fakes import call, make_agent, text, usage
from llm_agent_base import RunLimits

PING = ("ping", {})


def _agent(delay=0.0, **kwargs):
    agent = make_agent(**kwargs)

    @agent.register_tool
    def ping():
        time.sleep(delay)
        return "pong"
    return agent


@pytest.mark.parametrize("limits, reason", [
    (RunLimits(max_total_tokens=10), "token_limit"),
    (RunLimits(max_seconds=0.01), "time_limit"),
    (RunLimits(max_tool_calls=1), "tool_call_limit"),
])
def test_limit_forces_a_final_answer(llm, limits, reason):
    llm.responses = [call(PING, usage=usage(9, 1)), text("best effort", usage=usage(1, 1))]
    result = _agent(delay=0.02, limits=limits).run_detailed("hi")
    assert (result.text, result.stop_reason, result.llm_calls) == ("best effort", reason, 2)
    assert "tools" not in llm.requests[1]
    assert "limit for this task has been reached" in llm.requests[1]["messages"][-1]["content"]


def test_below_the_limits_nothing_changes(llm):
    llm.responses = [call(PING, usage=usage(1, 1)), text("ok", usage=usage(1, 1))]
    limited = _agent(limits=RunLimits(100, 60, 5)).run_detailed("hi")
    requests, llm.requests = llm.requests, []
    llm.responses = [call(PING, usage=usage(1, 1)), text("ok", usage=usage(1, 1))]
    assert (limited.stop_reason, limited.text) == ("completed", _agent().run("hi"))
    assert [len(r["messages"]) for r in requests] == [len(r["messages"]) for r in llm.requests]


def test_excess_calls_of_one_batch_do_not_run(llm):
    ran = []
    agent = make_agent(limits=RunLimits(max_tool_calls=2))

    @agent.register_tool
    def act(n: int):
        ran.append(n)
        return "did"

    llm.responses = [call(*(("act", {"n": n}) for n in range(4))), text("ok")]
    result = agent.run_detailed("hi")
    assert ran == [0, 1]
    assert [r.status for r in result.tool_calls] == ["ok", "ok", "denied", "denied"]
    assert [m["tool_call_id"] for m in llm.requests[1]["messages"][3:7]] == [f"call_{n}" for n in range(4)]


def test_missing_usage_is_estimated_only_with_limits(llm):
    llm.responses = [text("x" * 400), text("x" * 400)]
    counted = _agent(limits=RunLimits(max_total_tokens=1000)).run_detailed("y" * 40).usage
    assert (counted.completion_tokens, counted.estimated) == (100, True)
    assert counted.total_tokens == counted.prompt_tokens + 100
    plain = _agent().run_detailed("y" * 40).usage
    assert (plain.total_tokens, plain.estimated) == (0, False)


def test_output_is_still_validated_after_a_limit(llm):
    llm.responses = [call(PING, usage=usage(9, 1)), text("bad"), text("5")]
    result = _agent(limits=RunLimits(max_total_tokens=10), output_type=int).run_detailed("hi")
    assert (result.parsed, result.stop_reason) == (5, "token_limit")


def test_ask_ignores_limits(llm):
    llm.responses = [text("ok")]
    result = _agent(limits=RunLimits(max_total_tokens=1)).ask_detailed("hi")
    assert (result.stop_reason, result.usage.estimated) == ("completed", False)


@pytest.mark.parametrize("name", ["max_total_tokens", "max_seconds", "max_tool_calls"])
def test_rejects_non_positive_limits(name):
    with pytest.raises(ValueError, match=name):
        RunLimits(**{name: 0})
