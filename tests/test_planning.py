"""Tests for planning=True."""
import pytest

from fakes import call, make_agent, text
from llm_agent_base import PAUSE, ContextPolicy, PlanStep, RunState, requires_approval


def _plan(*steps):
    return ("update_plan", {"steps": [{"step": s, "status": status} for s, status in steps]})


OPEN = _plan(("look", "done"), ("write", "in_progress"))
DONE = _plan(("look", "done"), ("write", "done"))


def test_plan_is_kept_and_reported(llm):
    llm.responses = [call(OPEN), call(DONE), text("ok")]
    result = make_agent(planning=True).run_detailed("hi")
    assert result.plan == [PlanStep("look", "done"), PlanStep("write", "done")]
    assert (result.text, result.llm_calls) == ("ok", 3)
    assert "update_plan" in llm.requests[0]["messages"][0]["content"]
    assert llm.requests[0]["tools"][0]["function"]["name"] == "update_plan"
    assert "- [in_progress] write" in llm.requests[1]["messages"][-1]["content"]


def test_simple_requests_need_no_plan(llm):
    llm.responses = [text("ok")]
    result = make_agent(planning=True).run_detailed("hi")
    assert (result.plan, result.llm_calls) == (None, 1)


def test_reminds_once_about_unfinished_steps(llm):
    llm.responses = [call(OPEN), text("done!"), text("really done")]
    result = make_agent(planning=True).run_detailed("hi")
    assert (result.text, result.llm_calls) == ("really done", 3)
    reminder = llm.requests[2]["messages"][-1]["content"]
    assert "write" in reminder and "look" not in reminder


def test_no_reminder_once_tools_are_gone(llm):
    llm.responses = [call(OPEN), text("partial")]
    result = make_agent(planning=True, max_iterations=1).run_detailed("hi")
    assert (result.text, result.stop_reason) == ("partial", "max_iterations")


@pytest.mark.parametrize("steps", [[{"step": "a", "status": "maybe"}], [{"status": "done"}], [3]])
def test_invalid_plans_are_rejected_and_keep_the_old_one(llm, steps):
    llm.responses = [call(DONE), call(("update_plan", {"steps": steps})), text("ok")]
    result = make_agent(planning=True).run_detailed("hi")
    assert result.tool_calls[1].status == "error"
    assert len(result.plan) == 2


def test_runs_do_not_share_plans(llm):
    llm.responses = [call(DONE), text("ok"), text("ok")]
    agent = make_agent(planning=True)
    assert agent.run_detailed("hi").plan and agent.run_detailed("hi").plan is None
    assert "update_plan" not in agent._tools


def test_plan_survives_pausing(llm):
    agent = make_agent(planning=True, approval_handler=lambda c: PAUSE)

    @agent.register_tool
    @requires_approval
    def pay():
        return "paid"

    llm.responses = [call(OPEN), call(("pay", {})), text("early"), call(DONE), text("ok")]
    state = RunState.from_json(agent.run_detailed("hi").state.to_json())
    assert state.result.plan[1] == PlanStep("write", "in_progress")
    result = agent.resume(state, {"call_0": True})
    assert (result.text, result.plan[1].status) == ("ok", "done")


def test_plan_survives_compaction(llm):
    agent = make_agent(planning=True, context=ContextPolicy(500, 2, 4000, summarizer=lambda r: "S"))

    @agent.register_tool
    def fetch():
        return "x" * 1600

    llm.responses = [call(OPEN), call(("fetch", {})), call(("fetch", {})), call(DONE), text("ok")]
    agent.run("hi")
    contents = [m["content"] for m in llm.requests[3]["messages"] if isinstance(m, dict)]
    assert any("Your current plan:" in c and "[in_progress] write" in c for c in contents)


def test_ask_and_name_collisions(llm):
    llm.responses = [text("ok")]
    agent = make_agent(planning=True)
    agent.ask("hi")
    assert llm.requests[0]["messages"][0]["content"] == "s" and "tools" not in llm.requests[0]

    @agent.register_tool
    def update_plan():
        return ""
    with pytest.raises(ValueError, match="reserved"):
        agent.run("hi")
