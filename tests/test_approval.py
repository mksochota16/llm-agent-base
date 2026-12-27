"""Tests for requires_approval and approval_handler."""
from types import SimpleNamespace

import pytest

from fakes import call, make_agent, text
from llm_agent_base import ToolCall, build_tool_schema, execute_tool_loop, requires_approval


@pytest.fixture
def deleted():
    return []


@pytest.fixture
def delete(deleted):
    @requires_approval
    def delete(path: str) -> str:
        """Delete a file."""
        deleted.append(path)
        return "deleted"
    return delete


STRUCTURAL = call(("delete", {"path": "a"}))
INLINE = text('{"name": "delete", "arguments": {"path": "a"}}')


@pytest.mark.parametrize("request_", [STRUCTURAL, INLINE])
@pytest.mark.parametrize("per_call", [False, True])
def test_approved_call_runs(llm, delete, deleted, request_, per_call):
    seen = []
    agent = make_agent(approval_handler=lambda c: seen.append(c) or True)
    extra = {"delete": (delete, build_tool_schema(delete))} if per_call else None
    if not per_call:
        agent.register_tool(delete)
    llm.responses = [request_, text("ok")]
    result = agent.run_detailed("hi", extra_tools=extra)
    assert (deleted, seen) == (["a"], [ToolCall("delete", {"path": "a"})])
    assert result.tool_calls[0].status == "ok"


@pytest.mark.parametrize("request_", [STRUCTURAL, INLINE])
@pytest.mark.parametrize("verdict, reason", [
    (False, None), (None, None), ("read-only mode", "read-only mode"),
    ("yes", "yes"), (1, None),  # truthy is not approval
])
def test_anything_but_true_denies(llm, delete, deleted, request_, verdict, reason):
    agent = make_agent(approval_handler=lambda c: verdict)
    agent.register_tool(delete)
    llm.responses = [request_, text("ok")]
    result = agent.run_detailed("hi")
    record = result.tool_calls[0]
    assert (deleted, result.text, record.status) == ([], "ok", "denied")
    assert llm.requests[1]["messages"][-1]["content"] == record.result
    assert ("Reason: " in record.result) == (reason is not None)
    assert (reason or "") in record.result


def test_unmarked_tools_are_not_checked(llm):
    agent = make_agent(approval_handler=lambda c: pytest.fail("should not be asked"))

    @agent.register_tool
    def ping():
        return "pong"

    llm.responses = [call(("ping", {})), text("ok")]
    assert agent.run_detailed("hi").tool_calls[0].result == "pong"


def test_raising_handler_aborts(llm, delete, deleted):
    def handler(_):
        raise RuntimeError("no")

    agent = make_agent(approval_handler=handler)
    agent.register_tool(delete)
    llm.responses = [STRUCTURAL, text("ok")]
    with pytest.raises(RuntimeError, match="no"):
        agent.chat("hi")
    assert (deleted, agent._conversation_messages) == ([], [])


def test_missing_handler_fails_before_any_request(llm, delete):
    agent = make_agent()
    agent.register_tool(delete)
    for method in (agent.run, agent.chat):
        with pytest.raises(ValueError, match="approval_handler"):
            method("hi")
    client = SimpleNamespace(chat=SimpleNamespace(completions=llm))
    with pytest.raises(ValueError, match="approval_handler"):
        execute_tool_loop(client, "m", [], {"delete": (delete, {})})
    assert llm.requests == []
    llm.responses = [text("ok")]
    assert agent.ask("hi") == "ok"  # never runs tools


def test_tool_registered_mid_run_without_handler_is_denied(llm, delete, deleted):
    tools = {}

    def unlock():
        tools["delete"] = (delete, {})
        return "unlocked"

    tools["unlock"] = (unlock, {})
    llm.responses = [call(("unlock", {})), STRUCTURAL, text("ok")]
    client = SimpleNamespace(chat=SimpleNamespace(completions=llm))
    assert execute_tool_loop(client, "m", [], tools) == "ok"
    assert deleted == []
