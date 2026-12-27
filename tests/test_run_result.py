"""Tests for RunResult, usage accounting, stop reasons and hooks."""
import pytest

from fakes import call, make_agent, text, usage
from llm_agent_base import AgentHooks, ToolCall
from llm_agent_base.tool_calling import _MAX_OVERTIME_ROUNDS, _MAX_TEXT_TOOL_CALLS

INLINE = '{"name": "add", "arguments": {"a": 1, "b": 2}}'


def add(a: int, b: int) -> int:
    """Add."""
    return a + b


def boom() -> str:
    """Fail."""
    raise RuntimeError("bad")


def _agent(**kwargs):
    agent = make_agent(**kwargs)
    agent.register_tool(add)
    agent.register_tool(boom)
    return agent


class TestRunResult:
    @pytest.mark.parametrize("method", ["run_detailed", "chat_detailed"])
    def test_records_everything(self, llm, method):
        llm.responses = [
            call(("add", {"a": 1, "b": 2}), ("boom", {}), ("nope", {"x": 1}), usage=usage(10, 5)),
            text("done", usage=usage(20, 3)),
        ]
        result = getattr(_agent(), method)("hi")

        assert (result.text, str(result)) == ("done", "done")
        assert (result.stop_reason, result.llm_calls) == ("completed", 2)
        assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (30, 8)
        assert result.usage.total_tokens == 38
        assert [(r.name, r.arguments, r.status) for r in result.tool_calls] == [
            ("add", {"a": 1, "b": 2}, "ok"),
            ("boom", {}, "error"),
            ("nope", {"x": 1}, "error"),
        ]
        assert result.tool_calls[0].result == "3"
        assert result.tool_calls[0].duration >= 0

    def test_ask_never_runs_tools(self, llm):
        llm.responses = [text(INLINE, usage=usage(1, 1))]
        result = _agent().ask_detailed("hi")
        assert (result.text, result.tool_calls, result.usage.total_tokens) == (INLINE, [], 2)

    def test_inline_calls_are_recorded(self, llm):
        llm.responses = [text(INLINE), text("3")]
        assert _agent().run_detailed("hi").tool_calls[0].result == "3"


class TestStopReason:
    def test_length(self, llm):
        llm.responses = [text("cut", finish_reason="length")]
        assert _agent().run_detailed("hi").stop_reason == "length"

    def test_max_iterations(self, llm):
        llm.responses = [call(("add", {"a": 1, "b": 2})), text("ok")]
        assert _agent(max_iterations=1).run_detailed("hi").stop_reason == "max_iterations"

    def test_max_iterations_inline(self, llm):
        llm.responses = [text(INLINE), text(INLINE), text("ok")]
        result = _agent(max_iterations=1).run_detailed("hi")
        assert (result.text, result.stop_reason) == ("ok", "max_iterations")

    def test_tool_call_limit(self, llm):
        llm.responses = [text(INLINE)] * (_MAX_TEXT_TOOL_CALLS + 1) + [text("ok")]
        result = _agent(max_iterations=50).run_detailed("hi")
        assert (result.text, result.stop_reason) == ("ok", "tool_call_limit")

    def test_endless_structural_calls_terminate(self, llm):
        """A provider that ignores withheld tools used to loop forever."""
        llm.responses = [call(("add", {"a": 1, "b": 2}))] * 100
        result = _agent(max_iterations=2).run_detailed("hi")
        assert (result.text, result.stop_reason) == ("", "max_iterations")
        assert len(result.tool_calls) == 2 + _MAX_OVERTIME_ROUNDS
        # Every tool call must still be answered, or the API rejects the request.
        assert llm.requests[-1]["messages"][-1]["role"] == "tool"


class TestHooks:
    def test_order_and_payloads(self, llm):
        events = []

        class Recorder(AgentHooks):
            def on_llm_start(self, messages):
                events.append(("llm_start", len(messages)))

            def on_llm_end(self, response):
                events.append(("llm_end", response))

            def on_tool_start(self, tool_call):
                events.append(("tool_start", tool_call))

            def on_tool_end(self, record):
                events.append(("tool_end", record.status))

        first, second = call(("add", {"a": 1, "b": 2})), text("ok")
        llm.responses = [first, second]
        _agent(hooks=Recorder()).run("hi")
        assert events == [
            ("llm_start", 2), ("llm_end", first),
            ("tool_start", ToolCall("add", {"a": 1, "b": 2})), ("tool_end", "ok"),
            ("llm_start", 4), ("llm_end", second),
        ]

    @pytest.mark.parametrize("name", ["on_llm_start", "on_llm_end", "on_tool_start", "on_tool_end"])
    def test_raising_hook_aborts_and_keeps_history_clean(self, llm, name):
        def stop(self, _):
            raise RuntimeError("stop")

        llm.responses = [call(("add", {"a": 1, "b": 2})), text("ok")]
        agent = _agent(hooks=type("Stopper", (AgentHooks,), {name: stop})())
        with pytest.raises(RuntimeError, match="stop"):
            agent.chat("hi")
        assert agent._conversation_messages == []
