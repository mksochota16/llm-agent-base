"""Unit tests for execute_tool_loop text-emitted tool call handling."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llm_agent_base.tool_calling import (
    _MAX_ITERATIONS,
    _MAX_TEXT_TOOL_CALLS,
    _extract_text_tool_call,
    _normalize_tool_arguments,
    execute_tool_loop,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(content=None, tool_calls=None, finish_reason=None):
    """Build a minimal fake chat completion response."""
    if finish_reason is None:
        finish_reason = "tool_calls" if tool_calls else "stop"
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def _make_tool_call(name, arguments_dict, call_id="call_1"):
    fn = SimpleNamespace(name=name, arguments=json.dumps(arguments_dict))
    return SimpleNamespace(id=call_id, function=fn)


def _make_tools(*names):
    """Return a tools dict with a mock callable for each name."""
    mocks = {}
    tool_dict = {}
    for name in names:
        m = MagicMock(return_value=f"result_of_{name}")
        mocks[name] = m
        tool_dict[name] = (m, {})
    return tool_dict, mocks


# ---------------------------------------------------------------------------
# _extract_text_tool_call
# ---------------------------------------------------------------------------

class TestExtractTextToolCall:
    def test_bare_json(self):
        text = '{"name": "search_knowledge", "arguments": {"query": "CNA_Rules"}}'
        assert _extract_text_tool_call(text) == [("search_knowledge", {"query": "CNA_Rules"})]

    def test_fenced_json(self):
        text = '```json\n{"name": "search_knowledge", "arguments": {"query": "x"}}\n```'
        assert _extract_text_tool_call(text) == [("search_knowledge", {"query": "x"})]

    def test_prose_wrapped(self):
        text = 'Let me look that up. {"name": "search", "arguments": {"q": "y"}} Done.'
        assert _extract_text_tool_call(text) == [("search", {"q": "y"})]

    def test_single_key_shape(self):
        text = '{"search_knowledge": {"query": "x"}}'
        assert _extract_text_tool_call(text) == [("search_knowledge", {"query": "x"})]

    def test_non_tool_json_returns_none(self):
        text = '{"title": "CVE", "description": "bad", "cvssv4_vector": "x", "CWE": "1"}'
        assert _extract_text_tool_call(text) is None

    def test_plain_text_returns_none(self):
        assert _extract_text_tool_call("Hello, world!") is None

    def test_empty_returns_none(self):
        assert _extract_text_tool_call("") is None
        assert _extract_text_tool_call(None) is None

    def test_list_wrapped_arguments(self):
        """Some models wrap arguments in a single-element list."""
        text = '{"name": "search_knowledge", "arguments": [{"query": "CNA_Rules"}]}'
        assert _extract_text_tool_call(text) == [("search_knowledge", {"query": "CNA_Rules"})]

    def test_stringified_arguments(self):
        text = '{"name": "search_knowledge", "arguments": "{\\"query\\": \\"x\\"}"}'
        assert _extract_text_tool_call(text) == [("search_knowledge", {"query": "x"})]

    def test_batched_single_key_shape(self):
        """A model may pack one argument object per intended call."""
        text = (
            '{"search_knowledge": ['
            '{"query": "CNA Rules 5.1 5.2"}, '
            '{"query": "CVSS v4.0 specification"}'
            "]}"
        )
        assert _extract_text_tool_call(text) == [
            ("search_knowledge", {"query": "CNA Rules 5.1 5.2"}),
            ("search_knowledge", {"query": "CVSS v4.0 specification"}),
        ]

    def test_batched_named_shape(self):
        text = '{"name": "search_knowledge", "arguments": [{"query": "a"}, {"query": "b"}]}'
        assert _extract_text_tool_call(text) == [
            ("search_knowledge", {"query": "a"}),
            ("search_knowledge", {"query": "b"}),
        ]

    def test_partly_unusable_batch_returns_none(self):
        """Never half-execute a batch: all elements must be usable."""
        text = '{"search_knowledge": [{"query": "a"}, "not an object"]}'
        assert _extract_text_tool_call(text) is None

    def test_empty_batch_returns_none(self):
        assert _extract_text_tool_call('{"search_knowledge": []}') is None

    def test_single_key_gated_on_known_tools(self):
        """A bare {<x>: {...}} is only a call when <x> is a registered tool."""
        genuine = '{"result": {"code": 200, "ok": true}}'
        assert _extract_text_tool_call(genuine, {"search_knowledge"}) is None
        call = '{"search_knowledge": {"query": "x"}}'
        assert _extract_text_tool_call(call, {"search_knowledge"}) == [
            ("search_knowledge", {"query": "x"})
        ]

    def test_batched_single_key_gated_on_known_tools(self):
        genuine = '{"users": [{"name": "a"}, {"name": "b"}]}'
        assert _extract_text_tool_call(genuine, {"search_knowledge"}) is None

    def test_named_shape_gated_on_known_tools(self):
        """{"name", "arguments"} is only a call when name is a registered tool."""
        genuine = '{"name": "Alice", "arguments": {"age": 30}}'
        assert _extract_text_tool_call(genuine, {"search_knowledge"}) is None
        call = '{"name": "search_knowledge", "arguments": {"query": "x"}}'
        assert _extract_text_tool_call(call, {"search_knowledge"}) == [
            ("search_knowledge", {"query": "x"})
        ]


# ---------------------------------------------------------------------------
# _normalize_tool_arguments
# ---------------------------------------------------------------------------

class TestNormalizeToolArguments:
    def test_dict_passes_through(self):
        args = {"query": "x"}
        assert _normalize_tool_arguments(args) is args

    def test_single_element_list_unwrapped(self):
        assert _normalize_tool_arguments([{"query": "x"}]) == {"query": "x"}

    def test_json_string_parsed(self):
        assert _normalize_tool_arguments('{"query": "x"}') == {"query": "x"}

    def test_double_encoded_json_string_parsed(self):
        assert _normalize_tool_arguments(json.dumps('{"query": "x"}')) == {"query": "x"}

    @pytest.mark.parametrize("value", [
        None,
        "foo",
        "[1, 2]",
        [{"a": 1}, {"b": 2}],
        [],
        ["not a dict"],
        42,
    ])
    def test_unusable_shapes_return_none(self, value):
        assert _normalize_tool_arguments(value) is None


# ---------------------------------------------------------------------------
# execute_tool_loop
# ---------------------------------------------------------------------------

class TestExecuteToolLoop:
    def _client(self, responses):
        client = MagicMock()
        client.chat.completions.create.side_effect = responses
        return client

    # 1. Text tool call executed and fed back
    def test_text_tool_call_executed(self):
        tools, mocks = _make_tools("search_knowledge")
        tool_content = '{"name": "search_knowledge", "arguments": {"query": "CNA_Rules"}}'
        responses = [
            _make_response(content=tool_content, finish_reason="stop"),
            _make_response(content="Final answer", finish_reason="stop"),
        ]
        client = self._client(responses)
        result = execute_tool_loop(client, "m", [{"role": "user", "content": "q"}], tools)

        assert result == "Final answer"
        mocks["search_knowledge"].assert_called_once_with(query="CNA_Rules")
        # tool result message must be in messages seen by second call
        call_args = client.chat.completions.create.call_args_list
        second_messages = call_args[1][1]["messages"]
        tool_msgs = [m for m in second_messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "result_of_search_knowledge" in tool_msgs[0]["content"]

    # 2. Markdown-fenced text tool call
    def test_fenced_text_tool_call(self):
        tools, mocks = _make_tools("search_knowledge")
        fenced = '```json\n{"name": "search_knowledge", "arguments": {"query": "X"}}\n```'
        responses = [
            _make_response(content=fenced, finish_reason="stop"),
            _make_response(content="Done", finish_reason="stop"),
        ]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Done"
        mocks["search_knowledge"].assert_called_once_with(query="X")

    # 3. Prose-wrapped text tool call
    def test_prose_wrapped_text_tool_call(self):
        tools, mocks = _make_tools("search_knowledge")
        prose = 'Let me check. {"name": "search_knowledge", "arguments": {"query": "Z"}} Searching...'
        responses = [
            _make_response(content=prose, finish_reason="stop"),
            _make_response(content="Answer", finish_reason="stop"),
        ]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Answer"
        mocks["search_knowledge"].assert_called_once_with(query="Z")

    # 4. Inline JSON naming an unregistered tool is genuine output, not a call
    def test_unknown_tool_name_not_intercepted(self):
        tools, mocks = _make_tools("known_tool")
        content = '{"name": "nonexistent", "arguments": {}}'
        responses = [_make_response(content=content, finish_reason="stop")]
        msgs = []
        result = execute_tool_loop(self._client(responses), "m", msgs, tools)
        # The JSON is returned verbatim as the answer, not treated as a call.
        assert result == content
        mocks["known_tool"].assert_not_called()
        assert not [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]

    # 5. Plain text content passes through unchanged
    def test_plain_text_passes_through(self):
        tools, _ = _make_tools("some_tool")
        responses = [_make_response(content="Just a plain answer", finish_reason="stop")]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Just a plain answer"

    # 6. Tool execution error is fed back and loop continues
    def test_tool_execution_error_fed_back(self):
        tools = {"search_knowledge": (MagicMock(side_effect=ValueError("oops")), {})}
        content = '{"name": "search_knowledge", "arguments": {"query": "Q"}}'
        responses = [
            _make_response(content=content, finish_reason="stop"),
            _make_response(content="Final", finish_reason="stop"),
        ]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Final"
        call_args = self._client(responses).chat.completions.create.call_args_list
        # Verify the error was passed — check second call's messages
        # (we need to re-run since client above is a new mock)
        client = self._client(responses)
        msgs = [{"role": "user", "content": "q"}]
        result = execute_tool_loop(client, "m", msgs, tools)
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        assert any("Error" in m["content"] for m in tool_msgs)

    # 7. Safety cap forces a final answer instead of leaking the tool-call JSON
    def test_safety_cap(self):
        tools, mocks = _make_tools("search_knowledge")
        content = '{"name": "search_knowledge", "arguments": {"query": "Q"}}'
        # _MAX_TEXT_TOOL_CALLS executed rounds, then one more inline call that
        # can no longer run (budget spent) which triggers the forced answer.
        responses = [_make_response(content=content, finish_reason="stop")] * (
            _MAX_TEXT_TOOL_CALLS + 1
        ) + [_make_response(content="Forced final", finish_reason="stop")]
        msgs = []
        result = execute_tool_loop(self._client(responses), "m", msgs, tools)
        assert result == "Forced final"
        assert mocks["search_knowledge"].call_count == _MAX_TEXT_TOOL_CALLS
        # The model was told why its call could not run.
        user_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        assert any("maximum number of tool calls" in m["content"] for m in user_msgs)

    # 8. Non-tool JSON is not mistaken for a tool call
    def test_non_tool_json_not_mistaken(self):
        tools, _ = _make_tools("search_knowledge")
        cve = '{"title": "CVE-2024-1234", "description": "bad", "cvssv4_vector": "AV:N", "CWE": "79"}'
        responses = [_make_response(content=cve, finish_reason="stop")]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == cve

    # 8b. Genuine single-key JSON is returned as the answer, not run as a tool
    def test_genuine_single_key_json_not_mistaken(self):
        tools, mocks = _make_tools("search_knowledge")
        answer = '{"result": {"code": 200, "ok": true}}'
        responses = [_make_response(content=answer, finish_reason="stop")]
        msgs = []
        result = execute_tool_loop(self._client(responses), "m", msgs, tools)
        assert result == answer
        mocks["search_knowledge"].assert_not_called()
        assert not [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]

    # 9. Structural tool calls still work
    def test_structural_tool_calls_work(self):
        tools, mocks = _make_tools("search_knowledge")
        tc = _make_tool_call("search_knowledge", {"query": "struct"})
        responses = [
            _make_response(tool_calls=[tc], finish_reason="tool_calls"),
            _make_response(content="Final structural", finish_reason="stop"),
        ]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Final structural"
        mocks["search_knowledge"].assert_called_once_with(query="struct")

    # 10. A list-wrapped text tool call is executed, not leaked as the answer
    def test_list_wrapped_text_tool_call_executed(self):
        tools, mocks = _make_tools("search_knowledge")
        content = '{"name": "search_knowledge", "arguments": [{"query": "CNA_Rules"}]}'
        responses = [
            _make_response(content=content, finish_reason="stop"),
            _make_response(content="Final answer", finish_reason="stop"),
        ]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Final answer"
        mocks["search_knowledge"].assert_called_once_with(query="CNA_Rules")

    # 11. A list-wrapped structural tool call is executed
    def test_list_wrapped_structural_tool_call_executed(self):
        tools, mocks = _make_tools("search_knowledge")
        tc = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(
                name="search_knowledge",
                arguments='[{"query": "struct"}]',
            ),
        )
        responses = [
            _make_response(tool_calls=[tc], finish_reason="tool_calls"),
            _make_response(content="Final structural", finish_reason="stop"),
        ]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Final structural"
        mocks["search_knowledge"].assert_called_once_with(query="struct")

    # 12. Zero-argument structural tool calls tolerate null/empty arguments
    @pytest.mark.parametrize("raw", [None, "", "  ", "{}"])
    def test_structural_tool_call_without_arguments(self, raw):
        tools, mocks = _make_tools("ping")
        tc = SimpleNamespace(
            id="call_1", function=SimpleNamespace(name="ping", arguments=raw)
        )
        responses = [
            _make_response(tool_calls=[tc], finish_reason="tool_calls"),
            _make_response(content="Done", finish_reason="stop"),
        ]
        assert execute_tool_loop(self._client(responses), "m", [], tools) == "Done"
        mocks["ping"].assert_called_once_with()

    # 13. Genuinely unusable structural arguments become a tool error
    def test_structural_tool_call_invalid_arguments_reported(self):
        tools, mocks = _make_tools("search_knowledge")
        tc = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(
                name="search_knowledge", arguments='[{"a": 1}, {"b": 2}]'
            ),
        )
        responses = [
            _make_response(tool_calls=[tc], finish_reason="tool_calls"),
            _make_response(content="Recovered", finish_reason="stop"),
        ]
        msgs = []
        assert execute_tool_loop(self._client(responses), "m", msgs, tools) == "Recovered"
        mocks["search_knowledge"].assert_not_called()
        tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "must be a JSON object" in tool_msgs[0]["content"]

    # 14. A batched text tool call runs once per argument set
    def test_batched_text_tool_call_executed(self):
        tools, mocks = _make_tools("search_knowledge")
        content = (
            '{"search_knowledge": ['
            '{"query": "CNA Rules"}, '
            '{"query": "CVSS v4.0"}, '
            '{"query": "CWE-1242"}'
            "]}"
        )
        responses = [
            _make_response(content=content, finish_reason="stop"),
            _make_response(content="Final answer", finish_reason="stop"),
        ]
        client = self._client(responses)
        msgs = []
        assert execute_tool_loop(client, "m", msgs, tools) == "Final answer"

        assert mocks["search_knowledge"].call_count == 3
        assert [c.kwargs for c in mocks["search_knowledge"].call_args_list] == [
            {"query": "CNA Rules"},
            {"query": "CVSS v4.0"},
            {"query": "CWE-1242"},
        ]
        tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_msgs) == 3
        # Providers can reject duplicate ids for calls in the same turn.
        assert len({m["tool_call_id"] for m in tool_msgs}) == 3
        # The raw tool-call JSON must not survive as assistant content.
        assert not [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]

    # 15. A batch counts as one round against the text tool call cap
    def test_batch_counts_as_one_round(self):
        tools, mocks = _make_tools("search_knowledge")
        content = '{"search_knowledge": [{"query": "a"}, {"query": "b"}]}'
        # _MAX_TEXT_TOOL_CALLS batched rounds, then a forced final answer.
        responses = [_make_response(content=content, finish_reason="stop")] * (
            _MAX_TEXT_TOOL_CALLS
        ) + [_make_response(content="Forced final", finish_reason="stop")]
        result = execute_tool_loop(self._client(responses), "m", [], tools)
        assert result == "Forced final"
        assert mocks["search_knowledge"].call_count == _MAX_TEXT_TOOL_CALLS * 2

    # 16. Prose around a batched call is kept as assistant content
    def test_batched_call_strips_only_the_json(self):
        tools, _ = _make_tools("search_knowledge")
        content = 'Let me look these up. {"search_knowledge": [{"query": "a"}, {"query": "b"}]}'
        responses = [
            _make_response(content=content, finish_reason="stop"),
            _make_response(content="Done", finish_reason="stop"),
        ]
        msgs = []
        assert execute_tool_loop(self._client(responses), "m", msgs, tools) == "Done"
        assistant = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        assert assistant == [{"role": "assistant", "content": "Let me look these up."}]

    # 17. An unusable element voids the whole batch
    def test_partly_unusable_batch_not_executed(self):
        tools, mocks = _make_tools("search_knowledge")
        content = '{"search_knowledge": [{"query": "a"}, "oops"]}'
        responses = [_make_response(content=content, finish_reason="stop")]
        assert execute_tool_loop(self._client(responses), "m", [], tools) == content
        mocks["search_knowledge"].assert_not_called()

    # 18. None content is coerced to a string
    def test_none_content_returns_empty_string(self):
        tools, _ = _make_tools("some_tool")
        responses = [_make_response(content=None, finish_reason="stop")]
        assert execute_tool_loop(self._client(responses), "m", [], tools) == ""

    # 19. An empty inline tool result becomes an explicit "no results" message
    @pytest.mark.parametrize("empty", [None, "", "   "])
    def test_inline_empty_result_reported_as_no_results(self, empty):
        tools = {"search_knowledge": (MagicMock(return_value=empty), {})}
        content = '{"name": "search_knowledge", "arguments": {"query": "Q"}}'
        responses = [
            _make_response(content=content, finish_reason="stop"),
            _make_response(content="Final", finish_reason="stop"),
        ]
        msgs = []
        assert execute_tool_loop(self._client(responses), "m", msgs, tools) == "Final"
        tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "returned no results" in tool_msgs[0]["content"]

    # 20. An empty structural tool result becomes an explicit "no results" message
    def test_structural_empty_result_reported_as_no_results(self):
        tools = {"search_knowledge": (MagicMock(return_value=""), {})}
        tc = _make_tool_call("search_knowledge", {"query": "Q"})
        responses = [
            _make_response(tool_calls=[tc], finish_reason="tool_calls"),
            _make_response(content="Final", finish_reason="stop"),
        ]
        msgs = []
        assert execute_tool_loop(self._client(responses), "m", msgs, tools) == "Final"
        tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
        assert "returned no results" in tool_msgs[0]["content"]

    # 21. Tool failure feedback names the tool and instructs the model to proceed
    def test_tool_failure_message_is_actionable(self):
        tools = {"search_knowledge": (MagicMock(side_effect=ValueError("boom")), {})}
        content = '{"name": "search_knowledge", "arguments": {"query": "Q"}}'
        responses = [
            _make_response(content=content, finish_reason="stop"),
            _make_response(content="Final", finish_reason="stop"),
        ]
        msgs = []
        assert execute_tool_loop(self._client(responses), "m", msgs, tools) == "Final"
        tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
        assert "search_knowledge" in tool_msgs[0]["content"]
        assert "boom" in tool_msgs[0]["content"]
        assert "Proceed" in tool_msgs[0]["content"]


# ---------------------------------------------------------------------------
# max_iterations
# ---------------------------------------------------------------------------

class TestMaxIterations:
    def _runaway_client(self):
        """Client that keeps requesting a tool for as long as tools are offered.

        Mirrors a real endpoint: with no tools in the request, the model can
        only reply in text.
        """
        def _create(**kwargs):
            if "tools" in kwargs:
                return _make_response(
                    tool_calls=[_make_tool_call("looper", {})], finish_reason="tool_calls"
                )
            return _make_response(content="Forced final answer", finish_reason="stop")

        client = MagicMock()
        client.chat.completions.create.side_effect = _create
        return client

    def test_runaway_structural_loop_terminates(self):
        tools, mocks = _make_tools("looper")
        client = self._runaway_client()
        result = execute_tool_loop(client, "m", [], tools, max_iterations=3)

        assert result == "Forced final answer"
        assert mocks["looper"].call_count == 3
        # 3 tool rounds + 1 forced final call
        assert client.chat.completions.create.call_count == 4

    def test_final_call_omits_tools(self):
        tools, _ = _make_tools("looper")
        client = self._runaway_client()
        execute_tool_loop(client, "m", [], tools, max_iterations=2)

        calls = client.chat.completions.create.call_args_list
        assert all("tools" in c[1] for c in calls[:-1])
        assert "tools" not in calls[-1][1]

    def test_default_cap_applies(self):
        tools, mocks = _make_tools("looper")
        result = execute_tool_loop(self._runaway_client(), "m", [], tools)

        assert result == "Forced final answer"
        assert mocks["looper"].call_count == _MAX_ITERATIONS

    def test_inline_call_after_iterations_exhausted_forces_answer(self):
        """An inline call emitted once tools are withheld is not leaked."""
        tools, mocks = _make_tools("search_knowledge")
        inline = '{"name": "search_knowledge", "arguments": {"query": "Q"}}'

        def _create(**kwargs):
            # Keep emitting an inline tool call as text — even once tools are
            # withheld — until explicitly told to give a final answer.
            last = kwargs["messages"][-1] if kwargs["messages"] else {}
            if last.get("role") == "user" and "final answer" in str(last.get("content", "")):
                return _make_response(content="Forced final", finish_reason="stop")
            return _make_response(content=inline, finish_reason="stop")

        client = MagicMock()
        client.chat.completions.create.side_effect = _create
        msgs = []
        result = execute_tool_loop(client, "m", msgs, tools, max_iterations=2)

        assert result == "Forced final"
        user_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        assert any("maximum number of iterations" in m["content"] for m in user_msgs)

    def test_normal_completion_unaffected(self):
        """A loop that finishes early never hits the cap."""
        tools, mocks = _make_tools("search_knowledge")
        tc = _make_tool_call("search_knowledge", {"query": "q"})
        responses = [
            _make_response(tool_calls=[tc], finish_reason="tool_calls"),
            _make_response(content="Done", finish_reason="stop"),
        ]
        client = MagicMock()
        client.chat.completions.create.side_effect = responses
        assert execute_tool_loop(client, "m", [], tools, max_iterations=10) == "Done"
        assert client.chat.completions.create.call_count == 2
