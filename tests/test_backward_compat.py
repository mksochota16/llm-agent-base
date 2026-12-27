"""Pins the 0.3.6 interface: code written for it must keep working unchanged."""
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fakes import call, make_agent, text
from llm_agent_base import (
    AgentBase, AgentPipelineBase, LLMConnectionConfig, RunResult, StreamEvent,
    build_tool_schema, execute_tool_loop,
)


def _params(fn):
    return [
        (p.name, p.default) if p.default is not p.empty else p.name
        for p in inspect.signature(fn).parameters.values()
    ]


CONSTRUCTOR = [
    "self", "system_prompt", "llm_config",
    ("knowledge_folder_path", None), ("knowledge_index_dir", ".kb_index"),
    ("knowledge_top_k", 5), ("knowledge_min_score", None), ("auto_load_or_ingest", False),
    ("knowledge_search_tool", True), ("knowledge_file_tool", True),
    ("knowledge_file_max_chars", 20_000), ("temperature", None), ("response_format", None),
    ("max_iterations", 10), ("max_history_messages", None), ("debug", False),
    ("embedding_llm_config", None), ("attachment_budget_chars", None),
]


def test_constructor_only_grows_at_the_end():
    params = _params(AgentBase.__init__)
    assert params[:len(CONSTRUCTOR)] == CONSTRUCTOR
    assert all(isinstance(p, tuple) for p in params[len(CONSTRUCTOR):])


def test_0_4_0_interface():
    added = [("hooks", None), ("output_type", None), ("output_retries", 2), ("approval_handler", None)]
    start = len(CONSTRUCTOR)
    assert _params(AgentBase.__init__)[start:start + len(added)] == added
    for prefix, suffix in [("", "_detailed"), ("", "_stream"), ("a", ""), ("a", "_detailed"), ("a", "_stream")]:
        for name in ("run", "chat"):
            params = _params(getattr(AgentBase, f"{prefix}{name}{suffix}"))
            assert params[2:] == [("files", None), ("extra_tools", None)]
    for name in ("ask_detailed", "aask", "aask_detailed"):
        assert _params(getattr(AgentBase, name)) == ["self", "prompt", ("files", None)]
    assert _params(AgentBase.as_tool)[:3] == ["self", "name", "description"]
    assert [f for f in vars(RunResult(text="x"))][:6] == [
        "text", "stop_reason", "usage", "tool_calls", "llm_calls", "parsed",
    ]
    assert [f for f in StreamEvent("text").__dict__][:5] == ["type", "text", "call", "record", "result"]


def test_method_signatures():
    assert _params(AgentBase.run) == ["self", "prompt", ("files", None), ("extra_tools", None)]
    assert _params(AgentBase.chat) == ["self", "message", ("files", None), ("extra_tools", None)]
    assert _params(AgentBase.ask) == ["self", "prompt", ("files", None)]
    assert _params(AgentBase.register_tool) == ["self", "fn"]
    assert _params(execute_tool_loop) == [
        "client", "model", "messages", "tools", ("debug", False), ("temperature", None),
        ("response_format", None), ("max_iterations", 10),
    ]
    fields = _params(LLMConnectionConfig)
    assert fields[:6] == [
        "model", ("base_url", "https://openrouter.ai/api/v1"), ("api_key", None),
        ("embedding_model", "openai/text-embedding-3-small"), ("max_retries", 3), ("timeout", None),
    ]


@pytest.mark.parametrize("method", ["run", "chat", "ask"])
def test_default_request_is_unchanged(llm, method):
    llm.responses = [text("answer")]
    result = getattr(make_agent(), method)("hi")
    assert type(result) is str and result == "answer"
    assert llm.requests == [{
        "model": "m",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}],
    }]


def test_tool_round_trip_request_is_unchanged(llm):
    def shout(word: str) -> str:
        """Shout."""
        return word.upper()

    request = call(("shout", {"word": "a"}))
    llm.responses = [request, text("done")]
    agent = make_agent(temperature=0.5, response_format={"type": "json_object"})
    assert agent.register_tool(shout) is shout
    assert agent.run("hi") == "done"
    assert llm.requests[1] == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hi"},
            request.choices[0].message,
            {"role": "tool", "tool_call_id": "call_0", "content": "A"},
        ],
        "tools": [build_tool_schema(shout)],
        "temperature": 0.5,
        "response_format": {"type": "json_object"},
    }


def test_execute_tool_loop_appends_to_callers_messages(llm):
    llm.responses = [call(("t", {})), text("done")]
    client = SimpleNamespace(chat=SimpleNamespace(completions=llm))
    messages = [{"role": "user", "content": "hi"}]
    assert execute_tool_loop(client, "m", messages, {"t": (lambda: "x", {})}) == "done"
    assert messages[-1] == {"role": "tool", "tool_call_id": "call_0", "content": "x"}


def test_subclass_overrides_are_honoured(llm):
    class Custom(AgentBase):
        def run(self, prompt, files=None):  # signature from before extra_tools
            return "<" + super().run(prompt, files) + ">"

        def retrieve_knowledge(self, query):
            return [SimpleNamespace(source="src", text="fact")]

    llm.responses = [text("one"), text("two")]
    config = LLMConnectionConfig(model="m", api_key="k")
    assert AgentPipelineBase([Custom("s", config), Custom("s", config)]).run("hi") == "<two>"
    assert llm.requests[0]["messages"][0]["content"] == "s\n\n<context>\n[src]\nfact\n</context>"
    assert llm.requests[1]["messages"][1]["content"] == "<one>"


@pytest.mark.parametrize("method", ["run", "chat", "ask"])
def test_magicmock_clients_still_work(monkeypatch, method):
    """Downstream tests commonly stub the client with a bare MagicMock."""
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")
    ]
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: client)
    assert getattr(make_agent(), method)("hi") == "ok"
