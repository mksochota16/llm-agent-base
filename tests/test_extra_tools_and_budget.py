"""Tests for per-call extra_tools and the attachment_budget_chars guard."""
import base64
import json
from types import SimpleNamespace

import pytest

from llm_agent_base import AgentBase, LLMConnectionConfig, build_tool_schema
from llm_agent_base import agent_base
from llm_agent_base.agent_base import _build_user_content


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeCompletions:
    """Replays scripted responses; snapshots the kwargs of every request."""

    def __init__(self):
        self.responses: list = []
        self.requests: list[dict] = []

    def create(self, **kwargs):
        # The loop mutates `messages` in place, so copy it at request time.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)

    def tool_names(self, index: int) -> list[str]:
        return [t["function"]["name"] for t in self.requests[index].get("tools", [])]


def _text(content):
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def _call(name, **arguments):
    fn = SimpleNamespace(name=name, arguments=json.dumps(arguments))
    msg = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="call_1", function=fn)])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")])


@pytest.fixture
def fake(monkeypatch):
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: client)
    return completions


def _agent(**kwargs):
    return AgentBase(
        system_prompt="s",
        llm_config=LLMConnectionConfig(model="m", api_key="k"),
        **kwargs,
    )


def search_attachments(query: str) -> str:
    """Search this run's attachments."""
    return f"found {query}"


def base_tool() -> str:
    """A tool registered on the instance."""
    return "base"


EXTRA = {"search_attachments": (search_attachments, build_tool_schema(search_attachments))}


def _expected(name, head, tail, total):
    omitted = total - len(head) - len(tail)
    return (
        f"[{name}]\n{head}\n"
        f"[... FILE '{name}' TRUNCATED BY llm-agent-base: kept the first {len(head)} "
        f"and last {len(tail)} of {total} characters; {omitted} middle characters omitted ...]"
        f"\n{tail}"
    )


# ---------------------------------------------------------------------------
# extra_tools
# ---------------------------------------------------------------------------

class TestExtraTools:
    @pytest.mark.parametrize("method", ["run", "chat"])
    def test_merged_into_loop(self, fake, method):
        fake.responses = [_call("search_attachments", query="x"), _text("done")]
        agent = _agent()
        agent.register_tool(base_tool)

        assert getattr(agent, method)("hi", extra_tools=EXTRA) == "done"
        assert fake.tool_names(0) == ["base_tool", "search_attachments"]
        assert fake.requests[1]["messages"][-1]["content"] == "found x"

    @pytest.mark.parametrize("method", ["run", "chat"])
    def test_do_not_persist(self, fake, method):
        fake.responses = [_text("a"), _text("b")]
        agent = _agent()
        agent.register_tool(base_tool)
        extra = dict(EXTRA)

        getattr(agent, method)("one", extra_tools=extra)
        getattr(agent, method)("two")
        assert fake.tool_names(1) == ["base_tool"]
        assert extra == EXTRA  # caller's dict is not modified either

    @pytest.mark.parametrize("method", ["run", "chat"])
    def test_collision_with_registered_tool_raises(self, fake, method):
        agent = _agent()
        agent.register_tool(search_attachments)
        with pytest.raises(ValueError, match="search_attachments"):
            getattr(agent, method)("hi", extra_tools=EXTRA)
        assert fake.requests == []
        assert agent._conversation_messages == []

    def test_collision_with_knowledge_tool_raises_before_retrieval(self, fake, tmp_path):
        # The fake client has no embeddings endpoint, so any retrieval would
        # fail with something other than ValueError.
        agent = _agent(knowledge_folder_path=str(tmp_path), knowledge_index_dir=str(tmp_path / "idx"))
        with pytest.raises(ValueError, match="search_knowledge"):
            agent.run("hi", extra_tools={"search_knowledge": EXTRA["search_attachments"]})

    def test_chat_history_stays_clean(self, fake):
        fake.responses = [_call("search_attachments", query="x"), _text("done")]
        agent = _agent()
        agent.chat("hi", extra_tools=EXTRA)
        assert agent._conversation_messages == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "done"},
        ]


# ---------------------------------------------------------------------------
# attachment_budget_chars
# ---------------------------------------------------------------------------

class TestBuildUserContent:
    def test_default_unchanged(self, tmp_path):
        (tmp_path / "a.txt").write_text("x" * 5000)
        (tmp_path / "b.md").write_text("one\ntwo\n\nthree\n")
        (tmp_path / "c.png").write_bytes(b"\x89PNG data")
        files = [str(tmp_path / n) for n in ("a.txt", "b.md", "c.png")]
        encoded = base64.b64encode(b"\x89PNG data").decode()

        assert _build_user_content("p", files) == [
            {"type": "text", "text": "p"},
            {"type": "text", "text": "[a.txt]\n" + "x" * 5000},
            {"type": "text", "text": "[b.md]\none\ntwo\n\nthree\n"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]
        assert _build_user_content("p", None, 1) == "p"

    @pytest.mark.parametrize("budget, head, tail", [
        (6, "012", "789"),
        (5, "012", "89"),  # odd budget: the extra character goes to the head
        (1, "0", ""),      # a naive text[-0:] would return the whole file
    ])
    def test_truncates_text(self, tmp_path, budget, head, tail):
        path = tmp_path / "big.txt"
        path.write_text("0123456789")
        parts = _build_user_content("p", [str(path)], budget)
        assert parts[1]["text"] == _expected("big.txt", head, tail, 10)

    def test_truncates_pdf(self, tmp_path, monkeypatch):
        monkeypatch.setattr(agent_base, "_read_file_as_text", lambda path: "0123456789")
        parts = _build_user_content("p", [str(tmp_path / "big.pdf")], 4)
        assert parts[1]["text"] == _expected("big.pdf", "01", "89", 10)

    def test_at_budget_files_and_images_untouched(self, tmp_path):
        (tmp_path / "a.txt").write_text("0123456789")
        (tmp_path / "b.txt").write_text("9876543210")  # budget is per file
        (tmp_path / "c.png").write_bytes(b"z" * 500)
        files = [str(tmp_path / n) for n in ("a.txt", "b.txt", "c.png")]
        assert _build_user_content("p", files, 10) == _build_user_content("p", files)


class TestAttachmentBudget:
    @pytest.mark.parametrize("method", ["ask", "run", "chat"])
    def test_applied_by_every_call_method(self, fake, tmp_path, method):
        path = tmp_path / "big.txt"
        path.write_text("0123456789")
        fake.responses = [_text("ok")]
        getattr(_agent(attachment_budget_chars=4), method)("p", files=[str(path)])
        sent = fake.requests[0]["messages"][-1]["content"][1]["text"]
        assert sent == _expected("big.txt", "01", "89", 10)

    @pytest.mark.parametrize("budget", [0, -5])
    def test_rejects_bad_budget(self, fake, budget):
        with pytest.raises(ValueError, match="attachment_budget_chars"):
            _agent(attachment_budget_chars=budget)
