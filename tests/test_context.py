"""Tests for ContextPolicy: compaction of long conversations."""
import random
from types import SimpleNamespace

import pytest

from fakes import FakeCompletions, call, make_agent, text, usage
from llm_agent_base import AgentHooks, ContextPolicy, LLMConnectionConfig
from llm_agent_base.context import find_regions
from llm_agent_base.state import message_to_dict

BIG = "x" * 4000  # about 1000 tokens


def _agent(size=4000, **kwargs):
    agent = make_agent(**kwargs)

    @agent.register_tool
    def fetch(n: int):
        return f"{n}:" + "x" * size
    return agent


def _fetches(count):
    return [call(("fetch", {"n": n})) for n in range(count)]


def _contents(request):
    return [message_to_dict(m).get("content") for m in request["messages"]]


def _assert_valid(messages):
    """Every tool result must follow the request it answers, and vice versa."""
    open_ids = []
    for message in map(message_to_dict, messages):
        if message.get("role") == "tool":
            assert message["tool_call_id"] in open_ids
            open_ids.remove(message["tool_call_id"])
        else:
            assert not open_ids
            open_ids = [c["id"] for c in message.get("tool_calls") or []]
    assert not open_ids


def test_nothing_happens_below_the_limit(llm):
    llm.responses = _fetches(3) + [text("ok")]
    _agent(context=ContextPolicy(max_tokens=100_000)).run("hi")
    with_policy, llm.requests = llm.requests, []
    llm.responses = _fetches(3) + [text("ok")]
    _agent().run("hi")
    assert [_contents(r) for r in with_policy] == [_contents(r) for r in llm.requests]


def test_old_tool_results_are_shortened_first(llm):
    llm.responses = _fetches(4) + [text("ok")]
    policy = ContextPolicy(max_tokens=2500, keep_recent=2, max_tool_result_chars=100)
    result = _agent(context=policy).run_detailed("hi")
    assert result.llm_calls == 5  # no summary was needed
    results = [c for c in _contents(llm.requests[-1])[2:] if c]
    # Shortening the first two made enough room, so the third was left alone.
    assert [len(c) < 200 for c in results] == [True, True, False, False]
    assert results[0].startswith("0:xxx") and "removed to save space" in results[0]
    _assert_valid(llm.requests[-1]["messages"])


def test_work_is_summarised_when_shortening_is_not_enough(llm):
    policy = ContextPolicy(max_tokens=2500, keep_recent=2, max_tool_result_chars=4000)
    # Three results fit, so the summary is due before the fourth is judged.
    llm.responses = _fetches(3) + [text("SUMMARY", usage=usage(7, 3)), text("ok")]
    result = _agent(context=policy).run_detailed("the task")

    summary_request, final = llm.requests[3:]
    assert "tools" not in summary_request
    assert "fetch({\"n\": 0})" in summary_request["messages"][1]["content"]
    contents = _contents(final)
    assert contents[:4] == ["s", "the task", "Summary of my work so far:\nSUMMARY", "Continue from there."]
    assert contents[-1].startswith("2:")  # the latest result is untouched
    _assert_valid(final["messages"])
    assert (result.text, result.llm_calls, result.usage.prompt_tokens >= 7) == ("ok", 5, True)


def test_reported_usage_triggers_compaction(llm):
    """The provider's count wins over the estimate, which sees only small texts."""
    llm.responses = [
        call(("fetch", {"n": 0}), usage=usage(10, 1)), call(("fetch", {"n": 1}), usage=usage(5000, 1)),
        text("SUMMARY"), text("ok"),
    ]
    _agent(size=2000, context=ContextPolicy(3000, 1, 2000)).run("hi")
    assert any("SUMMARY" in (c or "") for c in _contents(llm.requests[-1]))


def test_chat_history_is_compacted_and_stays_compacted(llm):
    agent = _agent(context=ContextPolicy(max_tokens=1500, keep_recent=2))
    llm.responses = [text(BIG), text(BIG), text("SUMMARY"), text("three"), text("four")]
    for message in ("one", "two", "three?"):
        agent.chat(message)
    expected = ["Summarize our conversation so far.", "SUMMARY", "two", BIG, "three?", "three"]
    assert [m["content"] for m in agent._conversation_messages] == expected
    roles = [m["role"] for m in agent._conversation_messages]
    assert roles == ["user", "assistant"] * 3
    agent.chat("four?")  # small enough again: no further summary
    assert _contents(llm.requests[-1])[1:-1] == expected


def test_failed_chat_does_not_change_history(llm):
    agent = _agent(context=ContextPolicy(max_tokens=1500, keep_recent=2))
    llm.responses = [text(BIG), text(BIG), text("SUMMARY")]
    agent.chat("one")
    agent.chat("two")
    before = list(agent._conversation_messages)
    with pytest.raises(IndexError):  # the script has no answer left
        agent.chat("three")
    assert agent._conversation_messages == before


@pytest.mark.parametrize("bad", ["empty", "error"])
def test_failed_summary_does_not_stop_the_run(llm, bad):
    def summarizer(_):
        asked.append(1)
        if bad == "error":
            raise RuntimeError("down")
        return "  "

    asked = []
    llm.responses = _fetches(5) + [text("ok")]
    policy = ContextPolicy(2500, keep_recent=2, max_tool_result_chars=4000, summarizer=summarizer)
    assert _agent(context=policy).run("hi") == "ok"
    assert asked == [1]


def test_summarizer_function(llm):
    policy = ContextPolicy(2500, 2, 4000, summarizer=lambda record: f"{len(record) > 4000}")
    llm.responses = _fetches(3) + [text("ok")]
    assert _agent(context=policy).run_detailed("hi").llm_calls == 4
    assert "Summary of my work so far:\nTrue" in _contents(llm.requests[-1])


def test_summarizer_connection(llm, monkeypatch):
    main, side = SimpleNamespace(completions=llm), FakeCompletions()
    clients = {"m": SimpleNamespace(chat=main), "cheap": SimpleNamespace(chat=SimpleNamespace(completions=side))}
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: clients[self.model])
    side.responses = [text("SUMMARY")]
    llm.responses = _fetches(3) + [text("ok")]
    policy = ContextPolicy(2500, 2, 4000, summarizer=LLMConnectionConfig(model="cheap", api_key="k"))
    assert _agent(context=policy).run("hi") == "ok"
    assert (side.requests[0]["model"], len(llm.requests)) == ("cheap", 4)


def test_hook_can_still_abort_during_a_summary(llm):
    class Stop(AgentHooks):
        def on_llm_start(self, messages):
            if "compress the record" in str(messages[0]):
                raise RuntimeError("stop")

    llm.responses = _fetches(3) + [text("SUMMARY"), text("ok")]
    with pytest.raises(RuntimeError, match="stop"):
        _agent(context=ContextPolicy(2500, 2, 4000), hooks=Stop()).run("hi")


def test_attachments_in_old_turns_are_described(llm, tmp_path):
    (tmp_path / "i.png").write_bytes(b"z" * 10)
    records = []
    policy = ContextPolicy(1500, keep_recent=0, summarizer=lambda r: records.append(r) or "S")
    agent = _agent(context=policy)
    llm.responses = [text(BIG), text(BIG), text("ok")]
    agent.chat("look", files=[str(tmp_path / "i.png")])
    agent.chat("more")
    agent.chat("last")
    assert "[image]" in records[0] and "base64" not in "".join(records)


def test_a_summary_is_not_summarised_again_on_its_own(llm):
    """When recent messages alone exceed the limit, more summaries cannot help."""
    asked = []
    policy = ContextPolicy(500, 2, 4000, summarizer=lambda r: asked.append(1) or "S" * 400)
    agent = _agent(context=policy)
    llm.responses = [text(BIG), call(("fetch", {"n": 0})), text("ok")]
    agent.chat("one")
    agent.chat("two")
    assert asked == [1]


@pytest.mark.parametrize("seed", range(200))
def test_random_histories_stay_valid(seed):
    rng = random.Random(seed)
    messages, ids = [{"role": "system", "content": "s"}], iter(range(1000))
    for _ in range(rng.randrange(4)):
        messages += [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    user_index = len(messages)
    messages.append({"role": "user", "content": "task"})
    for _ in range(rng.randrange(6)):
        calls = [str(next(ids)) for _ in range(rng.randrange(4))]
        messages.append({"role": "assistant", "content": "a", "tool_calls": [{"id": i} for i in calls]})
        messages += [{"role": "tool", "tool_call_id": i, "content": "r"} for i in calls]
        if not calls:
            messages.append({"role": "user", "content": "fix it"})
    keep = rng.randrange(10)
    regions = find_regions(messages, user_index, keep)

    kept = list(messages)
    del kept[regions.work]
    del kept[regions.history]
    _assert_valid(kept)
    assert kept[0] is messages[0] and any(m is messages[user_index] for m in kept)
    if keep:
        assert all(any(m is k for k in kept) for m in messages[-keep:])
    remaining = messages[regions.history.stop:user_index]
    assert not remaining or remaining[0]["role"] == "user"
    assert regions.history.start <= regions.history.stop <= user_index < regions.work.start <= regions.work.stop


@pytest.mark.parametrize("kwargs", [{"max_tokens": 0}, {"max_tokens": 1, "keep_recent": -1},
                                    {"max_tokens": 1, "max_tool_result_chars": -1}])
def test_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        ContextPolicy(**kwargs)
