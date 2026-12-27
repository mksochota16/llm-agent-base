"""Tests for checkpoints, pausing for approval and resuming."""
import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from fakes import call, make_agent, text, usage
from llm_agent_base import (
    PAUSE, AgentHooks, LLMConnectionConfig, RunPaused, RunState, requires_approval,
)

INLINE = '{"note": {"n": 3}}'


class Crash(BaseException):
    """Stands in for the process dying."""


@pytest.fixture
def ran():
    return []


def _agent(ran, **kwargs):
    agent = make_agent(**kwargs)

    @agent.register_tool
    def note(n: int):
        ran.append(n)
        return f"noted {n}"

    @agent.register_tool
    @requires_approval
    def pay(amount: int):
        ran.append(f"paid {amount}")
        return "paid"
    return agent


def _deny(_):
    return False


def _plain(message):
    return json.loads(json.dumps(message, default=lambda o: {
        "role": "assistant", **{k: v for k, v in vars(o).items()}
    } if hasattr(o, "tool_calls") else {"type": "function", **vars(o)} if hasattr(o, "function") else vars(o)))


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

SCRIPT = [
    call(("note", {"n": 1}), ("note", {"n": 2}), usage=usage(5, 5)),
    text(INLINE, usage=usage(5, 5)), text("bad", usage=usage(5, 5)), text("7", usage=usage(5, 5)),
]


def _run_until(llm, ran, stop_at, method="run"):
    """Run the script, dying in checkpoint number ``stop_at``; return saved JSON."""
    saved = []

    def checkpoint(state):
        saved.append(state.to_json())
        if len(saved) == stop_at:
            raise Crash

    llm.responses = list(SCRIPT)
    agent = _agent(ran, approval_handler=_deny, checkpoint=checkpoint, output_type=int)
    try:
        return getattr(agent, f"{method}_detailed")("hi"), saved
    except Crash:
        return None, saved


@pytest.mark.parametrize("method", ["run", "chat"])
def test_resume_from_every_checkpoint(llm, ran, method):
    reference, saved = _run_until(llm, ran, None, method)
    # 1 response + 2 tools x 2, 1 inline response + 1 tool x 2, 1 correction
    assert (len(saved), ran, reference.parsed) == (9, [1, 2, 3], 7)
    final_messages = [_plain(m) for m in llm.requests[-1]["messages"]]

    for stop_at in range(1, len(saved) + 1):
        ran.clear()
        _, saved = _run_until(llm, ran, stop_at, method)
        state = RunState.from_json(saved[-1])
        agent = _agent(ran, approval_handler=_deny, output_type=int)
        result = agent.resume(state, rerun_interrupted=True)
        assert ran == [1, 2, 3]
        assert (result.parsed, result.stop_reason) == (7, "completed")
        assert result.llm_calls == reference.llm_calls and result.usage == reference.usage
        assert [(r.name, r.result) for r in result.tool_calls] == [
            (r.name, r.result) for r in reference.tool_calls
        ]
        assert [_plain(m) for m in llm.requests[-1]["messages"]] == final_messages
        history = [m["content"] for m in agent._conversation_messages]
        assert history == (["hi", "7"] if method == "chat" else [])


def test_interrupted_tool_is_not_repeated_by_default(llm, ran):
    _, saved = _run_until(llm, ran, 2)  # right before the first tool starts
    result = _agent(ran, approval_handler=_deny, output_type=int).resume(RunState.from_json(saved[-1]))
    assert ran == [2, 3]
    assert result.tool_calls[0].status == "error"
    assert "outcome is unknown" in result.tool_calls[0].result


def test_checkpoint_states_do_not_change_afterwards(llm, ran):
    states = []
    llm.responses = [call(("note", {"n": 1})), text("ok")]
    _agent(ran, approval_handler=_deny, checkpoint=states.append).run("hi")
    assert [len(s.messages) for s in states] == [3, 3, 4]
    assert [[c.status for c in s.pending] for s in states] == [["waiting"], ["started"], []]


def test_failing_checkpoint_aborts(llm, ran):
    def checkpoint(_):
        raise OSError("disk full")

    llm.responses = [call(("note", {"n": 1}))]
    with pytest.raises(OSError):
        _agent(ran, approval_handler=_deny, checkpoint=checkpoint).run("hi")
    assert ran == []


def test_async_checkpoint(llm, ran, monkeypatch):
    saved = []

    async def checkpoint(state):
        saved.append(state)

    async def create(**kwargs):
        return llm.create(**kwargs)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(LLMConnectionConfig, "build_async_client", lambda self: client)
    llm.responses = [call(("note", {"n": 1})), text("ok")]
    assert asyncio.run(_agent(ran, approval_handler=_deny, checkpoint=checkpoint).arun("hi")) == "ok"
    assert len(saved) == 3


# ---------------------------------------------------------------------------
# Pausing for approval
# ---------------------------------------------------------------------------

BATCH = call(("note", {"n": 1}), ("pay", {"amount": 5}), ("note", {"n": 2}))


def _pause(_):
    return PAUSE


@pytest.mark.parametrize("method", ["run", "chat"])
@pytest.mark.parametrize("verdict, expected", [
    (True, ([1, "paid 5", 2], "ok")), (False, ([1, 2], "denied")), ("too much", ([1, 2], "denied")),
    (1, ([1, 2], "denied")), (None, ([1, 2], "denied")),
])
def test_pause_and_decide(llm, ran, method, verdict, expected):
    llm.responses = [BATCH, text("done")]
    paused = getattr(_agent(ran, approval_handler=_pause), f"{method}_detailed")("hi")
    assert (paused.stop_reason, paused.text, ran, len(llm.requests)) == ("paused", "", [1], 1)

    state = RunState.from_json(paused.state.to_json())
    [waiting] = state.awaiting_approval
    assert (waiting.name, waiting.arguments) == ("pay", {"amount": 5})

    agent = _agent(ran, approval_handler=_pause)
    result = agent.resume(state, {waiting.id: verdict})
    assert (ran, result.tool_calls[1].status, result.text) == (*expected, "done")
    assert result.stop_reason == "completed"
    if verdict == "too much":
        assert "too much" in result.tool_calls[1].result
    assert len(agent._conversation_messages) == (2 if method == "chat" else 0)


def test_text_methods_raise_when_paused(llm, ran):
    llm.responses = [BATCH, BATCH]
    agent = _agent(ran, approval_handler=_pause)
    for method in (agent.run, agent.chat):
        with pytest.raises(RunPaused, match="pay") as info:
            method("hi")
        assert info.value.state.awaiting_approval
    assert agent._conversation_messages == []


def test_undecided_call_goes_back_to_the_handler(llm, ran):
    llm.responses = [BATCH, text("done")]
    agent = _agent(ran, approval_handler=_pause)
    state = agent.run_detailed("hi").state
    again = agent.resume(state)
    assert again.stop_reason == "paused" and ran == [1]
    assert agent.resume(again.state, {"call_1": True}).text == "done"
    assert ran == [1, "paid 5", 2]


def test_state_can_be_resumed_more_than_once(llm, ran):
    agent = _agent(ran, approval_handler=_pause)
    llm.responses = [BATCH, text("a"), text("b")]
    state = agent.run_detailed("hi").state
    assert [agent.resume(state, {"call_1": False}).text for _ in range(2)] == ["a", "b"]


def test_repeated_call_ids_need_separate_decisions(llm, ran):
    batch = call(("pay", {"amount": 1}), ("pay", {"amount": 2}))
    for tool_call in batch.choices[0].message.tool_calls:
        tool_call.id = "same"
    llm.responses = [batch, text("done")]
    agent = _agent(ran, approval_handler=_pause)
    first = agent.run_detailed("hi").state
    second = agent.resume(first, {first.awaiting_approval[0].id: True})
    assert (second.stop_reason, ran) == ("paused", ["paid 1"])
    ids = [first.pending[0].id, second.state.awaiting_approval[0].id]
    assert ids[0] != ids[1]
    agent.resume(second.state, {ids[1]: False})
    assert [m["tool_call_id"] for m in llm.requests[-1]["messages"][3:]] == ["same", "same"]


def test_pause_in_a_delegated_task_is_a_denial(llm, ran):
    lead = make_agent()
    lead.register_tool(_agent(ran, approval_handler=_pause).as_tool("payer", "Pays."))
    llm.responses = [
        call(("payer", {"task": "t"})), call(("pay", {"amount": 5})), text("could not"), text("sorry"),
    ]
    assert lead.run("hi") == "sorry"
    assert ran == [] and "delegated task" in llm.requests[2]["messages"][-1]["content"]


def test_events_and_hooks_stay_paired(llm, ran):
    log = []

    class Recorder(AgentHooks):
        def on_tool_start(self, tool_call):
            log.append(tool_call.name)

        def on_tool_end(self, record):
            log.append(record.status)

    agent = _agent(ran, approval_handler=_pause, hooks=Recorder())
    llm.responses = [BATCH, text("done")]
    state = agent.run_detailed("hi").state
    assert log == ["note", "ok", "pay"]
    log.clear()
    agent.resume(state, {"call_1": True})
    assert log == ["pay", "ok", "note", "ok"]


# ---------------------------------------------------------------------------
# Refusing to resume
# ---------------------------------------------------------------------------

def test_resume_validation(llm, ran):
    llm.responses = [text("one"), BATCH, text("other"), text("done")]
    agent = _agent(ran, approval_handler=_pause)
    agent.chat("first")
    state = agent.chat_detailed("hi").state

    with pytest.raises(ValueError, match="no call with id 'nope'"):
        agent.resume(state, {"nope": True})
    with pytest.raises(ValueError, match="does not have.*note"):
        make_agent().resume(state)
    agent.chat("moved on")
    with pytest.raises(ValueError, match="conversation has changed"):
        agent.resume(state, {"call_1": False})

    fresh = _agent(ran, approval_handler=_pause)
    fresh.resume(state, {"call_1": False})  # history restored from the state
    assert [m["content"] for m in fresh._conversation_messages] == ["first", "one", "hi", "done"]


def test_unknown_format_version():
    with pytest.raises(ValueError, match="version 99"):
        RunState.from_json('{"version": 99}')


def test_limits_carry_over(llm, ran):
    from llm_agent_base import RunLimits
    limits = RunLimits(max_total_tokens=10)
    batch = call(("pay", {"amount": 5}), usage=usage(9, 1))
    llm.responses = [batch, text("done")]
    agent = _agent(ran, approval_handler=_pause, limits=limits)
    result = agent.resume(agent.run_detailed("hi").state, {"call_0": True})
    assert result.stop_reason == "token_limit"


def test_resume_in_another_process(llm, ran, tmp_path):
    llm.responses = [BATCH]
    paused = _agent(ran, approval_handler=_pause).run_detailed("hi")
    (tmp_path / "state.json").write_text(paused.state.to_json(), encoding="utf-8")
    script = """
import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]
from types import SimpleNamespace
from fakes import FakeCompletions, text
from llm_agent_base import LLMConnectionConfig, RunState
from test_resume import _agent, _pause
llm = FakeCompletions(); llm.responses = [text("done")]
LLMConnectionConfig.build_client = lambda self: SimpleNamespace(chat=SimpleNamespace(completions=llm))
ran = []
state = RunState.from_json(open(sys.argv[3], encoding="utf-8").read())
print(_agent(ran, approval_handler=_pause).resume(state, {"call_1": True}).text, ran)
"""
    from pathlib import Path
    tests = Path(__file__).parent
    done = subprocess.run(
        [sys.executable, "-c", script, str(tests), str(tests.parent), str(tmp_path / "state.json")],
        capture_output=True, text=True, timeout=60,
    )
    assert done.stdout.strip() == "done ['paid 5', 2]", done.stderr
