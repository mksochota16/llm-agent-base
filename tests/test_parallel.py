"""Tests for parallel tool calls and teams of agents."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from fakes import call, make_agent, text, usage
from llm_agent_base import (
    PAUSE, AgentHooks, LLMConnectionConfig, RunLimits, requires_approval, run_alone,
)

both = pytest.mark.parametrize("mode", ["sync", "async"])


@pytest.fixture(autouse=True)
def async_client(llm, monkeypatch):
    async def create(**kwargs):
        return llm.create(**kwargs)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(LLMConnectionConfig, "build_async_client", lambda self: client)


def _run(agent, mode, **kwargs):
    if mode == "sync":
        return agent.run_detailed("hi", **kwargs)
    return asyncio.run(agent.arun_detailed("hi", **kwargs))


def _calls(name, count):
    return call(*((name, {"n": n}) for n in range(count)))


class Gauge:
    """Tracks how many calls are inside at the same time."""

    def __init__(self):
        self.lock, self.now, self.peak = threading.Lock(), 0, 0

    def __enter__(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def __exit__(self, *_):
        with self.lock:
            self.now -= 1


@both
def test_calls_overlap_and_results_keep_their_order(llm, mode):
    # Each call waits for the other two, so this only passes if all overlap.
    barrier = threading.Barrier(3, timeout=10)
    agent = make_agent(max_parallel_tools=3)

    @agent.register_tool
    def work(n: int):
        barrier.wait()
        time.sleep(0.02 * (3 - n))  # finish in reverse
        return n

    llm.responses = [_calls("work", 3), text("ok")]
    result = _run(agent, mode)
    assert [r.result for r in result.tool_calls] == ["0", "1", "2"]
    assert [m["content"] for m in llm.requests[1]["messages"][-3:]] == ["0", "1", "2"]


def test_async_tools_overlap(llm):
    agent = make_agent(max_parallel_tools=2)
    inside = []

    @agent.register_tool
    async def work(n: int):
        inside.append(n)
        while len(inside) < 2:
            await asyncio.sleep(0)
        return n

    async def main():
        return await asyncio.wait_for(agent.arun("hi"), 10)

    llm.responses = [_calls("work", 2), text("ok")]
    assert asyncio.run(main()) == "ok"


@both
@pytest.mark.parametrize("limit", [1, 2])
def test_never_more_than_the_limit(llm, mode, limit):
    gauge = Gauge()
    agent = make_agent(max_parallel_tools=limit)

    @agent.register_tool
    def work(n: int):
        with gauge:
            time.sleep(0.01)

    llm.responses = [_calls("work", 6), text("ok")]
    _run(agent, mode)
    assert gauge.peak == limit


def test_default_is_sequential_on_the_calling_thread(llm):
    threads = []
    agent = make_agent()

    @agent.register_tool
    def work(n: int):
        threads.append(threading.current_thread())

    llm.responses = [_calls("work", 3), text("ok")]
    agent.run("hi")
    assert set(threads) == {threading.current_thread()}


@both
def test_run_alone(llm, mode):
    gauge, alone_with = Gauge(), []
    agent = make_agent(max_parallel_tools=4)

    @agent.register_tool
    def work(n: int):
        with gauge:
            time.sleep(0.01)

    @agent.register_tool
    @run_alone
    def migrate(n: int):
        with gauge:
            time.sleep(0.01)
            alone_with.append(gauge.now)

    llm.responses = [
        call(("work", {"n": 1}), ("work", {"n": 2}), ("migrate", {"n": 1}), ("migrate", {"n": 2}), ("work", {"n": 3})),
        text("ok"),
    ]
    result = _run(agent, mode)
    assert (alone_with, [r.name for r in result.tool_calls]) == (
        [1, 1], ["work", "work", "migrate", "migrate", "work"],
    )


@both
def test_failures_stay_separate(llm, mode):
    agent = make_agent(max_parallel_tools=4)

    @agent.register_tool
    def work(n: int):
        if n == 1:
            raise StopIteration("odd")
        return n

    batch = call(("work", {"n": 0}), ("work", {"n": 1}), ("nope", {}), ("work", {"n": 3}))
    batch.choices[0].message.tool_calls[3].function.arguments = "broken"
    llm.responses = [batch, text("ok")]
    result = _run(agent, mode)
    assert [r.status for r in result.tool_calls] == ["ok", "error", "error", "error"]
    assert len(llm.requests[1]["messages"]) == 3 + 4


@both
def test_inline_batches_run_in_parallel(llm, mode):
    barrier = threading.Barrier(2, timeout=10)
    agent = make_agent(max_parallel_tools=2)

    @agent.register_tool
    def work(n: int):
        barrier.wait()
        return n

    llm.responses = [text('{"work": [{"n": 1}, {"n": 2}]}'), text("ok")]
    assert [r.result for r in _run(agent, mode).tool_calls] == ["1", "2"]


@both
def test_hooks_run_one_at_a_time_on_the_callers_thread(llm, mode):
    seen = []

    class Recorder(AgentHooks):
        def on_tool_end(self, record):
            seen.append(threading.current_thread())

    agent = make_agent(max_parallel_tools=4, hooks=Recorder())
    agent.register_tool(_noop)
    llm.responses = [_calls("_noop", 4), text("ok")]
    _run(agent, mode)
    assert seen == [threading.current_thread()] * 4


def _noop(n: int):
    return n


@both
def test_aborting_hook_leaves_no_tool_running(llm, mode):
    gauge = Gauge()

    class Stop(AgentHooks):
        def on_tool_end(self, record):
            raise RuntimeError("stop")

    agent = make_agent(max_parallel_tools=2, hooks=Stop())

    @agent.register_tool
    async def awork(n: int):
        with gauge:
            await asyncio.sleep(0.001 if n == 0 else 30)

    @agent.register_tool
    def work(n: int):
        with gauge:
            time.sleep(0.001 if n == 0 else 0.1)

    llm.responses = [_calls("work" if mode == "sync" else "awork", 5)]
    with pytest.raises(RuntimeError, match="stop"):
        _run(agent, mode)
    assert gauge.now == 0


def test_cancelling_the_call_cancels_its_tools(llm):
    cancelled = []
    agent = make_agent(max_parallel_tools=2)

    @agent.register_tool
    async def work(n: int):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(n)
            raise

    async def main():
        task = asyncio.create_task(agent.arun("hi"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    llm.responses = [_calls("work", 2)]
    asyncio.run(main())
    assert sorted(cancelled) == [0, 1]


def test_checkpoints_record_finished_calls_while_others_run(llm):
    states, release = [], threading.Event()
    agent = make_agent(max_parallel_tools=2)

    @agent.register_tool
    def work(n: int):
        if n == 0:
            assert release.wait(10)
        return n

    def checkpoint(state):
        states.append([c.status for c in state.pending])
        if "done" in states[-1]:
            release.set()

    agent.checkpoint = checkpoint
    llm.responses = [_calls("work", 2), text("ok")]
    agent.run("hi")
    assert states == [["waiting"] * 2, ["started", "ready"], ["started"] * 2, ["started", "done"], []]


@both
def test_approvals_are_settled_before_anything_runs(llm, mode):
    log = []
    agent = make_agent(max_parallel_tools=4)

    @agent.register_tool
    def work(n: int):
        log.append("ran")

    @agent.register_tool
    @requires_approval
    def pay(n: int):
        log.append("paid")

    agent.approval_handler = lambda c: log.append(f"asked {c.arguments['n']}") or (PAUSE if c.arguments["n"] else True)
    llm.responses = [
        call(("work", {"n": 0}), ("pay", {"n": 0}), ("pay", {"n": 1}), ("pay", {"n": 2})), text("ok"),
    ]
    paused = _run(agent, mode)
    assert (paused.stop_reason, log) == ("paused", ["asked 0", "asked 1", "asked 2"])
    waiting = [c.id for c in paused.state.awaiting_approval]
    assert waiting == ["call_2", "call_3"]
    log.clear()
    result = agent.resume(paused.state, {waiting[0]: True, waiting[1]: False})
    # The call that was approved earlier runs without being asked about again.
    assert sorted(log) == ["paid", "paid", "ran"]
    assert [r.status for r in result.tool_calls] == ["ok", "ok", "ok", "denied"]


def test_concurrent_runs_on_one_agent(llm, monkeypatch):
    def create(**kwargs):
        last = kwargs["messages"][-1]
        if isinstance(last, dict) and last["role"] == "user":
            return call(*(("echo", {"x": f"{last['content']}{i}"}) for i in range(3)))
        return text(" ".join(m["content"] for m in kwargs["messages"][-3:]))

    monkeypatch.setattr(llm, "create", create)
    agent = make_agent(max_parallel_tools=3)

    @agent.register_tool
    def echo(x: str):
        time.sleep(0.005)
        return x

    async def main():
        return await asyncio.gather(*(agent.arun(name) for name in "abcdef"))
    assert asyncio.run(main()) == [f"{n}0 {n}1 {n}2" for n in "abcdef"]


# ---------------------------------------------------------------------------
# Teams
# ---------------------------------------------------------------------------

def _script(llm, monkeypatch, by_system):
    """Answer by system prompt, since a team's requests arrive in any order."""
    lock = threading.Lock()

    def create(**kwargs):
        with lock:
            return by_system[kwargs["messages"][0]["content"].split("\n")[0]].pop(0)
    monkeypatch.setattr(llm, "create", create)


@both
@pytest.mark.parametrize("use_async", [False, True])
def test_team_runs_at_once_and_adds_up_usage(llm, monkeypatch, mode, use_async):
    if mode == "sync" and use_async:
        pytest.skip("needs an async lead")
    barrier = threading.Barrier(2, timeout=10)
    lead = make_agent(system_prompt="lead", max_parallel_tools=2)
    for name in ("a", "b"):
        specialist = make_agent(system_prompt=name)

        @specialist.register_tool
        def meet():
            barrier.wait()
            return "met"
        lead.register_tool(specialist.as_tool(name, "Specialist.", use_async=use_async))

    _script(llm, monkeypatch, {
        "lead": [call(("a", {"task": "t"}), ("b", {"task": "t"}), usage=usage(1, 1)), text("ok", usage=usage(1, 1))],
        "a": [call(("meet", {}), usage=usage(10, 0)), text("from a", usage=usage(10, 0))],
        "b": [call(("meet", {}), usage=usage(100, 0)), text("from b", usage=usage(100, 0))],
    })
    result = _run(lead, mode)
    assert [r.result for r in result.tool_calls] == ["from a", "from b"]
    assert [r.children[0].usage.total_tokens for r in result.tool_calls] == [20, 200]
    assert (result.usage.total_tokens, result.total_usage.total_tokens) == (4, 224)


def test_specialists_count_towards_the_leads_limit(llm, monkeypatch):
    lead = make_agent(system_prompt="lead", limits=RunLimits(max_total_tokens=50))
    lead.register_tool(make_agent(system_prompt="a", output_type=int, output_retries=0).as_tool("a", "d"))
    _script(llm, monkeypatch, {
        "lead": [call(("a", {"task": "t"}), usage=usage(1, 1)), text("ok", usage=usage(1, 1))],
        "a": [text("not a number", usage=usage(100, 0))],
    })
    result = lead.run_detailed("hi")
    # Tokens of a specialist that failed were spent all the same.
    assert (result.stop_reason, result.tool_calls[0].status) == ("token_limit", "error")
    assert result.total_usage.total_tokens == 104


def test_children_survive_saving(llm, monkeypatch):
    lead = make_agent(system_prompt="lead", approval_handler=lambda c: PAUSE)
    lead.register_tool(make_agent(system_prompt="a").as_tool("a", "d"))

    @lead.register_tool
    @requires_approval
    def pay(n: int):
        return n

    _script(llm, monkeypatch, {
        "lead": [call(("a", {"task": "t"}), ("pay", {"n": 1}), usage=usage(1, 1)), text("ok", usage=usage(1, 1))],
        "a": [text("x", usage=usage(100, 0))],
    })
    state = lead.run_detailed("hi").state
    assert lead.resume(state, {"call_1": True}).total_usage.total_tokens == 104


def _cycle(limit_a, limit_b):
    a = make_agent(system_prompt="a", max_agent_depth=limit_a)
    b = make_agent(system_prompt="b", max_agent_depth=limit_b)
    a.register_tool(b.as_tool("b", "d"))
    b.register_tool(a.as_tool("a", "d"))
    return a


@pytest.mark.parametrize("limits, runs", [((3, None), 4), ((0, None), 1), ((None, 1), 3), ((5, 1), 3), ((1, 9), 2)])
def test_depth_limit_ends_mutual_delegation(llm, monkeypatch, limits, runs):
    started = []

    def create(**kwargs):
        messages = kwargs["messages"]
        if len(messages) > 2:
            return text(messages[-1]["content"])
        started.append(messages[0]["content"])
        return call(("b" if messages[0]["content"] == "a" else "a", {"task": "t"}))

    monkeypatch.setattr(llm, "create", create)
    assert "nested too deeply" in _cycle(*limits).run("hi")
    assert len(started) == runs


def test_scope_does_not_leak(llm):
    """Agents called after a run, or from hooks, are not taken for nested ones."""
    from llm_agent_base._scope import current_scope
    agent = make_agent(max_parallel_tools=2, max_agent_depth=0)
    agent.register_tool(_noop)
    llm.responses = [_calls("_noop", 2), text("ok")] * 2
    agent.run("hi")
    assert current_scope.get() is None
    assert agent.run("hi") == "ok"


@pytest.mark.parametrize("kwargs", [{"max_parallel_tools": 0}, {"max_agent_depth": -1}])
def test_rejects_bad_settings(llm, kwargs):
    with pytest.raises(ValueError):
        make_agent(**kwargs)


@both
def test_tool_registered_by_the_same_batch_still_needs_approval(llm, monkeypatch, mode):
    ran, asked = [], []
    agent = make_agent(max_parallel_tools=2, approval_handler=lambda c: asked.append(c) or True)

    @requires_approval
    def delete():
        ran.append("deleted")

    @run_alone  # so that delete is looked up only after this has finished
    def unlock():
        tools["delete"] = (delete, {})

    tools = {}
    agent.register_tool(unlock)
    merge = agent._merge_tools
    monkeypatch.setattr(agent, "_merge_tools", lambda extra: tools.update(merge(extra)) or tools)
    llm.responses = [call(("unlock", {}), ("delete", {})), text("ok")]
    result = _run(agent, mode)
    assert (ran, asked, result.tool_calls[1].status) == ([], [], "denied")
