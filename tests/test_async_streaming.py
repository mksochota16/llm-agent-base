"""Tests for async and streaming calls.

These run the real OpenAI SDK against a local HTTP server, so request encoding,
SSE parsing and connection handling are exercised too.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from llm_agent_base import (
    PAUSE, AgentBase, AgentHooks, ContextPolicy, LLMConnectionConfig, OutputValidationError, Review,
    Reviewer, RunState, requires_approval,
)

INLINE = '{"name": "add", "arguments": {"a": 1, "b": 2}}'
USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def tool(name, args, index=0, id="c0"):
    return {"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": args}}


class Server:
    """Replies are (content pieces, tool-call deltas); works for both modes."""

    def __init__(self):
        self.replies: list = []
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                pieces, calls = outer.replies.pop(0)
                payload = outer.sse(body, pieces, calls) if body.get("stream") else outer.full(pieces, calls)
                self.send_response(200)
                kind = "text/event-stream" if body.get("stream") else "application/json"
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"

    @staticmethod
    def full(pieces, calls):
        message = {"role": "assistant", "content": "".join(pieces) or None}
        if calls:
            message["tool_calls"] = calls
        return json.dumps({
            "id": "x", "object": "chat.completion", "created": 1, "model": "m", "usage": USAGE,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        }).encode()

    @staticmethod
    def sse(body, pieces, calls):
        def chunk(delta=None, finish=None, **extra):
            choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
            data = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": choices}
            return f"data: {json.dumps({**data, **extra})}\n\n"

        out = [chunk({"role": "assistant", "content": ""})]
        out += [chunk({"content": p}) for p in pieces]
        out += [chunk({"tool_calls": [c]}) for c in calls]
        out.append(chunk({}, "tool_calls" if calls else "stop"))
        if body.get("stream_options", {}).get("include_usage"):
            out.append(chunk(usage=USAGE))
        return "".join(out + ["data: [DONE]\n\n"]).encode()


@pytest.fixture
def server():
    server = Server()
    yield server
    server.http.shutdown()
    server.http.server_close()


def add(a: int, b: int) -> int:
    """Add."""
    return a + b


def _agent(server, tools=(add,), config=None, **kwargs):
    llm_config = LLMConnectionConfig(model="m", api_key="k", base_url=server.url, max_retries=0, **(config or {}))
    agent = AgentBase("s", llm_config, **kwargs)
    for fn in tools:
        agent.register_tool(fn)
    return agent


def _collect(agent, mode, method="run", **kwargs):
    """Consume a stream through the sync or async API and return its events."""
    if mode == "sync":
        return list(getattr(agent, f"{method}_stream")("hi", **kwargs))

    async def consume():
        return [event async for event in getattr(agent, f"a{method}_stream")("hi", **kwargs)]
    return asyncio.run(consume())


def _texts(events):
    return [e.text for e in events if e.type == "text"]


both = pytest.mark.parametrize("mode", ["sync", "async"])


# ---------------------------------------------------------------------------
# Async
# ---------------------------------------------------------------------------

class TestAsync:
    @pytest.mark.parametrize("method", ["arun", "achat", "aask"])
    def test_returns_text_across_separate_event_loops(self, server, method):
        """Connections pooled in one loop must not be reused in the next."""
        server.replies = [(["one"], []), (["two"], [])]
        agent = _agent(server)
        assert asyncio.run(getattr(agent, method)("hi")) == "one"
        assert asyncio.run(getattr(agent, method)("hi")) == "two"
        assert len(agent._async_clients) == 1

    def test_same_requests_as_sync(self, server):
        script = [([], [tool("add", '{"a": 1, "b": 2}')]), (["3"], [])]
        server.replies = script * 2
        sync = _agent(server, temperature=0.5).run_detailed("hi")
        asynchronous = asyncio.run(_agent(server, temperature=0.5).arun_detailed("hi"))
        assert server.requests[:2] == server.requests[2:]
        assert (sync.text, sync.usage) == (asynchronous.text, asynchronous.usage)
        assert sync.usage.total_tokens == 10

    def test_async_tools_are_awaited_and_sync_tools_leave_the_loop_free(self, server):
        threads = []

        async def fetch(x: str) -> str:
            await asyncio.sleep(0)
            threads.append(threading.current_thread())
            return x * 2

        def block() -> str:
            threads.append(threading.current_thread())
            return "blocked"

        def stop() -> str:
            raise StopIteration("odd")

        server.replies = [
            ([], [tool("fetch", '{"x": "a"}'), tool("block", "{}", 1, "c1"), tool("stop", "{}", 2, "c2")]),
            (["ok"], []),
        ]
        result = asyncio.run(_agent(server, [fetch, block, stop]).arun_detailed("hi"))
        assert [(r.result, r.status) for r in result.tool_calls[:2]] == [("aa", "ok"), ("blocked", "ok")]
        assert result.tool_calls[2].status == "error"
        assert threads[0] is threading.main_thread() and threads[1] is not threading.main_thread()

    def test_async_tool_in_sync_call(self, server):
        async def fetch() -> str:
            return "x"

        server.replies = [(["fine"], []), ([], [tool("fetch", "{}")]), (["ok"], [])]
        agent = _agent(server, [fetch])
        assert agent.run("hi") == "fine"  # harmless while the model does not call it
        record = agent.run_detailed("hi").tool_calls[0]
        assert record.status == "error" and "arun" in record.result

    @pytest.mark.parametrize("verdict, status", [(True, "ok"), (False, "denied")])
    def test_async_approval_handler(self, server, verdict, status):
        async def handler(call):
            return verdict

        danger = requires_approval(lambda: "ran")
        danger.__name__ = "danger"
        server.replies = [([], [tool("danger", "{}")]), (["ok"], [])]
        agent = _agent(server, [danger], approval_handler=handler)
        assert asyncio.run(agent.arun_detailed("hi")).tool_calls[0].status == status

        server.replies = [([], [tool("danger", "{}")])]
        with pytest.raises(TypeError, match="async"):
            agent.run("hi")  # must not count as approval

    def test_concurrent_runs_keep_their_own_tools(self, server):
        async def main():
            agent = _agent(server, [])
            server.replies = [(["ok"], [])] * 8
            schema = {"type": "function", "function": {"name": "t", "parameters": {}}}
            return await asyncio.gather(*(
                agent.arun("hi", extra_tools={"t": (lambda: "", schema)} if i % 2 else None) for i in range(8)
            ))
        assert asyncio.run(main()) == ["ok"] * 8
        assert sum("tools" in r for r in server.requests) == 4

    def test_history(self, server):
        server.replies = [(["one"], []), (["two"], [])]
        agent = _agent(server)

        async def main():
            await agent.achat("a")
            await agent.achat("b")
        asyncio.run(main())
        assert [m["content"] for m in server.requests[1]["messages"]] == ["s", "a", "one", "b"]


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

class TestStreaming:
    @both
    def test_event_sequence(self, server, mode):
        split = [tool("add", ""), {"index": 0, "function": {"arguments": '{"a": 1,'}},
                 {"index": 0, "function": {"arguments": ' "b": 2}'}}]
        server.replies = [(["Let me ", "add."], split), (["It ", "is 3"], [])]
        events = _collect(_agent(server), mode)

        assert [e.type for e in events] == [
            "text", "text", "tool_start", "tool_end", "text", "text", "result",
        ]
        assert _texts(events) == ["Let me ", "add.", "It ", "is 3"]
        assert events[2].call.arguments == {"a": 1, "b": 2}
        assert events[3].record.result == "3"
        result = events[-1].result
        assert (result.text, result.usage.total_tokens) == ("It is 3", 10)
        # The rebuilt assistant message must survive the round trip.
        sent = server.requests[1]["messages"][2]
        assert sent["content"] == "Let me add."
        assert sent["tool_calls"][0]["function"] == {"name": "add", "arguments": '{"a": 1, "b": 2}'}

    @both
    @pytest.mark.parametrize("pieces, shown", [
        ([INLINE[:9], INLINE[9:]], ""),
        (["Sure. ", "`", "``json", "\n", INLINE, "\n```"], "Sure. "),
        (["Sure. [", INLINE, "]"], "Sure. "),
    ])
    def test_inline_tool_call_is_never_shown(self, server, mode, pieces, shown):
        server.replies = [(pieces, []), (["3"], [])]
        events = _collect(_agent(server), mode)
        assert "".join(_texts(events)) == shown + "3"
        assert events[-1].result.tool_calls[0].result == "3"

    @both
    def test_text_with_braces_arrives_complete(self, server, mode):
        pieces = ["Use `x`", " and ```", "py\nd = {1: 2}\n", "``` or [1]", "."]
        server.replies = [(pieces, [])]
        events = _collect(_agent(server), mode)
        assert "".join(_texts(events)) == "".join(pieces) == events[-1].result.text
        # Only the last backtick waits, as it could open a fence.
        assert _texts(events)[0] == "Use `x"

    def test_without_tools_everything_is_live(self, server):
        server.replies = [(['{"a"', ": 1}"], [])]
        assert _texts(_collect(_agent(server, []), "sync")) == ['{"a"', ": 1}"]

    @pytest.mark.parametrize("indexes, ids", [((0, 0), ("a", "b")), ((None, None), ("a", "b")), ((0, 1), ("", ""))])
    def test_irregular_tool_call_deltas(self, server, indexes, ids):
        """Providers differ in how they number and identify parallel calls."""
        calls = [tool("add", json.dumps({"a": n, "b": 1}), indexes[n], ids[n]) for n in (0, 1)]
        server.replies = [([], calls), (["ok"], [])]
        result = _collect(_agent(server), "sync")[-1].result
        assert [r.result for r in result.tool_calls] == ["1", "2"]
        sent = [c["id"] for c in server.requests[1]["messages"][2]["tool_calls"]]
        assert len(set(sent)) == 2 and all(sent)

    @both
    def test_only_validated_output_is_shown(self, server, mode):
        server.replies = [(["not ", "json"], []), (["4", "2"], [])]
        events = _collect(_agent(server, output_type=int), mode)
        assert (_texts(events), events[-1].result.parsed) == (["42"], 42)

    @both
    def test_failure_leaves_history_untouched(self, server, mode):
        server.replies = [(["nope"], [])]
        agent = _agent(server, output_type=int, output_retries=0)
        with pytest.raises(OutputValidationError):
            _collect(agent, mode, "chat")
        assert agent._conversation_messages == []

    @both
    def test_chat_updates_history(self, server, mode):
        server.replies = [(["yo"], [])]
        agent = _agent(server)
        _collect(agent, mode, "chat")
        assert [m["content"] for m in agent._conversation_messages] == ["hi", "yo"]

    def test_abandoned_streams(self, server):
        server.replies = [(["a", "b"], [])] * 2
        agent = _agent(server)
        for event in agent.chat_stream("hi"):
            break

        async def main():
            stream = agent.achat_stream("hi")
            async for event in stream:
                break
            await stream.aclose()
        asyncio.run(main())
        assert agent._conversation_messages == []

    @pytest.mark.parametrize("enabled", [True, False])
    def test_stream_usage_switch(self, server, enabled):
        server.replies = [(["a"], [])]
        result = _collect(_agent(server, config={"stream_usage": enabled}), "sync")[-1].result
        assert ("stream_options" in server.requests[0]) is enabled
        assert result.usage.total_tokens == (5 if enabled else 0)

    def test_hooks_receive_the_rebuilt_response(self, server):
        seen = []

        class Recorder(AgentHooks):
            def on_llm_end(self, response):
                seen.append((response.choices[0].message.content, response.usage.total_tokens, response.model))

        server.replies = [(["a", "b"], [])]
        _collect(_agent(server, hooks=Recorder()), "sync")
        assert seen == [("ab", 5, "m")]


# ---------------------------------------------------------------------------
# Run features over a real connection
# ---------------------------------------------------------------------------

class TestRunFeatures:
    @both
    def test_parallel_events(self, server, mode):
        barrier = threading.Barrier(2, timeout=10)

        def meet(n: int) -> int:
            barrier.wait()
            return n

        server.replies = [([], [tool("meet", '{"n": 0}'), tool("meet", '{"n": 1}', 1, "c1")]), (["ok"], [])]
        events = _collect(_agent(server, [meet], max_parallel_tools=2), mode)
        assert [e.type for e in events] == ["tool_start"] * 2 + ["tool_end"] * 2 + ["text", "result"]
        assert [m["content"] for m in server.requests[1]["messages"][-2:]] == ["0", "1"]

    @both
    def test_pause_and_resume_as_streams(self, server, mode):
        @requires_approval
        def pay() -> str:
            return "paid"

        server.replies = [(["Paying. "], [tool("pay", "{}")]), (["done"], [])]
        agent = _agent(server, [pay], approval_handler=lambda c: PAUSE)
        events = _collect(agent, mode, "chat")
        assert [e.type for e in events] == ["text", "tool_start", "result"]
        assert agent._conversation_messages == []

        state = RunState.from_json(events[-1].result.state.to_json())
        decisions = {state.awaiting_approval[0].id: True}
        if mode == "sync":
            events = list(agent.resume_stream(state, decisions))
        else:
            async def consume():
                return [e async for e in agent.aresume_stream(state, decisions)]
            events = asyncio.run(consume())
        assert [e.type for e in events] == ["tool_start", "tool_end", "text", "result"]
        # What was saved must be accepted by the API like the original message.
        sent = server.requests[1]["messages"]
        assert sent[2]["tool_calls"][0]["id"] == sent[3]["tool_call_id"] == "c0"
        assert [m["content"] for m in agent._conversation_messages] == ["hi", "done"]

    def test_aresume(self, server):
        @requires_approval
        def pay() -> str:
            return "paid"

        server.replies = [([], [tool("pay", "{}")]), (["done"], [])]
        agent = _agent(server, [pay], approval_handler=lambda c: PAUSE)

        async def main():
            paused = await agent.arun_detailed("hi")
            return await agent.aresume(paused.state, {"c0": True})
        assert asyncio.run(main()).text == "done"

    @both
    def test_only_an_accepted_answer_is_shown(self, server, mode):
        reviewer = Reviewer(lambda request, answer: Review(answer == "good", "no"))
        server.replies = [(["ba", "d"], []), (["go", "od"], [])]
        assert _texts(_collect(_agent(server, reviewer=reviewer), mode)) == ["good"]

    def test_async_reviewer_function(self, server):
        async def check(request, answer):
            return Review(True)

        server.replies = [(["ok"], [])]
        result = asyncio.run(_agent(server, reviewer=Reviewer(check)).arun_detailed("hi"))
        assert result.review.approved

    @both
    def test_plan_events_and_hidden_early_answer(self, server, mode):
        def plan(status):
            return [tool("update_plan", json.dumps({"steps": [{"step": "a", "status": status}]}))]

        server.replies = [([], plan("pending")), (["early"], []), ([], plan("done")), (["fi", "nal"], [])]
        events = _collect(_agent(server, planning=True), mode)
        assert _texts(events) == ["fi", "nal"]
        assert [e.plan[0].status for e in events if e.type == "plan"] == ["pending", "done"]

    @both
    def test_summary_uses_its_own_connection_and_is_not_streamed(self, server, mode):
        def fetch() -> str:
            return "x" * 4000

        cheap = LLMConnectionConfig(model="cheap", api_key="k", base_url=server.url, max_retries=0)
        policy = ContextPolicy(1500, keep_recent=2, max_tool_result_chars=4000, summarizer=cheap)
        server.replies = [([], [tool("fetch", "{}")])] * 2 + [(["SUMMARY"], []), (["ok"], [])]
        events = _collect(_agent(server, [fetch], context=policy, config={"stream_usage": False}), mode)
        assert _texts(events) == ["ok"]
        assert [r["model"] for r in server.requests] == ["m", "m", "cheap", "m"]
        assert "stream" not in server.requests[2]
