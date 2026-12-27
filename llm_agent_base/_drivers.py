"""Performs the I/O requested by the tool loop.

The loop in ``tool_calling`` is a generator that never does I/O itself. It
yields the effects below and is resumed with the outcome, or has the exception
raised at the ``yield``. This lets one loop serve sync, async and streaming use.
"""
import asyncio
import inspect
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Generator, Iterator, Optional

from ._scope import ToolScope, current_scope
from ._streaming import ResponseAssembler
from .llm_connection_config import LLMConnectionConfig
from .results import RunResult, StreamEvent


@dataclass
class LLMRequest:
    """Ask for a chat completion; resumed with the response."""

    kwargs: dict
    # Which text may be streamed right away; see ResponseAssembler.
    live_text: str = "all"
    # Set by streaming drivers: how much of the text the consumer already got.
    streamed_chars: int = 0
    # A side request, such as a summary: never streamed, and sent to another
    # connection if one is given.
    internal: bool = False
    connection: Optional[LLMConnectionConfig] = None


@dataclass
class Invoke:
    """Call user code (such as a tool or handler); resumed with its result."""

    fn: Callable
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    # Set for tools, so that agents running inside can tell.
    scope: Optional[ToolScope] = None


@dataclass
class Start:
    """Begin an :class:`Invoke` in the background; resumed at once with None."""

    key: int
    invoke: Invoke
    workers: int


@dataclass
class WaitAny:
    """Wait for a started call; resumed with ``(key, value, error, duration)``."""


@dataclass
class Emit:
    """Hand an event to the consumer; ignored by drivers that do not stream."""

    event: StreamEvent


Loop = Generator[Any, Any, RunResult]


@contextmanager
def _entered(scope: Optional[ToolScope]):
    if scope is None:
        yield
        return
    token = current_scope.set(scope)
    try:
        yield
    finally:
        current_scope.reset(token)


def _invoke(effect: Invoke) -> Any:
    with _entered(effect.scope):
        value = effect.fn(*effect.args, **effect.kwargs)
    if inspect.iscoroutine(value):
        value.close()
        name = getattr(effect.fn, "__name__", repr(effect.fn))
        raise TypeError(f"'{name}' is async; use the async methods (arun, achat) to call it")
    return value


async def _invoke_async(effect: Invoke) -> Any:
    # Worker threads inherit the scope, as to_thread copies the context.
    with _entered(effect.scope):
        return await _call_async(effect)


async def _call_async(effect: Invoke) -> Any:
    fn = effect.fn
    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None)):
        return await fn(*effect.args, **effect.kwargs)

    # Exceptions travel back as values: a StopIteration cannot cross a future.
    def call():
        try:
            return fn(*effect.args, **effect.kwargs), None
        except Exception as e:
            return None, e

    value, error = await asyncio.to_thread(call)
    if error is not None:
        raise error
    return await value if inspect.isawaitable(value) else value


def _streaming_kwargs(effect: LLMRequest, stream_usage: bool) -> dict:
    kwargs = {**effect.kwargs, "stream": True}
    if stream_usage:
        kwargs["stream_options"] = {"include_usage": True}
    return kwargs


class SyncRunner:
    """Performs effects by blocking; background calls run in threads."""

    def __init__(self, client):
        self._client = client
        self._side_clients: dict = {}
        self._pool: Optional[ThreadPoolExecutor] = None
        self._active: dict = {}  # future -> key

    def client(self, connection: Optional[LLMConnectionConfig] = None):
        if connection is None:
            return self._client
        if id(connection) not in self._side_clients:
            self._side_clients[id(connection)] = connection.build_client()
        return self._side_clients[id(connection)]

    def perform(self, effect: Any) -> Any:
        if isinstance(effect, LLMRequest):
            return self.client(effect.connection).chat.completions.create(**effect.kwargs)
        if isinstance(effect, Invoke):
            return _invoke(effect)
        if isinstance(effect, Start):
            if self._pool is None:
                self._pool = ThreadPoolExecutor(effect.workers, thread_name_prefix="agent-tool")
            future = self._pool.submit(copy_context().run, self._timed, effect.invoke)
            self._active[future] = effect.key
        elif isinstance(effect, WaitAny):
            done, _ = wait(self._active, return_when=FIRST_COMPLETED)
            future = min(done, key=self._active.get)
            return (self._active.pop(future), *future.result())
        return None

    @staticmethod
    def _timed(effect: Invoke) -> tuple:
        started = time.perf_counter()
        value = error = None
        try:
            value = _invoke(effect)
        except Exception as e:
            error = e
        return value, error, time.perf_counter() - started

    def close(self) -> None:
        # Threads cannot be stopped. Waiting for them means that no tool is
        # still at work once the call has returned or raised.
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        for client in self._side_clients.values():
            if hasattr(client, "close"):
                client.close()


class AsyncRunner:
    """Async counterpart of :class:`SyncRunner`; background calls are tasks."""

    def __init__(self, client):
        self._client = client
        self._side_clients: dict = {}
        self._active: dict = {}  # task -> key

    def client(self, connection: Optional[LLMConnectionConfig] = None):
        if connection is None:
            return self._client
        if id(connection) not in self._side_clients:
            self._side_clients[id(connection)] = connection.build_async_client()
        return self._side_clients[id(connection)]

    async def perform(self, effect: Any) -> Any:
        if isinstance(effect, LLMRequest):
            return await self.client(effect.connection).chat.completions.create(**effect.kwargs)
        if isinstance(effect, Invoke):
            return await _invoke_async(effect)
        if isinstance(effect, Start):
            self._active[asyncio.create_task(self._timed(effect.invoke))] = effect.key
        elif isinstance(effect, WaitAny):
            done, _ = await asyncio.wait(self._active, return_when=asyncio.FIRST_COMPLETED)
            task = min(done, key=self._active.get)
            return (self._active.pop(task), *task.result())
        return None

    @staticmethod
    async def _timed(effect: Invoke) -> tuple:
        started = time.perf_counter()
        value = error = None
        try:
            value = await _invoke_async(effect)
        except Exception as e:
            error = e
        return value, error, time.perf_counter() - started

    async def close(self) -> None:
        for task in self._active:
            task.cancel()
        if self._active:
            await asyncio.gather(*self._active, return_exceptions=True)
        for client in self._side_clients.values():
            if hasattr(client, "close"):
                await client.close()


def drive_sync(client, loop: Loop) -> RunResult:
    runner = SyncRunner(client)
    try:
        effect = next(loop)
        while True:
            try:
                value = runner.perform(effect)
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        return stop.value
    finally:
        runner.close()


async def drive_async(client, loop: Loop) -> RunResult:
    runner = AsyncRunner(client)
    try:
        effect = next(loop)
        while True:
            try:
                value = await runner.perform(effect)
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        return stop.value
    finally:
        await runner.close()


def stream_sync(
    client, loop: Loop, stream_usage: bool, on_result: Callable[[RunResult], None]
) -> Iterator[StreamEvent]:
    """Drive the loop, yielding events; ``on_result`` runs before the last one."""
    runner = SyncRunner(client)
    try:
        effect = next(loop)
        while True:
            value = None
            try:
                if isinstance(effect, Emit):
                    yield effect.event
                elif not isinstance(effect, LLMRequest) or effect.internal:
                    value = runner.perform(effect)
                else:
                    assembler = ResponseAssembler(effect.live_text)
                    stream = client.chat.completions.create(**_streaming_kwargs(effect, stream_usage))
                    try:
                        for chunk in stream:
                            if piece := assembler.add(chunk):
                                yield StreamEvent("text", text=piece)
                    finally:
                        # Releases the connection when the consumer stops early.
                        if hasattr(stream, "close"):
                            stream.close()
                    effect.streamed_chars = assembler.released
                    value = assembler.response()
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        result = stop.value
    finally:
        runner.close()
    on_result(result)
    yield StreamEvent("result", result=result)


async def stream_async(
    client, loop: Loop, stream_usage: bool, on_result: Callable[[RunResult], None]
) -> AsyncIterator[StreamEvent]:
    """Async counterpart of :func:`stream_sync`."""
    runner = AsyncRunner(client)
    try:
        effect = next(loop)
        while True:
            value = None
            try:
                if isinstance(effect, Emit):
                    yield effect.event
                elif not isinstance(effect, LLMRequest) or effect.internal:
                    value = await runner.perform(effect)
                else:
                    assembler = ResponseAssembler(effect.live_text)
                    stream = await client.chat.completions.create(**_streaming_kwargs(effect, stream_usage))
                    try:
                        async for chunk in stream:
                            if piece := assembler.add(chunk):
                                yield StreamEvent("text", text=piece)
                    finally:
                        if hasattr(stream, "close"):
                            await stream.close()
                    effect.streamed_chars = assembler.released
                    value = assembler.response()
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        result = stop.value
    finally:
        await runner.close()
    on_result(result)
    yield StreamEvent("result", result=result)
