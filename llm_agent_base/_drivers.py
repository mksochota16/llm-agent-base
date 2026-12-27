"""Performs the I/O requested by the tool loop.

The loop in ``tool_calling`` is a generator that never does I/O itself. It
yields the effects below and is resumed with the outcome, or has the exception
raised at the ``yield``. This lets one loop serve sync, async and streaming use.
"""
import asyncio
import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Generator, Iterator, Optional

from ._scope import ToolScope, current_scope
from ._streaming import ResponseAssembler
from .results import RunResult, StreamEvent


@dataclass
class LLMRequest:
    """Ask for a chat completion; resumed with the response."""

    kwargs: dict
    # Which text may be streamed right away; see ResponseAssembler.
    live_text: str = "all"
    # Set by streaming drivers: how much of the text the consumer already got.
    streamed_chars: int = 0


@dataclass
class Invoke:
    """Call user code (such as a tool or handler); resumed with its result."""

    fn: Callable
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    # Set for tools, so that agents running inside can tell.
    scope: Optional[ToolScope] = None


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


def drive_sync(client, loop: Loop) -> RunResult:
    try:
        effect = next(loop)
        while True:
            value = None
            try:
                if isinstance(effect, LLMRequest):
                    value = client.chat.completions.create(**effect.kwargs)
                elif isinstance(effect, Invoke):
                    value = _invoke(effect)
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        return stop.value


async def drive_async(client, loop: Loop) -> RunResult:
    try:
        effect = next(loop)
        while True:
            value = None
            try:
                if isinstance(effect, LLMRequest):
                    value = await client.chat.completions.create(**effect.kwargs)
                elif isinstance(effect, Invoke):
                    value = await _invoke_async(effect)
            except Exception as e:
                effect = loop.throw(e)
            else:
                effect = loop.send(value)
    except StopIteration as stop:
        return stop.value


def stream_sync(
    client, loop: Loop, stream_usage: bool, on_result: Callable[[RunResult], None]
) -> Iterator[StreamEvent]:
    """Drive the loop, yielding events; ``on_result`` runs before the last one."""
    try:
        effect = next(loop)
        while True:
            value = None
            try:
                if isinstance(effect, Emit):
                    yield effect.event
                elif isinstance(effect, Invoke):
                    value = _invoke(effect)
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
    on_result(result)
    yield StreamEvent("result", result=result)


async def stream_async(
    client, loop: Loop, stream_usage: bool, on_result: Callable[[RunResult], None]
) -> AsyncIterator[StreamEvent]:
    """Async counterpart of :func:`stream_sync`."""
    try:
        effect = next(loop)
        while True:
            value = None
            try:
                if isinstance(effect, Emit):
                    yield effect.event
                elif isinstance(effect, Invoke):
                    value = await _invoke_async(effect)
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
    on_result(result)
    yield StreamEvent("result", result=result)
