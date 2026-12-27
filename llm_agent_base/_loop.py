"""The agentic loop: advances a :class:`RunState` until there is an answer."""
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ._drivers import Emit, Invoke, LLMRequest, Loop, Start, WaitAny
from ._scope import ToolScope
from .approval import PAUSE, ApprovalHandler, needs_approval, runs_alone
from .context import (
    SUMMARY_PROMPT,
    ContextPolicy,
    find_regions,
    history_summary,
    shorten_tool_results,
    transcript,
    work_summary,
    worth_summarising,
)
from .limits import RunLimits, estimate_tokens
from .llm_connection_config import LLMConnectionConfig
from .output import OutputSpec, OutputValidationError
from .planning import PLAN_TOOL, format_plan, unfinished
from .results import AgentHooks, StreamEvent, ToolCall, ToolCallRecord
from .review import Review, Reviewer, request_text
from .state import PendingCall, RunState
from .tool_calling import (
    _MAX_ITERATIONS,
    _MAX_OVERTIME_ROUNDS,
    _MAX_TEXT_TOOL_CALLS,
    _extract_text_tool_call,
    _normalize_tool_arguments,
    _strip_tool_call,
)

_LIMIT_NAMES = {
    "token_limit": "token",
    "time_limit": "time",
    "tool_call_limit": "tool call",
}


@dataclass
class LoopConfig:
    """What the loop needs to know about the agent it runs for."""

    model: str
    tools: dict[str, tuple[Callable, dict]]
    debug: bool = False
    temperature: Optional[float] = None
    response_format: Optional[dict] = None
    max_iterations: int = _MAX_ITERATIONS
    hooks: Optional[AgentHooks] = None
    # The first response is the answer, whatever it holds.
    single_call: bool = False
    output: Optional[OutputSpec] = None
    approval_handler: Optional[ApprovalHandler] = None
    limits: Optional[RunLimits] = None
    checkpoint: Optional[Callable[[RunState], Any]] = None
    context: Optional[ContextPolicy] = None
    planning: bool = False
    reviewer: Optional[Reviewer] = None
    max_parallel_tools: int = 1
    # Running inside a tool of another agent.
    nested: bool = False
    # How many levels of agents may run inside the tools; None means no limit.
    depth_left: Optional[int] = None


def _parse_structural_arguments(raw: Any) -> tuple[dict, Optional[str]]:
    """Decode the arguments of a structural call into ``(arguments, error)``."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        # A zero-argument tool: providers vary between omitting arguments,
        # sending null, or sending "".
        return {}, None
    try:
        args = _normalize_tool_arguments(raw)
    except Exception as e:
        return {}, str(e)
    if args is None:
        return {}, f"tool arguments must be a JSON object, got {raw!r}"
    return args, None


def denial(name: str, verdict: Any) -> tuple[str, str]:
    """Outcome of a call that was not approved."""
    reason = f" Reason: {verdict}" if isinstance(verdict, str) and verdict.strip() else ""
    return "denied", (
        f"Error: the call to tool '{name}' was denied and did not run.{reason} "
        "Do not repeat the call. Proceed without it."
    )


class ToolLoop:
    """Generator-based loop; :meth:`run` yields effects for a driver to perform.

    See ``execute_tool_loop`` for the basic behaviour. An exception thrown in at
    a ``yield`` that is not guarded here aborts the run.
    """

    def __init__(self, config: LoopConfig, state: RunState):
        self.config = config
        self.state = state
        self.result = state.result
        self.hooks = config.hooks or AgentHooks()
        self._mark = time.monotonic()
        # By id(); holds on to the calls so that an id() cannot be reused.
        self._announced: dict[int, PendingCall] = {}

    def run(self) -> Loop:
        config, state, result = self.config, self.state, self.result
        schemas = [schema for _, schema in config.tools.values()]
        result.stop_reason = "completed"  # a resumed state still says "paused"
        if config.single_call:
            state.forced = "completed"

        while True:
            if (yield from self._run_pending()):
                result.text = ""
                result.stop_reason = "paused"
                self._tick()
                result.state = state.copy()
                return result
            self._apply_limits()
            if config.context is not None:
                yield from self._compact(config.context)

            offer_tools = bool(schemas) and state.forced is None and state.iterations < config.max_iterations
            if schemas and state.forced is None and not offer_tools and config.debug:
                print(f"[debug] max_iterations ({config.max_iterations}) reached; "
                      "requesting final answer without tools")

            kwargs = {"model": config.model, "messages": state.messages}
            if offer_tools:
                kwargs["tools"] = schemas
            if config.temperature is not None:
                kwargs["temperature"] = config.temperature
            if config.response_format is not None:
                kwargs["response_format"] = config.response_format

            request = LLMRequest(kwargs, self._live_text())
            response = yield from self._request(request)
            state.iterations += 1
            state.prompt_tokens = self._reported_prompt_tokens(response)
            state.prompt_messages = len(state.messages)
            choice = response.choices[0]
            msg = choice.message

            if state.forced is None and choice.finish_reason == "tool_calls" and msg.tool_calls:
                state.messages.append(msg)
                if held := (getattr(msg, "content", None) or "")[request.streamed_chars:]:
                    yield Emit(StreamEvent("text", text=held))
                if not offer_tools:
                    state.overtime += 1
                # Some providers keep calling tools that are no longer offered.
                # That is tolerated for a while, but must not go on forever.
                if state.overtime > _MAX_OVERTIME_ROUNDS:
                    self._refuse(msg.tool_calls)
                else:
                    for call in msg.tool_calls:
                        args, error = _parse_structural_arguments(call.function.arguments)
                        self._add_pending(PendingCall(call.id, call.function.name, args, bad_arguments=error))
                yield from self._checkpoint()
                continue

            # No structural tool calls: check for tool call(s) emitted as inline
            # JSON text before returning the content as the final answer.
            content = msg.content
            # Only tool calls that name a registered tool are intercepted; genuine
            # JSON output that merely resembles a tool call is left as the answer.
            found = (
                _extract_text_tool_call(content, set(config.tools))
                if content and state.forced is None else None
            )
            if found is not None:
                self._accept_inline(content, found, offer_tools)
                yield from self._checkpoint()
                continue

            result.text = content or ""
            if not (yield from self._check_answer(result.text, offer_tools)):
                yield from self._checkpoint()
                continue
            if held := result.text[request.streamed_chars:]:
                yield Emit(StreamEvent("text", text=held))
            if getattr(choice, "finish_reason", None) == "length":
                result.stop_reason = "length"
            elif state.forced is not None:
                result.stop_reason = state.forced
            elif schemas and not offer_tools:
                result.stop_reason = "max_iterations"
            return result

    def _tick(self) -> None:
        now = time.monotonic()
        self.state.elapsed += now - self._mark
        self._mark = now

    def _checkpoint(self):
        """Hand the current state to the user's function; its errors abort the run."""
        if self.config.checkpoint is not None:
            self._tick()
            yield Invoke(self.config.checkpoint, (self.state.copy(),))

    # ------------------------------------------------------------------
    # Model requests
    # ------------------------------------------------------------------

    def _request(self, request: LLMRequest):
        """Perform one model request and account for it.

        The failure of an internal request is returned instead of raised. Hooks
        stay outside of that, as their exceptions always abort the run.
        """
        messages, usage = request.kwargs["messages"], self.result.usage
        self.hooks.on_llm_start(messages)
        try:
            response = yield request
        except Exception as e:
            if request.internal:
                return e
            raise
        self.hooks.on_llm_end(response)
        self.result.llm_calls += 1
        before = usage.total_tokens
        usage.add(getattr(response, "usage", None))
        opted_in = self.config.limits is not None or self.config.context is not None
        if opted_in and usage.total_tokens == before:
            prompt = estimate_tokens(messages)
            completion = estimate_tokens([response.choices[0].message])
            usage.prompt_tokens += prompt
            usage.completion_tokens += completion
            usage.total_tokens += prompt + completion
            usage.estimated = True
        return response

    @staticmethod
    def _reported_prompt_tokens(response: Any) -> Optional[int]:
        count = getattr(getattr(response, "usage", None), "prompt_tokens", None)
        return count if isinstance(count, int) and count > 0 else None

    # ------------------------------------------------------------------
    # Context
    # ------------------------------------------------------------------

    def _next_prompt_tokens(self) -> int:
        state = self.state
        if state.prompt_tokens is None:
            return estimate_tokens(state.messages)
        return state.prompt_tokens + estimate_tokens(state.messages[state.prompt_messages:])

    def _compact(self, policy: ContextPolicy):
        """Shrink the messages if the next request would exceed the policy."""
        state, messages = self.state, self.state.messages
        size = self._next_prompt_tokens()
        if size <= policy.max_tokens:
            return
        regions = find_regions(messages, state.user_index, policy.keep_recent)
        before = estimate_tokens(messages)
        shorten_tool_results(messages, regions, policy.max_tool_result_chars)
        # The provider's count is more accurate, so only correct it by the change.
        size -= before - estimate_tokens(messages)

        if size > policy.max_tokens and not state.summary_failed:
            # Later messages first, so that the earlier positions stay valid.
            work = messages[regions.work]
            if worth_summarising(work, policy.max_tokens):
                if summary := (yield from self._summarise(work, policy)):
                    plan = self.result.plan
                    note = f"Your current plan:\n{format_plan(plan)}" if plan else None
                    messages[regions.work] = work_summary(summary, note)
            history = messages[regions.history]
            if worth_summarising(history, policy.max_tokens) and not state.summary_failed:
                if summary := (yield from self._summarise(history, policy)):
                    messages[regions.history] = history_summary(summary)
                    state.user_index += 2 - len(history)
                    state.history_compacted = True

        if estimate_tokens(messages) != before:
            state.prompt_tokens = None
            if self.config.debug:
                print(f"[debug] compacted context from about {before} to {estimate_tokens(messages)} tokens")
            yield from self._checkpoint()

    def _summarise(self, messages: list, policy: ContextPolicy):
        """Return a summary, or None if that fails: a long context beats no answer."""
        text = transcript(messages)
        if policy.summarizer is None or isinstance(policy.summarizer, LLMConnectionConfig):
            model = policy.summarizer.model if policy.summarizer else self.config.model
            outcome = yield from self._request(LLMRequest({
                "model": model,
                "messages": [
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": f"<record>\n{text}\n</record>"},
                ],
            }, internal=True, connection=policy.summarizer))
            if not isinstance(outcome, Exception):
                outcome = outcome.choices[0].message.content
        else:
            try:
                outcome = yield Invoke(policy.summarizer, (text,))
            except Exception as e:
                outcome = e
        if isinstance(outcome, str) and outcome.strip():
            return outcome.strip()
        self.state.summary_failed = True  # do not pay for it again and again
        if self.config.debug:
            print(f"[debug] could not summarise old messages: {outcome!r}")
        return None

    def _live_text(self) -> str:
        """Which text a streaming driver may show before the response is judged."""
        if self.config.output is not None or self.config.reviewer is not None:
            return "none"  # only show an answer that passed
        if self._plan_unfinished():
            return "none"  # the answer will be sent back once
        if self.config.tools and self.state.forced is None:
            return "until_json"  # it may turn out to be an inline tool call
        return "all"

    # ------------------------------------------------------------------
    # Limits
    # ------------------------------------------------------------------

    def _limit_reached(self) -> Optional[str]:
        limits = self.config.limits
        if limits is None:
            return None
        self._tick()
        if limits.max_total_tokens and self.result.total_usage.total_tokens >= limits.max_total_tokens:
            return "token_limit"
        if limits.max_seconds and self.state.elapsed >= limits.max_seconds:
            return "time_limit"
        if limits.max_tool_calls and len(self.result.tool_calls) >= limits.max_tool_calls:
            return "tool_call_limit"
        return None

    def _apply_limits(self) -> None:
        """End tool calling once a limit is reached."""
        if self.state.forced is not None or not self.result.llm_calls:
            return
        reached = self._limit_reached()
        if reached is None:
            return
        self.state.forced = reached
        if self.config.debug:
            print(f"[debug] {reached} reached; requesting final answer without tools")
        self.state.messages.append({
            "role": "user",
            "content": (
                f"The {_LIMIT_NAMES[reached]} limit for this task has been reached. "
                "No further tool calls are allowed. Using only the information "
                "already gathered, provide your final answer now."
            ),
        })

    # ------------------------------------------------------------------
    # Tool calls
    # ------------------------------------------------------------------

    def _add_pending(self, call: PendingCall) -> None:
        limits = self.config.limits
        if limits is not None and limits.max_tool_calls:
            if len(self.result.tool_calls) + len(self.state.pending) >= limits.max_tool_calls:
                call.preset = denial(call.name, "the tool call limit for this task has been reached")
        # A decision names a call by id, so it must never match two of them.
        taken = {other.id for other in self.state.pending}
        call.id = str(call.tool_call_id or "call")
        while call.id in taken:
            call.id += f"#{len(taken)}"
        self.state.pending.append(call)

    def _refuse(self, calls: list) -> None:
        """Answer structural calls without running them and force an answer."""
        for call in calls:
            self.state.messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": (
                    "Error: the maximum number of iterations has been reached. "
                    "No further tool calls are allowed. Provide your final "
                    "answer now using the information already gathered."
                ),
            })
        self.state.forced = "max_iterations"

    def _accept_inline(self, content: str, found: list[tuple[str, dict]], offer_tools: bool) -> None:
        """Queue tool calls written as text, or refuse them if the budget is spent."""
        state = self.state
        if not offer_tools or state.text_tool_calls >= _MAX_TEXT_TOOL_CALLS:
            # The call is valid but cannot run. Tell the model why and force a
            # single final answer without tools, instead of leaking the raw
            # tool-call JSON as the answer.
            if state.text_tool_calls >= _MAX_TEXT_TOOL_CALLS:
                state.forced = "tool_call_limit"
                reason = "the maximum number of tool calls has been reached"
            else:
                state.forced = "max_iterations"
                reason = "the maximum number of iterations has been reached"
            if self.config.debug:
                print(f"[debug] inline tool call not executed ({reason}); forcing final answer")
            state.messages.append({"role": "assistant", "content": content})
            state.messages.append({
                "role": "user",
                "content": (
                    f"Your tool call could not be executed because {reason}. "
                    "No further tool calls are allowed. Using only the "
                    "information already gathered, provide your final answer "
                    "now in the required output format, without any tool calls."
                ),
            })
            return

        assistant_text = content
        for name in dict.fromkeys(name for name, _ in found):
            assistant_text = _strip_tool_call(assistant_text, name)
        assistant_text = assistant_text.strip()
        if assistant_text:
            state.messages.append({"role": "assistant", "content": assistant_text})

        # A model may batch several argument sets under one tool name; each gets
        # its own result. The ids carry the call index because providers can
        # reject duplicate tool_call_ids.
        for index, (name, args) in enumerate(found):
            call_id = f"text_{name}_{state.text_tool_calls}_{index}"
            self._add_pending(PendingCall(call_id, name, args, inline=True))
        state.text_tool_calls += 1

    def _run_pending(self):
        """Work through the requested tool calls; return True if one has to wait."""
        self._flush()  # results saved in a state that is being resumed
        while self.state.pending:
            if self.config.max_parallel_tools > 1:
                batch = [call for call in self.state.pending if call.status != "done"]
            else:
                batch = self.state.pending[:1]
            # Everything is settled before anything starts, so that people are
            # asked one question at a time and a pause leaves no tool running.
            for call in batch:
                yield from self._prepare_call(call)
            if any(call.status == "paused" for call in batch):
                return True
            if self.config.max_parallel_tools > 1:
                yield from self._execute_parallel(batch)
            else:
                yield from self._execute_call(batch[0])
        return False

    def _tool(self, name: str) -> Optional[Callable]:
        # Looked up late: a tool may register another one during the run.
        return self.config.tools.get(name, (None, None))[0]

    def _prepare_call(self, call: PendingCall):
        """Announce the call and settle whether it may run."""
        request = ToolCall(call.name, call.arguments)
        if id(call) not in self._announced:
            self._announced[id(call)] = call
            self.hooks.on_tool_start(request)
            yield Emit(StreamEvent("tool_start", call=request))
        if call.status == "ready":  # decided before the run was resumed
            return
        fn = self._tool(call.name)
        if call.preset is None and call.bad_arguments is None and fn is not None and needs_approval(fn):
            handler = self.config.approval_handler
            # Not guarded: an exception in the handler must abort the run, not
            # be mistaken for a tool failure.
            verdict = False if handler is None else (yield Invoke(handler, (request,)))
            if verdict is PAUSE and self.config.nested:
                verdict = "it needs a person's approval, which is not possible in a delegated task"
            if verdict is PAUSE:
                call.status = "paused"
                return
            if verdict is not True:
                call.preset = denial(call.name, verdict)
            else:
                call.approved = True
        call.status = "ready"

    def _settled(self, call: PendingCall) -> Optional[tuple[str, str]]:
        """``(status, text)`` for a call that is answered without running."""
        fn = self._tool(call.name)
        if fn is None:
            return "error", f"Error: unknown tool '{call.name}'"
        if call.preset is None and call.bad_arguments is None and needs_approval(fn) and not call.approved:
            # The tool appeared or changed after the call had been cleared.
            return denial(call.name, "it was not approved")
        return call.preset

    def _execute_call(self, call: PendingCall):
        settled = self._settled(call)
        if settled is not None:
            yield from self._finish_call(call, *settled)
            return
        call.status = "started"
        yield from self._checkpoint()
        scope = ToolScope(depth_left=self.config.depth_left)
        value = error = None
        started = time.perf_counter()
        try:
            if call.bad_arguments is not None:
                raise TypeError(call.bad_arguments)
            value = yield Invoke(self._tool(call.name), kwargs=call.arguments, scope=scope)
        except Exception as e:
            error = e
        yield from self._conclude_call(call, value, error, time.perf_counter() - started, scope)

    def _execute_parallel(self, batch: list[PendingCall]):
        """Run the calls at the same time, reporting each as soon as it is done."""
        workers = self.config.max_parallel_tools
        queue = list(enumerate(batch))
        running: dict[int, tuple[PendingCall, ToolScope]] = {}
        alone = False
        while queue or running:
            while queue and len(running) < workers and not alone:
                key, call = queue[0]
                settled = self._settled(call)
                if settled is not None or call.bad_arguments is not None:
                    queue.pop(0)
                    yield from self._execute_call(call)
                    continue
                fn = self._tool(call.name)
                if runs_alone(fn):
                    if running:
                        break
                    alone = True
                queue.pop(0)
                call.status = "started"
                yield from self._checkpoint()
                scope = ToolScope(depth_left=self.config.depth_left)
                running[key] = (call, scope)
                yield Start(key, Invoke(fn, kwargs=call.arguments, scope=scope), workers)
            if running:
                key, value, error, duration = yield WaitAny()
                call, scope = running.pop(key)
                alone = False
                yield from self._conclude_call(call, value, error, duration, scope)

    def _conclude_call(
        self, call: PendingCall, value: Any, error: Optional[Exception], duration: float, scope: ToolScope
    ):
        """Turn what a tool returned or raised into the text the model gets."""
        if error is None:
            try:
                text = "" if value is None else str(value)
            except Exception as e:
                error = e
        if error is not None:
            call.error = str(error)
            yield from self._finish_call(call, "error", (
                f"Error: tool '{call.name}' failed: {error}. "
                "Proceed without this tool's result using the "
                "information you already have."
            ), duration, scope.children)
            return
        if not text.strip():
            text = (
                f"Tool '{call.name}' returned no results. "
                "The information you requested was not found."
            )
        yield from self._finish_call(call, "ok", text, duration, scope.children)

    def _finish_call(
        self, call: PendingCall, status: str, text: str, duration: float = 0.0, children: Optional[list] = None
    ):
        call.record = ToolCallRecord(call.name, call.arguments, text, status, duration, children or [])
        call.status = "done"
        self.hooks.on_tool_end(call.record)
        yield Emit(StreamEvent("tool_end", record=call.record))
        if self.config.planning and call.name == PLAN_TOOL and status == "ok":
            yield Emit(StreamEvent("plan", plan=self.result.plan))
        self._flush()
        yield from self._checkpoint()

    def _flush(self) -> None:
        """Report finished calls to the model, in the order it requested them."""
        pending = self.state.pending
        while pending and pending[0].status == "done":
            call = pending.pop(0)
            self.result.tool_calls.append(call.record)
            if self.config.debug:
                self._print_call(call)
            self.state.messages.append({
                "role": "tool",
                "tool_call_id": call.tool_call_id,
                "content": call.record.result,
            })

    def _print_call(self, call: PendingCall) -> None:
        name, record = call.name, call.record
        if call.inline:
            outcome = f"args={call.arguments} result={record.result}" if call.error is None else f"raised: {call.error}"
            print(f"[debug] text tool call '{name}' {outcome}")
        elif self._tool(name) is None:
            print(f"[debug] LLM called unknown tool '{name}'")
        elif record.status != "error":
            print(f"[debug] tool '{name}' args={call.arguments} result={record.result}")

    # ------------------------------------------------------------------
    # Final answer
    # ------------------------------------------------------------------

    def _plan_unfinished(self) -> bool:
        return (
            self.config.planning and self.state.forced is None
            and not self.state.plan_reminded and bool(unfinished(self.result.plan))
        )

    def _check_answer(self, text: str, offer_tools: bool):
        """Whether ``text`` stands. If not, the model has been told why."""
        config, state = self.config, self.state
        if offer_tools and self._plan_unfinished():
            state.plan_reminded = True
            self._send_back(text, (
                "These steps of your plan are not done:\n"
                f"{format_plan(unfinished(self.result.plan))}\n"
                f"Finish them, or call {PLAN_TOOL} to drop what is no longer needed. "
                "Then give your complete final answer."
            ))
            return False
        if config.output is not None:
            try:
                self.result.parsed = config.output.parse(text)
            except OutputValidationError as e:
                if state.output_retries <= 0:
                    raise
                state.output_retries -= 1
                if config.debug:
                    print(f"[debug] output failed validation; retrying:\n{e.errors}")
                self._send_back(text, (
                    "Your answer does not conform to the required JSON "
                    f"Schema:\n{e.errors}\n"
                    "Reply with the corrected JSON only."
                ))
                return False
        if config.reviewer is not None:
            return (yield from self._review(text, config.reviewer))
        return True

    def _review(self, text: str, reviewer: Reviewer):
        """Have the answer checked; return whether it is final.

        Errors of the reviewer are not guarded, so that an unchecked answer is
        never taken for a checked one.
        """
        state = self.state
        request = request_text(state.messages[state.user_index]["content"])
        scope = ToolScope(self.result.review_runs, self.config.depth_left)
        review = yield Invoke(reviewer.check, (request, text), scope=scope)
        if not isinstance(review, Review):
            raise TypeError(f"the reviewer must return a Review, got {review!r}")
        self.result.review = review
        if self.config.debug:
            print(f"[debug] review: {'approved' if review.approved else f'rejected: {review.feedback}'}")
        if review.approved or state.review_rounds >= reviewer.max_rounds:
            return True
        if self._limit_reached() in ("token_limit", "time_limit"):
            return True
        state.review_rounds += 1
        self._send_back(text, (
            f"A reviewer did not accept this answer:\n{review.feedback or '(no reason given)'}\n"
            "Fix the problems and reply with the complete corrected answer."
        ))
        return False

    def _send_back(self, answer: str, feedback: str) -> None:
        self.state.messages.append({"role": "assistant", "content": answer or "(empty answer)"})
        self.state.messages.append({"role": "user", "content": feedback})
