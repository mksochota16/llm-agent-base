import inspect
import json
import re
import time
from enum import Enum
from typing import Callable, Literal, Union, get_args, get_origin, get_type_hints

from ._drivers import Emit, Invoke, LLMRequest, Loop, drive_sync
from .approval import ApprovalHandler, check_approval_handler, needs_approval
from .output import OutputSpec, OutputValidationError
from .results import AgentHooks, RunResult, StreamEvent, ToolCall, ToolCallRecord

_MAX_TEXT_TOOL_CALLS = 5
_MAX_ITERATIONS = 10
# Rounds of structural calls still served after tools are no longer offered.
_MAX_OVERTIME_ROUNDS = 10

_JSON_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _is_optional(tp) -> bool:
    return get_origin(tp) is Union and type(None) in get_args(tp)


def _unwrap_optional(tp):
    args = [a for a in get_args(tp) if a is not type(None)]
    return args[0] if args else str


def _to_json_type(tp) -> str:
    if _is_optional(tp):
        tp = _unwrap_optional(tp)
    return _JSON_TYPE_MAP.get(tp, "string")


def _json_schema_for(tp) -> dict:
    """Build a JSON Schema fragment for a single type annotation.

    Resolves container item types and enum values, which strict providers
    require and which measurably improve tool-calling accuracy.
    """
    if _is_optional(tp):
        tp = _unwrap_optional(tp)

    origin = get_origin(tp)

    if origin is Literal:
        values = list(get_args(tp))
        item_type = _to_json_type(type(values[0])) if values else "string"
        return {"type": item_type, "enum": values}

    if isinstance(tp, type) and issubclass(tp, Enum):
        values = [m.value for m in tp]
        item_type = _to_json_type(type(values[0])) if values else "string"
        return {"type": item_type, "enum": values}

    if origin in (list, set, frozenset, tuple) or tp in (list, set, frozenset, tuple):
        schema: dict = {"type": "array"}
        args = [a for a in get_args(tp) if a is not Ellipsis]
        if args:
            schema["items"] = _json_schema_for(args[0])
        return schema

    if origin is dict or tp is dict:
        return {"type": "object"}

    return {"type": _JSON_TYPE_MAP.get(tp, "string")}


def _normalize_tool_arguments(args) -> dict | None:
    """Coerce tool-call ``arguments`` into a kwargs dict.

    Most providers send ``arguments`` as a JSON object (e.g. ``{"query": ...}``),
    but some models wrap it in a single-element list (``[{"query": ...}]``) or
    double-encode it as a JSON string. Both are recoverable, and silently
    dropping such a call is worse than any error it could cause: the raw
    tool-call JSON leaks out as the model's final answer.

    Returns the arguments dict, or ``None`` when it cannot be used as kwargs.
    """
    if isinstance(args, dict):
        return args
    if isinstance(args, list) and len(args) == 1 and isinstance(args[0], dict):
        return args[0]
    if isinstance(args, str):
        try:
            # Each decode strictly shrinks the string, so this terminates.
            return _normalize_tool_arguments(json.loads(args))
        except json.JSONDecodeError:
            return None
    return None


def _tool_argument_batch(value) -> list[dict] | None:
    """Expand an inline tool-call payload into one argument dict per call.

    A model writing a tool call as text sometimes batches several invocations
    of the same tool by listing one argument object per call, e.g.
    ``{"search_knowledge": [{"query": "a"}, {"query": "b"}]}``. Returns one
    dict per invocation, or ``None`` if the payload is unusable — including
    when only *some* elements are usable, since half-executing a batch would
    drop calls the model is counting on.
    """
    if isinstance(value, list):
        batch = [
            args
            for item in value
            if (args := _normalize_tool_arguments(item)) is not None
        ]
        return batch if batch and len(batch) == len(value) else None
    args = _normalize_tool_arguments(value)
    return None if args is None else [args]


_ARGS_HEADER_RE = re.compile(r"^(args|arguments|parameters)\s*:\s*$", re.IGNORECASE)
_SECTION_HEADER_RE = re.compile(
    r"^(returns?|raises?|yields?|examples?|notes?|attributes?)\s*:\s*$", re.IGNORECASE
)
_GOOGLE_PARAM_RE = re.compile(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_SPHINX_PARAM_RE = re.compile(r"^:param\s+(?:[^:]+\s+)?(\w+)\s*:\s*(.*)$")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a docstring into its summary and per-parameter descriptions.

    Understands Google style (an ``Args:`` section) and Sphinx style
    (``:param name:`` lines). Returns ``(summary, {param_name: description})``.
    """
    if not doc:
        return "", {}

    summary_lines: list[str] = []
    params: dict[str, str] = {}
    in_args = False
    # Once any section starts, the summary is over — trailing sections such as
    # Returns:/Raises: must not leak into the tool description.
    seen_section = False
    current: str | None = None

    for raw in doc.splitlines():
        line = raw.strip()

        if _ARGS_HEADER_RE.match(line):
            in_args, current, seen_section = True, None, True
            continue
        if _SECTION_HEADER_RE.match(line):
            in_args, current, seen_section = False, None, True
            continue

        sphinx = _SPHINX_PARAM_RE.match(line)
        if sphinx:
            current = sphinx.group(1)
            params[current] = sphinx.group(2).strip()
            seen_section = True
            continue

        if line.startswith(":"):
            # Some other Sphinx field (:returns:, :rtype:) — ends the parameter.
            current, seen_section = None, True
            continue

        if in_args:
            if not line:
                current = None
            elif (google := _GOOGLE_PARAM_RE.match(line)):
                current = google.group(1)
                params[current] = google.group(2).strip()
            elif current:
                # Continuation of the previous parameter's description.
                params[current] = f"{params[current]} {line}".strip()
            continue

        if current is not None:
            # Continuation of a Sphinx :param: description.
            if line:
                params[current] = f"{params[current]} {line}".strip()
            else:
                current = None
            continue

        if not seen_section:
            summary_lines.append(line)

    summary = "\n".join(summary_lines).strip()
    return summary, {k: v for k, v in params.items() if v}


def build_tool_schema(fn: Callable) -> dict:
    hints = get_type_hints(fn)
    hints.pop("return", None)
    sig = inspect.signature(fn)
    summary, param_docs = _parse_docstring(inspect.getdoc(fn) or "")

    properties = {}
    required = []
    for name, param in sig.parameters.items():
        tp = hints.get(name, str)
        schema = _json_schema_for(tp)
        if name in param_docs:
            schema["description"] = param_docs[name]
        properties[name] = schema
        if not _is_optional(tp) and param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": summary,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _extract_text_tool_call(
    text: str, known_tools=None
) -> list[tuple[str, dict]] | None:
    """Find inline tool-call JSON object(s) in ``text``.

    Recognizes the shapes models emit when they call a tool in prose instead of
    through the structural API:

    - ``{"name": <tool>, "arguments": {<args>}}``
    - ``{<tool>: {<args>}}`` — a single call
    - ``{<tool>: [{<args>}, ...]}`` — the same tool batched over several
      argument sets, e.g. one query per search

    Either shape may carry a batch, and the arguments payload goes through
    :func:`_normalize_tool_arguments`, so variant encodings (a JSON string, a
    list wrapper) are accepted too.

    Both shapes are indistinguishable from ordinary JSON the model might emit as
    its genuine answer — ``{"result": {...}}`` or ``{"name": "Alice",
    "arguments": {...}}`` are perfectly valid data. To avoid mistaking such
    output for a tool call, a match is only reported when the referenced tool is
    one of ``known_tools``. When ``known_tools`` is ``None`` the parser stays
    permissive (shape detection only), but callers with a tool registry should
    always pass it.

    Returns a list of ``(tool_name, arguments_dict)`` tuples, or ``None``.
    """
    if not text or "{" not in text:
        return None

    def _is_tool(candidate) -> bool:
        return isinstance(candidate, str) and (
            known_tools is None or candidate in known_tools
        )

    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if "arguments" in obj and _is_tool(name):
            batch = _tool_argument_batch(obj.get("arguments"))
            if batch is not None:
                return [(name, args) for args in batch]
        if len(obj) == 1:
            key, value = next(iter(obj.items()))
            if _is_tool(key):
                batch = _tool_argument_batch(value)
                if batch is not None:
                    return [(key, args) for args in batch]
    return None


def _strip_tool_call(text: str, tool_name: str) -> str:
    """Remove a leading/standalone tool-call JSON object from ``text``."""
    pattern = re.compile(
        r"^\s*```(?:json)?\s*\{[^`]*?\"name\"\s*:\s*\""
        + re.escape(tool_name)
        + r"\"[^`]*?}\s*```\s*",
        re.DOTALL,
    )
    stripped = pattern.sub("", text, count=1)
    if stripped != text:
        return stripped
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, end = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("name") == tool_name:
            return text[:i] + text[i + end:]
        # ``{<tool>: {<args>}}`` or its batched ``{<tool>: [{<args>}, ...]}``
        # form: the value shape does not matter, the single key names the tool.
        if len(obj) == 1 and tool_name in obj:
            return text[:i] + text[i + end:]
    return text


_NO_RESULTS = (
    "Tool '{name}' returned no results. "
    "The information you requested was not found."
)


def _request_approval(call: ToolCall, handler: ApprovalHandler | None):
    """Return ``None`` when the call is approved, else the denial message."""
    # Not guarded: an exception in the handler must abort the run, not be
    # mistaken for a tool failure.
    verdict = False if handler is None else (yield Invoke(handler, (call,)))
    if verdict is True:
        return None
    reason = f" Reason: {verdict}" if isinstance(verdict, str) and verdict.strip() else ""
    return (
        f"Error: the call to tool '{call.name}' was denied and did not run.{reason} "
        "Do not repeat the call. Proceed without it."
    )


def _run_tool(
    call: ToolCall,
    fn: Callable | None,
    bad_arguments: Exception | None,
    hooks: AgentHooks,
    approval_handler: ApprovalHandler | None,
):
    """Run one tool call; return its :class:`ToolCallRecord` and any exception."""
    hooks.on_tool_start(call)
    yield Emit(StreamEvent("tool_start", call=call))
    status, duration, error, denial = "ok", 0.0, None, None
    if fn is not None and bad_arguments is None and needs_approval(fn):
        denial = yield from _request_approval(call, approval_handler)
    if fn is None:
        status, result = "error", f"Error: unknown tool '{call.name}'"
    elif denial is not None:
        status, result = "denied", denial
    else:
        started = time.perf_counter()
        try:
            if bad_arguments is not None:
                raise bad_arguments
            raw_result = yield Invoke(fn, kwargs=call.arguments)
            result = "" if raw_result is None else str(raw_result)
            if not result.strip():
                result = _NO_RESULTS.format(name=call.name)
        except Exception as e:
            status, error = "error", e
            result = (
                f"Error: tool '{call.name}' failed: {e}. "
                "Proceed without this tool's result using the "
                "information you already have."
            )
        duration = time.perf_counter() - started
    record = ToolCallRecord(call.name, call.arguments, result, status, duration)
    hooks.on_tool_end(record)
    yield Emit(StreamEvent("tool_end", record=record))
    return record, error


def _parse_structural_arguments(raw) -> tuple[dict, Exception | None]:
    """Decode the arguments of a structural call into ``(arguments, error)``."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        # A zero-argument tool: providers vary between omitting arguments,
        # sending null, or sending "".
        return {}, None
    try:
        args = _normalize_tool_arguments(raw)
    except Exception as e:
        return {}, e
    if args is None:
        return {}, TypeError(f"tool arguments must be a JSON object, got {raw!r}")
    return args, None


def tool_loop(
    model: str,
    messages: list,
    tools: dict[str, tuple[Callable, dict]],
    debug: bool = False,
    temperature: float | None = None,
    response_format: dict | None = None,
    max_iterations: int = _MAX_ITERATIONS,
    hooks: AgentHooks | None = None,
    single_call: bool = False,
    output: OutputSpec | None = None,
    output_retries: int = 0,
    approval_handler: ApprovalHandler | None = None,
) -> Loop:
    """The agentic loop, as a generator of effects for a driver to perform.

    With ``single_call`` the first response is the answer, whatever it holds.
    With ``output`` the answer is validated, and sent back for correction up to
    ``output_retries`` times.
    See :func:`execute_tool_loop` for the behaviour of the loop itself.
    """
    hooks = hooks or AgentHooks()
    outcome = RunResult(text="")
    tool_schemas = [schema for _, schema in tools.values()]
    text_tool_calls = 0
    iterations = 0
    overtime = 0
    # Set once tool calling is over for good and the next text is the answer.
    forced: str | None = "completed" if single_call else None

    while True:
        offer_tools = bool(tool_schemas) and forced is None and iterations < max_iterations
        if tool_schemas and forced is None and not offer_tools and debug:
            print(f"[debug] max_iterations ({max_iterations}) reached; requesting final answer without tools")

        kwargs = {"model": model, "messages": messages}
        if offer_tools:
            kwargs["tools"] = tool_schemas
        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format is not None:
            kwargs["response_format"] = response_format

        hooks.on_llm_start(messages)
        if output is not None:
            live_text = "none"  # only show an answer that validated
        elif tools and forced is None:
            live_text = "until_json"  # it may turn out to be an inline tool call
        else:
            live_text = "all"
        request = LLMRequest(kwargs, live_text)
        response = yield request
        hooks.on_llm_end(response)
        iterations += 1
        outcome.llm_calls += 1
        outcome.usage.add(getattr(response, "usage", None))
        choice = response.choices[0]
        msg = choice.message

        if forced is None and choice.finish_reason == "tool_calls" and msg.tool_calls:
            messages.append(msg)
            if held := (getattr(msg, "content", None) or "")[request.streamed_chars:]:
                yield Emit(StreamEvent("text", text=held))
            if not offer_tools:
                overtime += 1
            # Some providers keep calling tools that are no longer offered.
            # That is tolerated for a while, but must not go on forever.
            refuse = overtime > _MAX_OVERTIME_ROUNDS
            for tc in msg.tool_calls:
                name = tc.function.name
                if refuse:
                    result = (
                        "Error: the maximum number of iterations has been reached. "
                        "No further tool calls are allowed. Provide your final "
                        "answer now using the information already gathered."
                    )
                else:
                    fn, _ = tools.get(name, (None, None))
                    args, bad_arguments = _parse_structural_arguments(tc.function.arguments)
                    record, _ = yield from _run_tool(
                        ToolCall(name, args), fn, bad_arguments, hooks, approval_handler
                    )
                    outcome.tool_calls.append(record)
                    result = record.result
                    if debug and fn is None:
                        print(f"[debug] LLM called unknown tool '{name}'")
                    elif debug and record.status != "error":
                        print(f"[debug] tool '{name}' args={args} result={result}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
            if refuse:
                forced = "max_iterations"
            continue

        # No structural tool calls: check for tool call(s) emitted as inline
        # JSON text before returning the content as the final answer.
        content = msg.content
        # Only tool calls that name a registered tool are intercepted; genuine
        # JSON output that merely resembles a tool call is left as the answer.
        found = _extract_text_tool_call(content, set(tools)) if content and forced is None else None

        if found is None:
            outcome.text = content or ""
            if output is not None:
                try:
                    outcome.parsed = output.parse(outcome.text)
                except OutputValidationError as e:
                    if output_retries <= 0:
                        raise
                    output_retries -= 1
                    if debug:
                        print(f"[debug] output failed validation; retrying:\n{e.errors}")
                    messages.append({"role": "assistant", "content": outcome.text or "(empty answer)"})
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your answer does not conform to the required JSON "
                            f"Schema:\n{e.errors}\n"
                            "Reply with the corrected JSON only."
                        ),
                    })
                    continue
            if held := outcome.text[request.streamed_chars:]:
                yield Emit(StreamEvent("text", text=held))
            if getattr(choice, "finish_reason", None) == "length":
                outcome.stop_reason = "length"
            elif forced is not None:
                outcome.stop_reason = forced
            elif tool_schemas and not offer_tools:
                outcome.stop_reason = "max_iterations"
            return outcome

        # Budget exhausted: the call is valid but cannot run. Tell the model
        # why and force a single final answer without tools, instead of
        # leaking the raw tool-call JSON as the answer.
        if not offer_tools or text_tool_calls >= _MAX_TEXT_TOOL_CALLS:
            if text_tool_calls >= _MAX_TEXT_TOOL_CALLS:
                forced = "tool_call_limit"
                reason = "the maximum number of tool calls has been reached"
            else:
                forced = "max_iterations"
                reason = "the maximum number of iterations has been reached"
            if debug:
                print(f"[debug] inline tool call not executed ({reason}); forcing final answer")
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    f"Your tool call could not be executed because {reason}. "
                    "No further tool calls are allowed. Using only the "
                    "information already gathered, provide your final answer "
                    "now in the required output format, without any tool calls."
                ),
            })
            continue

        assistant_text = content
        for tool_name in dict.fromkeys(name for name, _ in found):
            assistant_text = _strip_tool_call(assistant_text, tool_name)
        assistant_text = assistant_text.strip()
        if assistant_text:
            messages.append({"role": "assistant", "content": assistant_text})

        # A model may batch several argument sets under one tool name; run
        # each and feed back one result per call. The ids carry the call
        # index because providers can reject duplicate tool_call_ids.
        for index, (tool_name, args) in enumerate(found):
            fn, _ = tools[tool_name]
            record, error = yield from _run_tool(
                ToolCall(tool_name, args), fn, None, hooks, approval_handler
            )
            outcome.tool_calls.append(record)
            if debug:
                if error is None:
                    print(f"[debug] text tool call '{tool_name}' args={args} result={record.result}")
                else:
                    print(f"[debug] text tool call '{tool_name}' raised: {error}")
            messages.append({
                "role": "tool",
                "tool_call_id": f"text_{tool_name}_{text_tool_calls}_{index}",
                "content": record.result,
            })
        text_tool_calls += 1


def execute_tool_loop(
    client,
    model: str,
    messages: list,
    tools: dict[str, tuple[Callable, dict]],
    debug: bool = False,
    temperature: float | None = None,
    response_format: dict | None = None,
    max_iterations: int = _MAX_ITERATIONS,
) -> str:
    """Run the agentic tool-calling loop and return the final text response.

    Handles both structural tool calls (via ``message.tool_calls``) and tool
    calls emitted as inline JSON text in ``message.content`` (a behavior seen
    with some OpenAI-compatible endpoints, e.g. GLM models).

    ``max_iterations`` bounds how many rounds of tool calling are allowed. Once
    the budget is spent the tools are withheld from the request, forcing the
    model to answer in text, so the loop always terminates and always returns a
    string.

    There is no way to approve calls here, so a tool marked with
    ``requires_approval`` raises ``ValueError``.
    """
    check_approval_handler(tools, None)
    return drive_sync(client, tool_loop(
        model,
        messages,
        tools,
        debug=debug,
        temperature=temperature,
        response_format=response_format,
        max_iterations=max_iterations,
    )).text
