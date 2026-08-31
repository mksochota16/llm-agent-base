import inspect
import json
import re
from enum import Enum
from typing import Callable, Literal, Union, get_args, get_origin, get_type_hints

_MAX_TEXT_TOOL_CALLS = 5
_MAX_ITERATIONS = 10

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


def _extract_text_tool_call(text: str) -> list[tuple[str, dict]] | None:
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

    Returns a list of ``(tool_name, arguments_dict)`` tuples, or ``None``.
    """
    if not text or "{" not in text:
        return None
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
        if isinstance(name, str):
            batch = _tool_argument_batch(obj.get("arguments"))
            if batch is not None:
                return [(name, args) for args in batch]
        if len(obj) == 1:
            key, value = next(iter(obj.items()))
            if isinstance(key, str):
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
    """
    tool_schemas = [schema for _, schema in tools.values()]
    text_tool_calls = 0
    iterations = 0

    while True:
        offer_tools = bool(tool_schemas) and iterations < max_iterations
        if tool_schemas and not offer_tools and debug:
            print(f"[debug] max_iterations ({max_iterations}) reached; requesting final answer without tools")

        kwargs = {"model": model, "messages": messages}
        if offer_tools:
            kwargs["tools"] = tool_schemas
        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format is not None:
            kwargs["response_format"] = response_format

        response = client.chat.completions.create(**kwargs)
        iterations += 1
        choice = response.choices[0]
        msg = choice.message

        # Structural tool calls: execute and feed back (existing behavior).
        if choice.finish_reason == "tool_calls" and msg.tool_calls:
            messages.append(msg)
            for tc in msg.tool_calls:
                fn, _ = tools.get(tc.function.name, (None, None))
                if fn is None:
                    result = f"Error: unknown tool '{tc.function.name}'"
                    if debug:
                        print(f"[debug] LLM called unknown tool '{tc.function.name}'")
                else:
                    try:
                        raw = tc.function.arguments
                        if raw is None or (isinstance(raw, str) and not raw.strip()):
                            # A zero-argument tool: providers vary between
                            # omitting arguments, sending null, or sending "".
                            args = {}
                        else:
                            args = _normalize_tool_arguments(raw)
                            if args is None:
                                raise TypeError(
                                    "tool arguments must be a JSON object, got "
                                    f"{raw!r}"
                                )
                        raw_result = fn(**args)
                        result = "" if raw_result is None else str(raw_result)
                        if not result.strip():
                            result = (
                                f"Tool '{tc.function.name}' returned no results. "
                                "The information you requested was not found."
                            )
                        if debug:
                            print(f"[debug] tool '{tc.function.name}' args={args} result={result}")
                    except Exception as e:
                        result = (
                            f"Error: tool '{tc.function.name}' failed: {e}. "
                            "Proceed without this tool's result using the "
                            "information you already have."
                        )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
            continue

        # No structural tool calls: check for tool call(s) emitted as inline
        # JSON text before returning the content as the final answer.
        content = msg.content
        found = _extract_text_tool_call(content) if content else None

        if found is not None:
            # Unknown tool(s): report the error back (mirroring the structural
            # branch) so the model can recover, instead of leaking the raw JSON.
            unknown = [name for name, _ in found if name not in tools]
            if unknown:
                messages.append({"role": "assistant", "content": content})
                for name in unknown:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": f"text_{name}_{text_tool_calls}",
                        "content": (
                            f"Error: unknown tool '{name}'. "
                            f"Available tools: {', '.join(sorted(tools))}. "
                            "Do not call unavailable tools; proceed with the "
                            "information you already have."
                        ),
                    })
                    if debug:
                        print(f"[debug] LLM called unknown text tool '{name}'")
                text_tool_calls += 1
                continue

            # Budget exhausted: the call is valid but cannot run. Tell the model
            # why and force a single final answer without tools, instead of
            # leaking the raw tool-call JSON as the answer.
            if not offer_tools or text_tool_calls >= _MAX_TEXT_TOOL_CALLS:
                reason = (
                    "the maximum number of tool calls has been reached"
                    if text_tool_calls >= _MAX_TEXT_TOOL_CALLS
                    else "the maximum number of iterations has been reached"
                )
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
                # One final call with tools withheld so the model must answer in
                # text. Returns immediately: the budget counters are not
                # advanced here, so continuing would loop without progress.
                final_kwargs = {"model": model, "messages": messages}
                if temperature is not None:
                    final_kwargs["temperature"] = temperature
                if response_format is not None:
                    final_kwargs["response_format"] = response_format
                final = client.chat.completions.create(**final_kwargs)
                return final.choices[0].message.content or ""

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
                try:
                    raw_result = fn(**args)
                    result = "" if raw_result is None else str(raw_result)
                    if not result.strip():
                        result = (
                            f"Tool '{tool_name}' returned no results. "
                            "The information you requested was not found."
                        )
                    if debug:
                        print(f"[debug] text tool call '{tool_name}' args={args} result={result}")
                except Exception as e:
                    result = (
                        f"Error: tool '{tool_name}' failed: {e}. "
                        "Proceed without this tool's result using the "
                        "information you already have."
                    )
                    if debug:
                        print(f"[debug] text tool call '{tool_name}' raised: {e}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": f"text_{tool_name}_{text_tool_calls}_{index}",
                    "content": result,
                })
            text_tool_calls += 1
            continue

        return content or ""
