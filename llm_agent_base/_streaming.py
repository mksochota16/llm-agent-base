"""Rebuilds a chat completion from its streamed chunks."""
import re

from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

# Where an inline tool call may begin: at "{", including a code fence or list
# bracket leading up to it. Also matches such a prefix at the very end of the
# text, since the "{" may arrive with the next chunk.
_MAYBE_TOOL_CALL_RE = re.compile(r"(?:`{1,3}\w*\s*)?(?:\[\s*)?(?:\{|\Z)")


class ResponseAssembler:
    """Collects chunks and decides which text can be shown immediately.

    ``live_text`` is one of:

    - ``"all"``: release text as it arrives
    - ``"until_json"``: hold text back from the first possible inline tool call
    - ``"none"``: hold everything back

    The loop emits held text itself once it knows that it is part of the answer.
    """

    def __init__(self, live_text: str):
        self._live_text = live_text
        self._text = ""
        self._calls: list[dict] = []
        self._call_by_index: dict = {}
        self._finish_reason = None
        self._usage = None
        self._meta: dict = {"id": "", "created": 0, "model": ""}
        self.released = 0  # number of characters handed out by add()

    def add(self, chunk) -> str:
        """Take in one chunk and return the text that can be shown now."""
        for key in self._meta:
            self._meta[key] = getattr(chunk, key, None) or self._meta[key]
        self._usage = getattr(chunk, "usage", None) or self._usage
        # The chunk carrying usage has no choices.
        if not chunk.choices:
            return ""
        choice = chunk.choices[0]
        self._finish_reason = getattr(choice, "finish_reason", None) or self._finish_reason
        delta = choice.delta
        if delta is None:
            return ""
        for part in getattr(delta, "tool_calls", None) or []:
            self._add_tool_call(part)
        if not getattr(delta, "content", None):
            return ""
        self._text += delta.content
        return self._release()

    def _release(self) -> str:
        if self._live_text == "none":
            return ""
        end = len(self._text)
        if self._live_text == "until_json":
            match = _MAYBE_TOOL_CALL_RE.search(self._text, self.released)
            end = match.start()
            if match.group().endswith("{"):
                self._live_text = "none"
        piece = self._text[self.released:end]
        self.released = end
        return piece

    def _add_tool_call(self, part) -> None:
        index = getattr(part, "index", None)
        call = self._call_by_index.get(index)
        # Some providers send every call with the same index, or none at all, so
        # a new id also starts a new call.
        if call is None or (part.id and call["id"] and part.id != call["id"]):
            call = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            self._calls.append(call)
            self._call_by_index[index] = call
        call["id"] = call["id"] or part.id or ""
        if part.function is not None:
            call["function"]["name"] = call["function"]["name"] or part.function.name or ""
            call["function"]["arguments"] += part.function.arguments or ""

    def response(self) -> ChatCompletion:
        message: dict = {"role": "assistant", "content": self._text or None}
        if self._calls:
            for number, call in enumerate(self._calls):
                call["id"] = call["id"] or f"call_{number}"
            message["tool_calls"] = self._calls
        return ChatCompletion.model_construct(
            **self._meta,
            object="chat.completion",
            choices=[Choice.model_construct(
                index=0,
                finish_reason=self._finish_reason,
                message=ChatCompletionMessage.model_validate(message),
            )],
            usage=self._usage,
        )
