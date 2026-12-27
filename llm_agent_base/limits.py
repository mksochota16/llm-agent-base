"""Opt-in limits on how much a single run may consume."""
from dataclasses import dataclass
from typing import Optional

# Flat allowance per attached image: its base64 length says nothing about cost.
_IMAGE_TOKENS = 1_000
_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class RunLimits:
    """Limits for one run. ``None`` means unlimited.

    They are checked between steps: a request or tool that is already running is
    never cut off, so a run can end slightly above a limit. Once a limit is
    reached, the model is asked for a final answer without further tool calls.
    """

    max_total_tokens: Optional[int] = None
    max_seconds: Optional[float] = None
    max_tool_calls: Optional[int] = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None, got {value}")


def _field(message, name):
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)


def estimate_tokens(messages: list) -> int:
    """Rough token count of ``messages``, for providers that report no usage."""
    chars = images = 0
    for message in messages:
        content = _field(message, "content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    chars += len(part["text"])
                else:
                    images += 1
        for call in _field(message, "tool_calls") or []:
            function = _field(call, "function")
            chars += len(_field(function, "name") or "") + len(str(_field(function, "arguments") or ""))
    return chars // _CHARS_PER_TOKEN + images * _IMAGE_TOKENS
