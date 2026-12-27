"""Validation of final answers against a declared output type."""
import json
import re
from typing import Any

_FENCED_RE = re.compile(r"```(?:json)?\s*\n(.*)```", re.DOTALL | re.IGNORECASE)


class OutputValidationError(ValueError):
    """The model's answer still did not match ``output_type`` after all retries.

    ``text`` holds the last raw answer and ``errors`` describes what was wrong.
    """

    def __init__(self, text: str, errors: str):
        super().__init__(f"model output does not match the expected type:\n{errors}")
        self.text = text
        self.errors = errors


class OutputSpec:
    """Describes an output type to the model and parses answers into it."""

    def __init__(self, output_type: Any):
        # Imported here so that agents without an output_type do not depend on
        # the installed pydantic version.
        import pydantic
        if not hasattr(pydantic, "TypeAdapter"):
            raise ImportError(f"output_type requires pydantic 2 or newer, found {pydantic.VERSION}")
        self._validation_error = pydantic.ValidationError
        self._adapter = pydantic.TypeAdapter(output_type)
        schema = json.dumps(self._adapter.json_schema(), ensure_ascii=False)
        self.instructions = (
            "Your final answer must be a single JSON value that conforms to the "
            "JSON Schema below. Output only the JSON, with no other text.\n"
            f"<output_schema>\n{schema}\n</output_schema>"
        )

    def parse(self, text: str) -> Any:
        """Validate ``text``, raising :class:`OutputValidationError` on mismatch."""
        try:
            return self._adapter.validate_json(text)
        except self._validation_error as e:
            error = e
        # Models often wrap JSON in a Markdown fence despite instructions.
        fenced = _FENCED_RE.search(text)
        if fenced:
            try:
                return self._adapter.validate_json(fenced.group(1))
            except self._validation_error as e:
                error = e
        raise OutputValidationError(text, "\n".join(
            f"- {'.'.join(map(str, item['loc'])) or '(root)'}: {item['msg']}"
            for item in error.errors()
        ))
