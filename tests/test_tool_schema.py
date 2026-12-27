"""Unit tests for build_tool_schema: type mapping and docstring parsing."""
from enum import Enum
from typing import Literal, Optional

from llm_agent_base.tool_calling import _parse_docstring, build_tool_schema


class Unit(str, Enum):
    CELSIUS = "celsius"
    FAHRENHEIT = "fahrenheit"


def _props(fn):
    return build_tool_schema(fn)["function"]["parameters"]["properties"]


# ---------------------------------------------------------------------------
# Type -> JSON Schema
# ---------------------------------------------------------------------------

class TestTypeMapping:
    def test_scalars(self):
        def fn(a: str, b: int, c: float, d: bool): ...
        p = _props(fn)
        assert p["a"] == {"type": "string"}
        assert p["b"] == {"type": "integer"}
        assert p["c"] == {"type": "number"}
        assert p["d"] == {"type": "boolean"}

    def test_typed_list_gets_items(self):
        """Strict providers reject an array without `items`."""
        def fn(tags: list[str], counts: list[int]): ...
        p = _props(fn)
        assert p["tags"] == {"type": "array", "items": {"type": "string"}}
        assert p["counts"] == {"type": "array", "items": {"type": "integer"}}

    def test_bare_list_has_no_items(self):
        def fn(tags: list): ...
        assert _props(fn)["tags"] == {"type": "array"}

    def test_literal_becomes_enum(self):
        def fn(mode: Literal["any", "all", "min"] = "any"): ...
        assert _props(fn)["mode"] == {"type": "string", "enum": ["any", "all", "min"]}

    def test_enum_class_becomes_enum(self):
        def fn(unit: Unit = Unit.CELSIUS): ...
        assert _props(fn)["unit"] == {"type": "string", "enum": ["celsius", "fahrenheit"]}

    def test_optional_is_unwrapped_and_not_required(self):
        def fn(a: str, b: Optional[int] = None): ...
        schema = build_tool_schema(fn)["function"]["parameters"]
        assert schema["properties"]["b"] == {"type": "integer"}
        assert schema["required"] == ["a"]

    def test_nested_list_items(self):
        def fn(rows: list[list[str]]): ...
        assert _props(fn)["rows"] == {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
        }

    def test_unannotated_defaults_to_string(self):
        def fn(a): ...
        assert _props(fn)["a"] == {"type": "string"}


# ---------------------------------------------------------------------------
# Docstring parsing
# ---------------------------------------------------------------------------

class TestDocstringParsing:
    def test_plain_docstring_is_whole_description(self):
        def fn(city: str):
            """Return the current weather for a given city."""
        f = build_tool_schema(fn)["function"]
        assert f["description"] == "Return the current weather for a given city."
        assert "description" not in f["parameters"]["properties"]["city"]

    def test_google_args_section(self):
        def fn(city: str, days: int = 1):
            """Return the forecast.

            Args:
                city: Name of the city.
                days: Days ahead.
            """
        f = build_tool_schema(fn)["function"]
        assert f["description"] == "Return the forecast."
        assert f["parameters"]["properties"]["city"]["description"] == "Name of the city."
        assert f["parameters"]["properties"]["days"]["description"] == "Days ahead."

    def test_google_typed_args_section(self):
        def fn(city: str):
            """Summary.

            Args:
                city (str): Name of the city.
            """
        assert _props(fn)["city"]["description"] == "Name of the city."

    def test_multiline_param_description_is_joined(self):
        def fn(days: int):
            """Summary.

            Args:
                days: How many days ahead. Must be
                    between 1 and 14.
            """
        assert _props(fn)["days"]["description"] == "How many days ahead. Must be between 1 and 14."

    def test_sphinx_params(self):
        def fn(query: str, limit: int = 10):
            """Search the archive.

            :param query: The search string.
            :param limit: Maximum rows.
            """
        f = build_tool_schema(fn)["function"]
        assert f["description"] == "Search the archive."
        assert f["parameters"]["properties"]["query"]["description"] == "The search string."
        assert f["parameters"]["properties"]["limit"]["description"] == "Maximum rows."

    def test_trailing_sections_excluded_from_description(self):
        """Returns:/Raises: bodies must not leak into the tool description."""
        def fn(city: str):
            """Return the forecast.

            Args:
                city: Name of the city.

            Returns:
                A human-readable forecast.

            Raises:
                ValueError: If the city is unknown.
            """
        f = build_tool_schema(fn)["function"]
        assert f["description"] == "Return the forecast."
        assert set(f["parameters"]["properties"]) == {"city"}

    def test_multi_paragraph_summary_preserved(self):
        def fn(a: str):
            """First line.

            Second paragraph.

            Args:
                a: Thing.
            """
        assert build_tool_schema(fn)["function"]["description"] == "First line.\n\nSecond paragraph."

    def test_no_docstring(self):
        def fn(a: str): ...
        assert build_tool_schema(fn)["function"]["description"] == ""

    def test_parse_docstring_empty(self):
        assert _parse_docstring("") == ("", {})
        assert _parse_docstring(None) == ("", {})

    def test_colon_in_summary_is_not_a_param(self):
        def fn(a: str):
            """Note: this returns quickly."""
        f = build_tool_schema(fn)["function"]
        assert f["description"] == "Note: this returns quickly."
        assert "description" not in f["parameters"]["properties"]["a"]
