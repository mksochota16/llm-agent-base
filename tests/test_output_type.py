"""Tests for output_type validation and correction retries."""
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from fakes import call, make_agent, text
from llm_agent_base import OutputValidationError


class City(BaseModel):
    name: str
    population: int


GOOD = '{"name": "Oslo", "population": 700000}'
BAD = '{"name": "Oslo", "population": "many"}'
OSLO = City(name="Oslo", population=700000)


@pytest.mark.parametrize("method", ["run_detailed", "chat_detailed", "ask_detailed"])
def test_parsed_result_and_schema_in_prompt(llm, method):
    llm.responses = [text(GOOD)]
    result = getattr(make_agent(output_type=City), method)("hi")
    assert (result.parsed, result.text) == (OSLO, GOOD)
    system = llm.requests[0]["messages"][0]["content"]
    assert system.startswith("s\n\n") and '"population"' in system
    assert "response_format" not in llm.requests[0]


@pytest.mark.parametrize("answer", [
    f"```json\n{GOOD}\n```", f"```\n{GOOD}```", f"Here you go:\n```JSON\n{GOOD}\n```\nEnjoy!", f"\n {GOOD} \n",
])
def test_accepts_wrapped_json(llm, answer):
    llm.responses = [text(answer)]
    assert make_agent(output_type=City).run_detailed("hi").parsed == OSLO


def test_json_containing_a_fence_is_not_mangled(llm):
    llm.responses = [text('{"name": "```\\nx```", "population": 1}')]
    assert make_agent(output_type=City).run_detailed("hi").parsed.name == "```\nx```"


def test_generic_types(llm):
    llm.responses = [text(f"[{GOOD}]")]
    assert make_agent(output_type=list[City]).run_detailed("hi").parsed == [OSLO]


@pytest.mark.parametrize("method", ["run_detailed", "ask_detailed"])
def test_retry_shows_the_errors(llm, method):
    llm.responses = [text(BAD), text(GOOD)]
    result = getattr(make_agent(output_type=City), method)("hi")
    assert (result.parsed, result.llm_calls) == (OSLO, 2)
    answer, correction = llm.requests[1]["messages"][-2:]
    assert answer == {"role": "assistant", "content": BAD}
    assert correction["role"] == "user" and "- population:" in correction["content"]


@pytest.mark.parametrize("retries", [0, 2])
def test_raises_when_retries_run_out(llm, retries):
    llm.responses = [text(None)] * retries + [text(BAD)]
    agent = make_agent(output_type=City, output_retries=retries)
    with pytest.raises(OutputValidationError, match="population") as info:
        agent.chat("hi")
    assert info.value.text == BAD
    assert len(llm.requests) == retries + 1
    assert agent._conversation_messages == []


def test_chat_history_omits_failed_attempts(llm):
    llm.responses = [text(BAD), text(GOOD)]
    agent = make_agent(output_type=City)
    assert agent.chat("hi") == GOOD
    assert [m["content"] for m in agent._conversation_messages] == ["hi", GOOD]


def test_works_with_tools_and_after_a_forced_answer(llm):
    llm.responses = [call(("ping", {})), text('{"ping": {}}'), text(BAD), text(GOOD)]
    agent = make_agent(output_type=City, max_iterations=1)

    @agent.register_tool
    def ping():
        return "pong"

    result = agent.run_detailed("hi")
    assert (result.parsed, result.stop_reason, len(result.tool_calls)) == (OSLO, "max_iterations", 1)
    assert "tools" not in llm.requests[-1]


def test_rejects_negative_retries(llm):
    with pytest.raises(ValueError, match="output_retries"):
        make_agent(output_type=City, output_retries=-1)


def test_old_pydantic_only_matters_with_output_type(llm, monkeypatch):
    monkeypatch.setitem(sys.modules, "pydantic", SimpleNamespace(VERSION="1.10"))
    make_agent()
    with pytest.raises(ImportError, match="pydantic 2"):
        make_agent(output_type=City)
