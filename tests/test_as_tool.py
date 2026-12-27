"""Tests for using one agent as a tool of another."""
import pytest

from fakes import call, make_agent, text
from llm_agent_base import AgentBase, LLMConnectionConfig, build_tool_schema


def _researcher(**kwargs):
    return make_agent(system_prompt="researcher", **kwargs)


def test_schema(llm):
    fn = _researcher().as_tool("research", "Look things up.\nUse for facts.")
    schema = build_tool_schema(fn)["function"]
    assert (schema["name"], schema["description"]) == ("research", "Look things up.\nUse for facts.")
    assert schema["parameters"]["required"] == ["task"]
    assert schema["parameters"]["properties"]["task"]["description"].startswith("Complete")




@pytest.mark.parametrize("per_call", [False, True])
def test_delegation(llm, per_call):
    lead, researcher = make_agent(system_prompt="lead"), _researcher()
    tool = researcher.as_tool("research", "Look things up.")
    extra = None
    if per_call:
        extra = {"research": (tool, build_tool_schema(tool))}
    else:
        lead.register_tool(tool)

    llm.responses = [call(("research", {"task": "find x"})), text("x is 1"), text("answer: 1")]
    result = lead.run_detailed("what is x?", extra_tools=extra)

    assert result.text == "answer: 1"
    assert result.tool_calls[0].result == "x is 1"
    # The sub-agent gets its own prompt and the task, nothing from the parent.
    assert llm.requests[1]["messages"] == [
        {"role": "system", "content": "researcher"},
        {"role": "user", "content": "find x"},
    ]
    assert researcher._conversation_messages == []


def test_subagent_failure_is_reported_to_the_parent(llm):
    lead = make_agent()
    lead.register_tool(_researcher(output_type=int, output_retries=0).as_tool("research", "d"))
    llm.responses = [call(("research", {"task": "t"})), text("not a number"), text("sorry")]
    result = lead.run_detailed("hi")
    assert (result.text, result.tool_calls[0].status) == ("sorry", "error")


def test_respects_run_override(llm):
    class Custom(AgentBase):
        def run(self, prompt, files=None):
            return f"custom {prompt}"

    agent = Custom("s", LLMConnectionConfig(model="m", api_key="k"))
    assert agent.as_tool("t", "d")("x") == "custom x"


@pytest.mark.parametrize("name, description", [("has space", "d"), ("", "d"), ("ok", "  ")])
def test_rejects_unusable_names_and_descriptions(llm, name, description):
    with pytest.raises(ValueError):
        make_agent().as_tool(name, description)
