"""Tests for Reviewer."""
import pytest

from fakes import call, make_agent, text, usage
from llm_agent_base import Review, Reviewer, ReviewError, RunLimits


def _verdicts(*verdicts):
    """A reviewer function giving scripted verdicts and noting what it saw."""
    left, seen = list(verdicts), []

    def check(request, answer):
        seen.append((request, answer))
        return left.pop(0)
    check.seen = seen
    return check


NO, YES = Review(False, "cite a source"), Review(True)


@pytest.mark.parametrize("method", ["run_detailed", "chat_detailed"])
def test_rejected_answer_is_revised(llm, method):
    check = _verdicts(NO, YES)
    llm.responses = [text("first"), text("second")]
    agent = make_agent(reviewer=Reviewer(check))
    result = getattr(agent, method)("hi")
    assert (result.text, result.review, result.llm_calls) == ("second", YES, 2)
    assert check.seen == [("hi", "first"), ("hi", "second")]
    assert "cite a source" in llm.requests[1]["messages"][-1]["content"]
    if method == "chat_detailed":
        assert [m["content"] for m in agent._conversation_messages] == ["hi", "second"]


@pytest.mark.parametrize("rounds", [0, 2])
def test_last_answer_is_returned_marked_as_rejected(llm, rounds):
    llm.responses = [text(str(n)) for n in range(rounds + 1)]
    check = _verdicts(*[NO] * (rounds + 1))
    result = make_agent(reviewer=Reviewer(check, max_rounds=rounds)).run_detailed("hi")
    assert (result.text, result.review.approved) == (str(rounds), False)


def test_agent_as_reviewer(llm):
    critic = make_agent(system_prompt="critic")
    llm.responses = [
        text("first", usage=usage(1, 0)),
        text('Hm. ```json\n{"approved": false, "feedback": "wrong"}\n```', usage=usage(10, 0)),
        text("second", usage=usage(1, 0)), text('{"approved": true}', usage=usage(10, 0)),
    ]
    result = make_agent(reviewer=Reviewer(critic)).run_detailed("the {request}")
    assert (result.text, result.review.approved) == ("second", True)
    system, prompt = llm.requests[1]["messages"]
    assert system["content"] == "critic"
    assert "the {request}" in prompt["content"] and "first" in prompt["content"]
    assert (result.usage.total_tokens, result.total_usage.total_tokens) == (2, 22)


@pytest.mark.parametrize("verdict", ["looks good", '{"approved": "yes"}', '{"ok": true}'])
def test_unusable_verdict_aborts(llm, verdict):
    llm.responses = [text("first"), text(verdict), text(verdict)]
    agent = make_agent(reviewer=Reviewer(make_agent()))
    with pytest.raises(ReviewError):
        agent.chat("hi")
    assert agent._conversation_messages == []


def test_failing_or_wrong_function_aborts(llm):
    def broken(request, answer):
        raise RuntimeError("down")

    llm.responses = [text("a"), text("b")]
    with pytest.raises(RuntimeError, match="down"):
        make_agent(reviewer=Reviewer(broken)).run("hi")
    with pytest.raises(TypeError, match="must return a Review"):
        make_agent(reviewer=Reviewer(lambda r, a: True)).run("hi")


def test_output_is_validated_before_and_after_review(llm):
    check = _verdicts(NO, YES)
    llm.responses = [text("bad"), text("1"), text("bad"), text("2")]
    result = make_agent(output_type=int, reviewer=Reviewer(check)).run_detailed("hi")
    assert (result.parsed, [answer for _, answer in check.seen]) == (2, ["1", "2"])


def test_tools_can_be_used_for_the_revision(llm):
    agent = make_agent(reviewer=Reviewer(_verdicts(NO, YES)))

    @agent.register_tool
    def look():
        return "found"

    llm.responses = [text("first"), call(("look", {})), text("second")]
    assert agent.run_detailed("hi").tool_calls[0].result == "found"


def test_no_revision_once_the_token_limit_is_reached(llm):
    llm.responses = [text("first", usage=usage(99, 1))]
    agent = make_agent(reviewer=Reviewer(_verdicts(NO)), limits=RunLimits(max_total_tokens=100))
    result = agent.run_detailed("hi")
    assert (result.text, result.review) == ("first", NO)


def test_ask_is_not_reviewed(llm):
    llm.responses = [text("ok")]
    assert make_agent(reviewer=Reviewer(_verdicts())).ask_detailed("hi").review is None


def test_rejects_unsuitable_reviewers(llm):
    for bad, error in ((3, TypeError), (make_agent(output_type=int), ValueError)):
        with pytest.raises(error):
            Reviewer(bad)
    with pytest.raises(ValueError):
        Reviewer(lambda r, a: YES, max_rounds=-1)
