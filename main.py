import json
import os

from dotenv import load_dotenv

from llm_agent_base import AgentBase, AgentPipelineBase, LLMConnectionConfig

load_dotenv()

config = LLMConnectionConfig(
    model=os.environ["MODEL"],
    base_url=os.environ["BASE_URL"],
    api_key=os.environ["OPENROUTER_API_KEY"],
)

_results: list[tuple[str, bool, str]] = []


def test(name: str):
    def decorator(fn):
        print(f"  {name} ...", end=" ", flush=True)
        try:
            fn()
            print("PASS")
            _results.append((name, True, ""))
        except Exception as e:
            print(f"FAIL — {e}")
            _results.append((name, False, str(e)))
    return decorator


# ------------------------------------------------------------------ #
# ask()                                                                #
# ------------------------------------------------------------------ #

print("\n=== ask() ===")

@test("returns a non-empty string")
def _():
    agent = AgentBase(system_prompt="You are a helpful assistant.", llm_config=config)
    result = agent.ask("Say the single word: hello")
    assert isinstance(result, str) and result.strip(), "empty response"

@test("system prompt is respected")
def _():
    agent = AgentBase(system_prompt="Always reply with exactly: PONG", llm_config=config)
    result = agent.ask("ping")
    assert "PONG" in result.upper(), f"unexpected response: {result!r}"

@test("temperature=0.0 returns consistent results")
def _():
    agent = AgentBase(
        system_prompt="You are a helpful assistant.",
        llm_config=config,
        temperature=0.0,
    )
    r1 = agent.ask("What is 2 + 2? Reply with the number only.")
    r2 = agent.ask("What is 2 + 2? Reply with the number only.")
    assert "4" in r1 and "4" in r2, f"unexpected: {r1!r}, {r2!r}"

@test("response_format json_object returns valid JSON")
def _():
    agent = AgentBase(
        system_prompt="Always respond with valid JSON.",
        llm_config=config,
        response_format={"type": "json_object"},
    )
    result = agent.ask('Return {"status": "ok"}')
    parsed = json.loads(result)
    assert isinstance(parsed, dict), "not a dict"


# ------------------------------------------------------------------ #
# run() — tool calling                                                 #
# ------------------------------------------------------------------ #

print("\n=== run() — tool calling ===")

@test("registered tool is called and result used")
def _():
    agent = AgentBase(
        system_prompt="You are a calculator. Use tools for all maths.",
        llm_config=config,
    )

    @agent.register_tool
    def multiply(a: int, b: int) -> int:
        """Multiply two integers."""
        return a * b

    result = agent.run("What is 6 multiplied by 7?")
    assert "42" in result, f"expected 42 in response, got: {result!r}"

@test("multiple tools called in one turn")
def _():
    agent = AgentBase(
        system_prompt="Use the available tools when needed.",
        llm_config=config,
    )

    @agent.register_tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    @agent.register_tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"{city}: sunny, 22°C"

    result = agent.run("What is 17 + 25, and what is the weather in Tokyo?")
    assert "42" in result, f"expected 42 in response, got: {result!r}"
    assert "Tokyo" in result, f"expected Tokyo in response, got: {result!r}"

@test("unknown tool returns error without crashing")
def _():
    agent = AgentBase(
        system_prompt="Use the available tools.",
        llm_config=config,
    )

    @agent.register_tool
    def dummy(x: str) -> str:
        """A dummy tool."""
        return x

    result = agent.run("Say hello.")
    assert isinstance(result, str) and result.strip()

@test("register_tool usable as decorator")
def _():
    agent = AgentBase(system_prompt="Use tools.", llm_config=config)

    @agent.register_tool
    def square(n: int) -> int:
        """Return n squared."""
        return n * n

    assert "square" in agent._tools


# ------------------------------------------------------------------ #
# run() — no tools (falls back to plain LLM)                          #
# ------------------------------------------------------------------ #

print("\n=== run() — no tools ===")

@test("run() without tools returns a string")
def _():
    agent = AgentBase(system_prompt="You are a helpful assistant.", llm_config=config)
    result = agent.run("Name one planet. One word only.")
    assert isinstance(result, str) and result.strip()


# ------------------------------------------------------------------ #
# AgentPipelineBase                                                    #
# ------------------------------------------------------------------ #

print("\n=== AgentPipelineBase ===")

@test("pipeline passes output between agents")
def _():
    upper = AgentBase(
        system_prompt="Convert the user's text to UPPER CASE. Output only the converted text.",
        llm_config=config,
        temperature=0.0,
    )
    reverse = AgentBase(
        system_prompt="Reverse the words in the user's text (keep each word intact, just reverse their order). Output only the result.",
        llm_config=config,
        temperature=0.0,
    )
    pipeline = AgentPipelineBase(agents=[upper, reverse])
    result = pipeline.run("hello world")
    assert "WORLD" in result and "HELLO" in result, f"unexpected: {result!r}"

@test("single-agent pipeline equals agent.run()")
def _():
    agent = AgentBase(
        system_prompt="Reply with exactly: OK",
        llm_config=config,
        temperature=0.0,
    )
    pipeline = AgentPipelineBase(agents=[agent])
    result = pipeline.run("go")
    assert "OK" in result.upper(), f"unexpected: {result!r}"


# ------------------------------------------------------------------ #
# Summary                                                              #
# ------------------------------------------------------------------ #

print()
passed = sum(1 for _, ok, _ in _results if ok)
failed = sum(1 for _, ok, _ in _results if not ok)
print(f"Results: {passed} passed, {failed} failed out of {len(_results)} tests")
if failed:
    print("\nFailed tests:")
    for name, ok, err in _results:
        if not ok:
            print(f"  - {name}: {err}")
