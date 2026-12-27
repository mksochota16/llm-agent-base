# llm-agent-base

A lightweight Python library for building LLM agents with tool calling and retrieval-augmented generation (RAG). Works with any OpenAI-compatible API (OpenRouter, OpenAI, Ollama, etc.).

Available on PyPI: https://pypi.org/project/llm-agent-base/

## Installation

```bash
pip install llm-agent-base
```

## Features

- **Simple LLM calls** — single-call `ask()` with optional knowledge retrieval for straightforward completions
- **Agentic loop** — `run()` with knowledge retrieval and tool calling until a final text response
- **Conversational chat** — `chat()` maintains conversation history across calls; `reset_conversation()` starts fresh
- **File attachments** — pass images, PDFs, and text files directly to `ask()`, `run()`, or `chat()` via the `files` parameter
- **Tool calling** — register plain Python functions as LLM-callable tools; schemas are built automatically from type hints and docstrings, including per-parameter descriptions and enum values
- **Tool approval** — require a person or policy to confirm sensitive tool calls
- **Robust inline tool calls** — handles models that emit tool calls as JSON text (e.g. GLM), including batched and variant-encoded arguments, while gating on the tool registry so genuine JSON output is never mistaken for a malformed call
- **RAG** — ingest a folder of documents (`.txt`, `.md`, `.json`, `.pdf`) into a FAISS vector index and inject relevant chunks into every prompt
- **Incremental re-indexing** — edit a document and only that file is re-embedded; unchanged chunks keep their vectors
- **Knowledge search tool** — when a knowledge base is configured, the agent automatically gains a `search_knowledge` tool (semantic/vector) and a `read_knowledge_files` tool (keyword search returning full file contents); both are optional and independently toggleable
- **Streaming and async** — receive text and tool events as they happen, and use `async` tools
- **Agents as tools** — let one agent delegate tasks to another
- **Long runs** — token and time limits, saved state, pausing for approval and compaction of old context
- **Agent teams** — run several specialists or tools at once
- **Planning and review** — a visible task list, and a check of the answer before you get it
- **Pipelines** — chain multiple agents so each agent's output becomes the next agent's input
- **Temperature control** — set per-agent temperature for precise or creative responses
- **Response format** — enforce JSON output or structured schemas via the OpenAI response format API
- **Validated output** — get answers as Pydantic objects, with automatic correction retries
- **Detailed results and hooks** — inspect token usage, tool calls and the stop reason, or follow a call as it runs
- **Debug mode** — optional logging of tool calls and knowledge retrievals

## Quick start

```python
from llm_agent_base import AgentBase, LLMConnectionConfig

config = LLMConnectionConfig(model="openai/gpt-4o-mini", api_key="...")

agent = AgentBase(
    system_prompt="You are a helpful assistant.",
    llm_config=config,
)

# Simple one-shot call
print(agent.ask("What is the capital of France?"))

# Full agentic loop (knowledge retrieval + tool calling)
print(agent.run("What is the capital of France?"))
```

The default `base_url` points to [OpenRouter](https://openrouter.ai), which gives access to many models through a single API key. You can swap it for the OpenAI base URL or any other compatible endpoint.

## Usage

### Simple LLM call

`ask()` makes a single completion call with no tool calling. If a knowledge base is configured, relevant chunks are automatically retrieved and injected as context.

```python
from llm_agent_base import AgentBase, LLMConnectionConfig

config = LLMConnectionConfig(model="openai/gpt-4o-mini", api_key="...")

agent = AgentBase(system_prompt="You are a helpful assistant.", llm_config=config)
print(agent.ask("Summarise the water cycle in one sentence."))
```

### Temperature and response format

```python
# Low temperature for deterministic, factual responses
precise = AgentBase(
    system_prompt="You are a helpful assistant.",
    llm_config=config,
    temperature=0.1,
)

# High temperature for creative responses
creative = AgentBase(
    system_prompt="You are a poet.",
    llm_config=config,
    temperature=1.4,
)

# Enforce JSON output
json_agent = AgentBase(
    system_prompt="Always respond with valid JSON.",
    llm_config=config,
    response_format={"type": "json_object"},
)
print(json_agent.ask('Return {"city": "Paris", "country": "France"}'))
```

### Tool calling

Register any Python function as a tool. The function name becomes the tool name, the docstring becomes its description, and the type hints define the parameter schema.

Schema generation reads more than the bare type. A docstring `Args:` section (Google style) or `:param name:` lines (Sphinx style) become per-parameter descriptions, `Literal` and `Enum` annotations become `enum` constraints, and `list[str]` gets a proper `items` type — which strict endpoints require and which measurably improves how accurately the model fills arguments. `Returns:`/`Raises:` sections are kept out of the tool description.

```python
@agent.register_tool
def search_orders(customer: str, status: Literal["open", "shipped", "cancelled"] = "open") -> str:
    """Look up a customer's orders.

    Args:
        customer: The customer's account ID.
        status: Which order state to filter on.
    """
```

The tool-calling loop handles both the standard OpenAI `tool_calls` field and the fallback case where a model emits a tool call as inline JSON text in the message content — a behaviour seen on some OpenAI-compatible endpoints (e.g. GLM models). Both of these inline shapes are recognised:

```json
{"name": "get_weather", "arguments": {"city": "Tokyo"}}
{"get_weather": {"city": "Tokyo"}}
```

The second form — the tool name as the single top-level key, arguments as the nested object — is also produced by GLM models. Either shape may **batch** several calls to the same tool by supplying a list of argument objects (`{"get_weather": [{"city": "Tokyo"}, {"city": "Paris"}]}`); each is executed and fed back with a distinct id, and a batch counts as one round against the safety cap. The arguments payload is also normalised across common variants — a single-element list wrapper (`[{"city": "Tokyo"}]`) or a double-encoded JSON string — so a recoverable call is not silently dropped.

Crucially, an inline call is only intercepted when its tool name matches a **registered** tool. Because both shapes are indistinguishable from ordinary JSON a model might emit as its genuine answer (`{"result": {...}}` or `{"name": "Alice", "arguments": {...}}`), gating on the tool registry ensures real JSON output is returned unchanged rather than mistaken for a malformed tool call. When a call *is* detected, the tool runs, the result is fed back, and the loop continues exactly as with a structural call.

Tool results are made actionable for the model: a tool that raises gets an error message naming the tool and instructing the model to proceed, and a tool that returns `None` or an empty string is reported as an explicit "no results" message so the model never confuses "found nothing" with "the call failed" — for both inline and structural calls.

The loop is bounded by `max_iterations` (default 10) and a safety cap of 5 consecutive text-emitted calls. Once either budget is spent, the tools are withheld and the model is told to give a final answer in text — so even a model that would otherwise keep calling tools forever always terminates with a real answer instead of leaking its last tool-call JSON. The loop always returns a string.

```python
agent = AgentBase(..., max_iterations=25)  # allow longer tool chains
```

```python
from llm_agent_base import AgentBase, LLMConnectionConfig

config = LLMConnectionConfig(model="openai/gpt-4o-mini", api_key="...")

agent = AgentBase(
    system_prompt="You are a helpful assistant. Use the available tools when needed.",
    llm_config=config,
)

@agent.register_tool
def get_weather(city: str) -> str:
    """Return the current weather for a given city."""
    return f"The weather in {city} is sunny and 22°C."

@agent.register_tool
def add(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b

print(agent.run("What is the weather in Tokyo and what is 10 + 20?"))
```

`register_tool` can also be called directly:

```python
agent.register_tool(get_weather)
```

#### Per-call tools

Registered tools live as long as the agent. For tools bound to runtime state, such as a search over the files uploaded for one request, pass `extra_tools` to `run()` or `chat()`. It maps each tool name to a `(callable, schema)` pair:

```python
from llm_agent_base import build_tool_schema

def search_attachments(query: str) -> str:
    """Search the files uploaded with this request."""
    return upload_store.search(query)

agent.run(
    "What does the uploaded report say about latency?",
    extra_tools={"search_attachments": (search_attachments, build_tool_schema(search_attachments))},
)
```

Extra tools are offered for that call only and never stored on the agent, so concurrent `run()` calls on one agent can each carry their own. With `chat()`, pass them again on every turn that needs them. A name that is already registered raises `ValueError`. `ask()` does no tool calling and has no such parameter.

#### Tool approval

Mark tools that should not run unchecked with `@requires_approval`, and give the agent an `approval_handler` that decides on each call:

```python
from llm_agent_base import requires_approval

def confirm(call):
    if call.arguments.get("path", "").startswith("/protected"):
        return "that folder is read-only"  # denied, and the model is told why
    return input(f"Allow {call.name}({call.arguments})? [y/N] ") == "y"

agent = AgentBase(..., approval_handler=confirm)

@agent.register_tool
@requires_approval
def delete_file(path: str) -> str:
    """Delete a file."""
    ...
```

Only a return value of exactly `True` approves. A string denies the call with that reason, and anything else denies it. The model is told about a denial and continues without the tool. If a marked tool is available and no handler is set, `run()` and `chat()` raise `ValueError` instead of running it. An exception in the handler aborts the call. The marker also works on `extra_tools`.

### Conversational chat

`chat()` works like `run()` — knowledge retrieval and tool calling are both active — but it accumulates the conversation history across calls so the LLM retains context between turns. Call `reset_conversation()` to wipe the history and start a new session.

```python
from llm_agent_base import AgentBase, LLMConnectionConfig

config = LLMConnectionConfig(model="openai/gpt-4o-mini", api_key="...")

agent = AgentBase(
    system_prompt="You are a helpful assistant. Keep answers concise.",
    llm_config=config,
)

print(agent.chat("My name is Alice."))
print(agent.chat("What is my name?"))  # agent remembers: Alice

agent.reset_conversation()

print(agent.chat("What is my name?"))  # history cleared, agent no longer knows
```

History is unbounded by default and will eventually exceed the model's context window in a long session. Set `max_history_messages` to cap it — the oldest turns are dropped once the limit is passed:

```python
agent = AgentBase(..., max_history_messages=20)  # keep the last 10 turns
```

### RAG (knowledge base)

Place your documents in a folder (organised into subdirectories by topic). Call `ingest_knowledge` once to embed and index them, then use `run`, `ask`, or `chat` — relevant chunks are automatically retrieved and injected into the system prompt on every call.

When a knowledge base is configured, the agent registers two tools the LLM can call mid-reasoning:

- **`search_knowledge`** — semantic vector search; returns the most relevant chunks for a query. Requires an ingested FAISS index.
- **`read_knowledge_files`** — keyword search by filename or file content; returns complete file text. Works directly on files without a vector index.

Both tools are enabled by default. Use `knowledge_search_tool=False` or `knowledge_file_tool=False` to disable either one.

`read_knowledge_files` returns at most `knowledge_file_max_chars` (default 20 000) per call, so a broad keyword cannot return the entire knowledge base and overflow the context window. When the limit is hit, the result ends with a note telling the model how many files were omitted and to narrow its search.

```
knowledge/
├── products/
│   ├── faq.md
│   └── pricing.json
└── support/
    └── sla.md
```

```python
from llm_agent_base import AgentBase, LLMConnectionConfig

config = LLMConnectionConfig(model="openai/gpt-4o-mini", api_key="...")

agent = AgentBase(
    system_prompt="You are a product assistant. Answer using only the provided context.",
    llm_config=config,
    knowledge_folder_path="knowledge",
    knowledge_index_dir=".kb_index",  # where the FAISS index is saved
    knowledge_top_k=3,                # number of chunks injected per prompt
)

# Load from disk if a saved index exists, otherwise ingest and save automatically
agent.load_or_ingest_knowledge()

print(agent.run("Who founded the company and when?"))
```

Pass `auto_load_or_ingest=True` to do this in the constructor:

```python
agent = AgentBase(
    system_prompt="You are a product assistant. Answer using only the provided context.",
    llm_config=config,
    knowledge_folder_path="knowledge",
    auto_load_or_ingest=True,
)

print(agent.run("Who founded the company and when?"))
```

For more control, call `ingest_knowledge()` and `load_knowledge()` directly:

```python
# Build and persist the index (run once, or when documents change)
agent.ingest_knowledge(save=True)

# On subsequent runs, load from disk instead of re-embedding
agent.load_knowledge()
```

#### Keeping the index current

`load_or_ingest_knowledge()` compares a content hash of every source file against the saved index. If documents were added, edited, or deleted, only those files are re-embedded — everything else keeps its existing vector. Editing one file in a 500-document corpus costs one file's worth of embedding calls, not 500.

Call `sync_knowledge()` to do it explicitly:

```python
summary = agent.sync_knowledge()
# {'added': 1, 'updated': 1, 'removed': 0,
#  'reused_chunks': 128, 'embedded_chunks': 4, 'total_chunks': 132}
```

Embeddings are sent in batches (100 chunks per request by default), so a first-time ingest of 1 000 chunks is 10 requests rather than 1 000.

#### Embedding through a different provider

By default the knowledge base embeds through the same endpoint as the chat model. If your chat models come from several providers but only one of them serves the embedding model, pass `embedding_llm_config`. Ingest, sync and retrieval then all go to that endpoint, while chat completions keep using `llm_config`:

```python
EMBEDDING_CONFIG = LLMConnectionConfig(
    model="emb-1",
    base_url="https://a.example/api",   # the embedding provider's endpoint
    api_key="sk-a",
    embedding_model="emb-1",
)

agent = AgentBase(
    system_prompt="You are a product assistant.",
    llm_config=chat_config,              # any provider, chat-only ones included
    knowledge_folder_path="knowledge",
    embedding_llm_config=EMBEDDING_CONFIG,
)
```

The knowledge base reads only `embedding_model`, `base_url` and `api_key` (plus retry and timeout settings) from this config. The resolved config is available as `agent.knowledge_llm_config`. Passing `embedding_llm_config` without `knowledge_folder_path` raises `ValueError`.

Agents that share one index directory should all use the same embedding config. Vectors from different embedding models can't be compared.

#### Filtering weak matches

`retrieve` returns chunks in similarity order, each carrying its cosine similarity in `score`. By default it always returns `knowledge_top_k` chunks, even when none are actually relevant. Set `knowledge_min_score` to drop weak matches instead:

```python
agent = AgentBase(
    ...,
    knowledge_top_k=5,
    knowledge_min_score=0.35,  # return fewer than 5 rather than pad with noise
)
```

#### Keyword file search without a vector index

`read_knowledge_files` searches filenames and file contents directly — no embedding or FAISS index needed. Disable `search_knowledge` to use only this tool:

```python
agent = AgentBase(
    system_prompt="You are a product assistant. Answer using only the provided context.",
    llm_config=config,
    knowledge_folder_path="knowledge",
    knowledge_search_tool=False,  # no vector index required
)

print(agent.run("What are the support SLA terms?"))
```

The LLM can search with fine-grained control over where to look and how many keywords must match:

```python
# filename or content, at least 2 of the 3 keywords must match
read_knowledge_files(
    keywords=["pricing plan", "enterprise", "discount"],
    search_in="both",
    match_mode="min",
    min_matches=2,
)
```

| `search_in` | Where keywords are matched |
|---|---|
| `"filename"` | File name only |
| `"content"` | File contents only |
| `"both"` (default) | Filename first, then contents |

| `match_mode` | Files returned |
|---|---|
| `"any"` (default) | At least one keyword matches |
| `"all"` | Every keyword must match |
| `"min"` | At least `min_matches` keywords match |

### File attachments

All three call methods accept an optional `files` parameter — a list of file paths to attach to the prompt. Files are embedded directly in the message sent to the model.

| Type | Extensions |
|---|---|
| Images | `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp` |
| Documents | `.pdf` |
| Text | `.txt`, `.md`, `.json`, `.csv`, `.xml`, `.html`, `.yaml`, `.yml`, `.py`, `.js`, `.ts` |

Passing a file with any other extension raises a `ValueError`.

```python
# Describe an image (requires a vision-capable model)
print(agent.ask("What's in this diagram?", files=["architecture.png"]))

# Summarise a PDF
print(agent.run("Summarise the key findings.", files=["report.pdf"]))

# Multi-turn with an attached file — the file stays in conversation history
agent.chat("Here's our codebase overview.", files=["overview.md"])
agent.chat("Which module handles authentication?")
```

Attachments are inlined whole by default, so a very large file can overflow the model's context window. Set `attachment_budget_chars` as a safety net: any text or PDF attachment longer than that keeps only its beginning and end, with a `[... FILE '<name>' TRUNCATED BY llm-agent-base: ...]` marker in between.

```python
agent = AgentBase(..., attachment_budget_chars=200_000)
```

The limit applies to each file separately, not to the whole message, and the marker is added on top of it. Images are never truncated.

### Detailed results

`run()`, `chat()` and `ask()` return the answer as a string. To see what happened along the way, use `run_detailed()`, `chat_detailed()` or `ask_detailed()`, which take the same arguments and return a `RunResult`:

```python
result = agent.run_detailed("What is the weather in Tokyo?")

result.text                # the same string run() returns
result.stop_reason         # "completed", "length", "max_iterations", "tool_call_limit", ...
result.usage.total_tokens  # summed over every model request (0 if the provider reports none)
result.llm_calls           # number of model requests

for record in result.tool_calls:
    print(record.name, record.arguments, record.status, record.duration)
```

### Streaming

`run_stream()` and `chat_stream()` yield events while the agent works:

```python
for event in agent.run_stream("What is the weather in Tokyo?"):
    if event.type == "text":
        print(event.text, end="", flush=True)
    elif event.type == "tool_start":
        print(f"\n[{event.call.name}...]")
    elif event.type == "result":
        print("\ntokens:", event.result.usage.total_tokens)
```

| `event.type` | Field | Meaning |
|---|---|---|
| `"text"` | `text` | Next piece of the model's text, including remarks made between tool calls |
| `"tool_start"` | `call` | A tool is about to run |
| `"tool_end"` | `record` | A tool finished, failed or was denied |
| `"plan"` | `plan` | The task list changed (only with `planning`) |
| `"result"` | `result` | The final `RunResult`; always the last event |

When the agent has tools, text from the first `{` onward arrives in one piece at the end of the response, because it might be an inline tool call that should not be shown. With `output_type` or a `reviewer`, an answer is sent only after it has passed. `chat_stream()` adds the turn to the history once the stream completes, so a stream you abandon is not remembered.

If your provider rejects the `stream_options` parameter, set `stream_usage=False` on `LLMConnectionConfig`. Token usage then stays at zero for streamed calls.

### Async

Every call method has an async version with an `a` prefix: `arun`, `achat`, `aask`, their `_detailed` forms, `arun_stream` and `achat_stream`.

```python
import asyncio

@agent.register_tool
async def fetch_status(service: str) -> str:
    """Return the current status of a service."""
    ...

async def main():
    print(await agent.arun("Is the billing service healthy?"))

    async for event in agent.arun_stream("And the search service?"):
        if event.type == "text":
            print(event.text, end="")

asyncio.run(main())
```

Async tools and approval handlers are awaited. Sync tools run in a worker thread so they do not block the event loop, which means they must not depend on running in the main thread. Async tools work only with the async methods; when a sync call reaches one, the model is told that the tool failed. Hooks are always plain functions. Do not run several `achat()` calls on one agent at the same time, since they share one conversation history.

### Validated output

Pass `output_type` to get a validated Python object instead of text you have to parse yourself. It accepts a Pydantic model or any type Pydantic can validate, such as `list[Finding]`:

```python
from pydantic import BaseModel

class Finding(BaseModel):
    title: str
    severity: int

agent = AgentBase(
    system_prompt="Extract the finding from the report.",
    llm_config=config,
    output_type=Finding,
)

finding = agent.run_detailed("...").parsed  # a Finding instance
```

The JSON Schema is added to the system prompt, so this also works with providers that lack native structured output. You can still set `response_format` alongside it. When an answer does not validate, the errors are sent back to the model, up to `output_retries` times (default 2). After that, `OutputValidationError` is raised, with the raw answer in its `text` attribute.

`run()`, `chat()` and `ask()` validate too, but keep returning the raw text. Requires Pydantic 2.

### Hooks

Subclass `AgentHooks` to log, trace or stop a call while it runs. Override only the methods you need:

```python
from llm_agent_base import AgentHooks

class Tracer(AgentHooks):
    def on_tool_start(self, call):
        print("calling", call.name, call.arguments)

    def on_tool_end(self, record):
        print(record.name, record.status, f"{record.duration:.2f}s")

agent = AgentBase(..., hooks=Tracer())
```

`on_llm_start(messages)` and `on_llm_end(response)` fire around each model request. An exception raised in a hook aborts the call, so a hook can also enforce a limit.

### Agents as tools

`as_tool()` lets one agent delegate to another. The lead agent decides when to call the specialist and what to ask:

```python
researcher = AgentBase(
    system_prompt="You research questions using the knowledge base.",
    llm_config=config,
    knowledge_folder_path="docs/",
)

lead = AgentBase(system_prompt="Answer the user. Delegate research.", llm_config=config)
lead.register_tool(researcher.as_tool("research", "Look up facts in the product documentation."))

print(lead.run("Which regions support single sign-on?"))
```

Each delegation is a fresh `run()`: the specialist sees only the task text, not the lead agent's conversation. `result.usage` covers the lead agent only; `result.total_usage` includes the specialists, and each `ToolCallRecord` lists their results in `children`.

To let specialists work at the same time, set `max_parallel_tools` on the lead. It applies whenever the model requests several tools at once:

```python
from llm_agent_base import run_alone

lead = AgentBase(..., max_parallel_tools=4, max_agent_depth=2)

@lead.register_tool
@run_alone  # never overlaps with other tools
def write_report(text: str) -> str:
    """Save the report."""
    ...
```

Tools then run in several threads (or as tasks in async calls), so they must be safe to run together. Results still reach the model in the order it asked for them, and hooks are called one at a time. An `approval_handler` shared by several specialists can be called by them at the same moment.

`max_agent_depth` limits how many levels of agents may work below this one, which stops two agents from delegating to each other forever. It covers everything below the agent, whatever the specialists' own settings are. If a specialist uses async tools, create it with `as_tool(..., use_async=True)` and call the lead with an async method.

### Long runs

Each of these is set per agent and off by default. A specialist never takes over the settings of its lead, and `ask()` ignores all of them.

#### Limits

```python
from llm_agent_base import RunLimits

agent = AgentBase(..., limits=RunLimits(max_total_tokens=200_000, max_seconds=300, max_tool_calls=40))
```

Limits are checked between steps, so a run can end slightly above them. Once one is reached, the model is asked for a final answer from what it has, and `stop_reason` is `"token_limit"`, `"time_limit"` or `"tool_call_limit"`. Tokens used by specialists and reviewers count. If the provider reports no usage, tokens are estimated and `usage.estimated` is `True`.

#### Pausing for approval

An `approval_handler` can return `PAUSE` to end the run for now and let a person decide later, even in another process:

```python
from llm_agent_base import PAUSE, RunState

agent = AgentBase(..., approval_handler=lambda call: PAUSE)

result = agent.run_detailed("Refund order 1234.")
if result.stop_reason == "paused":
    saved = result.state.to_json()

# Later, on an agent with the same tools:
state = RunState.from_json(saved)
for call in state.awaiting_approval:
    print(call.id, call.name, call.arguments)

result = agent.resume(state, decisions={state.awaiting_approval[0].id: True})
```

As with handlers, only `True` approves, and a string denies with that reason. Calls left undecided go to the handler again. `run()` and `chat()` raise `RunPaused`, which carries the `state`, because they have no answer to return. A paused `chat()` turn joins the history once it is resumed and completes. Inside an agent used as a tool, `PAUSE` counts as a denial.

#### Surviving a crash

`checkpoint` is called with a `RunState` whenever the run has made progress. Save it, and continue with `resume()` if the process dies:

```python
def save(state):
    with open("run.json", "w", encoding="utf-8") as f:
        f.write(state.to_json())

agent = AgentBase(..., checkpoint=save)
```

Finished tools are not run again. A tool that was cut off half way is reported to the model as having an unknown outcome, since repeating it could do harm; pass `rerun_interrupted=True` if your tools are safe to repeat. An exception in `checkpoint` aborts the run.

A saved state contains the whole conversation, including attachments and tool results, so store it as carefully as that data. Resume only states you trust, because pending tool calls in them are carried out. Pass `extra_tools` again when resuming. `resume_stream`, `aresume` and `aresume_stream` work the same way.

#### Compacting long conversations

```python
from llm_agent_base import ContextPolicy

agent = AgentBase(..., context=ContextPolicy(max_tokens=100_000))
```

When the next request would exceed `max_tokens`, old tool results are shortened first (`max_tool_result_chars`, default 1000). If that is not enough, older messages are replaced by a summary, which costs an extra model request. The system prompt, the current request and the last `keep_recent` messages (default 6) are never changed. Choose a limit well below the model's context window. In a chat, the history stays compacted for later turns.

Pass `summarizer=LLMConnectionConfig(...)` to use a cheaper model for summaries, or a function that takes the old messages as text and returns a summary. If summarising fails, the run continues without it.

### Planning and review

With `planning=True` the model keeps a task list through an `update_plan` tool:

```python
agent = AgentBase(..., planning=True)
result = agent.run_detailed("Compare the three proposals and recommend one.")
for step in result.plan or []:
    print(step.status, step.step)
```

Streaming calls also yield `"plan"` events. If the model answers while steps are still open, it is reminded once. Updating the plan counts as a tool call.

A `Reviewer` checks each final answer before you get it. It takes a function or a separate agent:

```python
from llm_agent_base import Review, Reviewer

def has_sources(request, answer):
    return Review("http" in answer, "Add links to your sources.")

critic = AgentBase(system_prompt="You are a strict fact checker.", llm_config=config)

agent = AgentBase(..., reviewer=Reviewer(has_sources))
agent = AgentBase(..., reviewer=Reviewer(critic, max_rounds=2))
```

A rejected answer goes back to the model with the feedback, up to `max_rounds` times (default 1). After that you get the last answer anyway, so check `result.review.approved`. The reviewer sees the current request and the answer, but not earlier chat turns. If it fails, the call raises. Both features cost extra tokens.

### Agent pipelines

Chain agents so the output of one becomes the input of the next:

```python
from llm_agent_base import AgentBase, AgentPipelineBase, LLMConnectionConfig

config = LLMConnectionConfig(model="openai/gpt-4o-mini", api_key="...")

researcher = AgentBase(
    system_prompt="Extract the key facts from the user's question.",
    llm_config=config,
)
writer = AgentBase(
    system_prompt="Turn the provided facts into a concise, friendly summary.",
    llm_config=config,
)

pipeline = AgentPipelineBase(agents=[researcher, writer])
print(pipeline.run("Tell me about the Acme Corp product lineup."))
```

### Debug mode

Pass `debug=True` to any agent to print tool invocations and knowledge retrievals to stdout:

```python
agent = AgentBase(..., debug=True)
```

```
[debug] Retrieving knowledge
[debug] tool 'get_weather' args={'city': 'Tokyo'} result=The weather in Tokyo is sunny and 22°C.
```

## Upgrading to 0.5.0

No changes are needed. All new features are off by default and set separately on each agent.

## Upgrading to 0.4.0

No changes are needed. Code written for 0.3.x keeps working and sends the same requests, and every new feature is off until you use it. Two edge cases behave differently: a provider that keeps calling tools after they are withdrawn no longer causes an endless loop, and an `async def` tool called through `run()` now reports an error to the model instead of the text of a coroutine object.

## Upgrading to 0.3.0

The knowledge index catalog is now stored as `catalog.json` instead of `catalog.pkl`. Loading an index required unpickling it, which meant a saved index could execute arbitrary code — so the pickle path was removed rather than kept as a fallback.

Existing indexes are not readable. Delete the index directory and re-ingest once:

```python
agent.ingest_knowledge(save=True)   # or just delete .kb_index and run as usual
```

`load_knowledge()` raises a `FileNotFoundError` explaining this if it finds a legacy `catalog.pkl`.

## API reference

### `LLMConnectionConfig`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `str` | — | Model identifier (e.g. `"openai/gpt-4o-mini"`) |
| `base_url` | `str` | OpenRouter | API base URL |
| `api_key` | `str \| None` | `None` | API key (falls back to `OPENROUTER_API_KEY` env var) |
| `embedding_model` | `str` | `"openai/text-embedding-3-small"` | Model used for RAG embeddings |
| `max_retries` | `int` | `3` | Retries on 429/5xx/connection errors, with exponential backoff and jitter |
| `timeout` | `float \| None` | `None` | Per-request timeout in seconds (SDK default when omitted) |
| `stream_usage` | `bool` | `True` | Request token usage when streaming; turn off if the provider rejects `stream_options` |

### `AgentBase`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `system_prompt` | `str` | — | System prompt sent on every call |
| `llm_config` | `LLMConnectionConfig` | — | Connection and model settings |
| `temperature` | `float \| None` | `None` | Sampling temperature (model default when omitted) |
| `response_format` | `dict \| None` | `None` | OpenAI response format (e.g. `{"type": "json_object"}`) |
| `knowledge_folder_path` | `str \| None` | `None` | Folder of documents to index for RAG |
| `knowledge_index_dir` | `str` | `".kb_index"` | Directory where the FAISS index is persisted |
| `knowledge_top_k` | `int` | `5` | Number of chunks injected per prompt |
| `knowledge_min_score` | `float \| None` | `None` | Drop retrieved chunks below this cosine similarity |
| `auto_load_or_ingest` | `bool` | `False` | Load saved index on init, or ingest and save if none exists |
| `knowledge_search_tool` | `bool` | `True` | Register the `search_knowledge` semantic vector search tool |
| `knowledge_file_tool` | `bool` | `True` | Register the `read_knowledge_files` keyword file search tool |
| `knowledge_file_max_chars` | `int` | `20000` | Max characters `read_knowledge_files` may return in one result |
| `embedding_llm_config` | `LLMConnectionConfig \| None` | `None` | Separate connection for knowledge-base embeddings (defaults to `llm_config`); requires `knowledge_folder_path` |
| `max_iterations` | `int` | `10` | Max tool-calling rounds before a final answer is forced |
| `max_history_messages` | `int \| None` | `None` | Cap on stored `chat()` history; oldest turns are dropped (unlimited when `None`) |
| `attachment_budget_chars` | `int \| None` | `None` | Max characters inlined per text/PDF attachment; longer files keep only their head and tail (unlimited when `None`) |
| `debug` | `bool` | `False` | Print tool calls and retrievals to stdout |
| `hooks` | `AgentHooks \| None` | `None` | Callbacks fired around model requests and tool calls |
| `output_type` | `Any` | `None` | Pydantic model or type the final answer must match; the object is in `RunResult.parsed` |
| `output_retries` | `int` | `2` | How many times an invalid answer is sent back for correction |
| `approval_handler` | `Callable \| None` | `None` | Decides on calls to tools marked with `requires_approval`; only `True` approves |
| `limits` | `RunLimits \| None` | `None` | Limits on tokens, time and tool calls per run |
| `checkpoint` | `Callable \| None` | `None` | Called with a `RunState` after each step |
| `context` | `ContextPolicy \| None` | `None` | When and how to compact old messages |
| `max_parallel_tools` | `int` | `1` | How many tools may run at the same time |
| `max_agent_depth` | `int \| None` | `None` | How many levels of agents may work below this one |
| `planning` | `bool` | `False` | Let the model keep a task list |
| `reviewer` | `Reviewer \| None` | `None` | Checks each final answer |

| Method | Description |
|---|---|
| `ask(prompt, files)` | Single LLM call with optional knowledge retrieval; no tool calling |
| `run(prompt, files, extra_tools)` | Full agentic loop — knowledge retrieval + tool calling until text response; `extra_tools` apply to this call only |
| `chat(message, files, extra_tools)` | Like `run()` but accumulates conversation history across calls |
| `run_detailed(...)`, `chat_detailed(...)`, `ask_detailed(...)` | Same as `run()`, `chat()` and `ask()` but return a `RunResult` |
| `run_stream(...)`, `chat_stream(...)` | Same as `run()` and `chat()` but yield `StreamEvent` objects |
| `resume(state, decisions, extra_tools, rerun_interrupted)`, `resume_stream(...)` | Continue a paused or saved run |
| `arun`, `achat`, `aask`, ... | Async version of each call method above |
| `reset_conversation()` | Clear the stored conversation history |
| `register_tool(fn)` | Register a function as a tool; usable as a decorator |
| `as_tool(name, description, use_async)` | Wrap the agent as a tool function for another agent |
| `ingest_knowledge(save)` | Parse, embed, and index documents in `knowledge_folder_path` |
| `load_knowledge()` | Restore a previously saved index from `knowledge_index_dir` |
| `load_or_ingest_knowledge()` | Load saved index if one exists (re-syncing changed files), otherwise ingest and save |
| `sync_knowledge(save)` | Re-embed only the source files that changed since the last ingest |
| `retrieve_knowledge(query)` | Manually retrieve the top-k chunks for a query |

**`read_knowledge_files` tool parameters** (called by the LLM, not directly):

| Parameter | Type | Default | Description |
|---|---|---|---|
| `keywords` | `list[str]` | — | Phrases to search for; each entry matched as-is |
| `search_in` | `str` | `"both"` | `"filename"`, `"content"`, or `"both"` |
| `match_mode` | `str` | `"any"` | `"any"` (OR), `"all"` (AND), or `"min"` (at least `min_matches`) |
| `min_matches` | `int \| None` | `None` | Minimum number of matching keywords when `match_mode="min"` |

### Other exports

| Class / function | Description |
|---|---|
| `AgentPipelineBase` | Chains multiple `AgentBase` instances in sequence |
| `KnowledgeBase` | Document ingestion, embedding, and FAISS retrieval; `sync()` re-embeds only changed files |
| `DocumentChunk` | Dataclass representing a retrieved text chunk, including its `score` |
| `RunResult`, `StreamEvent`, `Usage`, `ToolCall`, `ToolCallRecord` | Types describing the outcome of a call |
| `OutputValidationError` | Raised when an answer still does not match `output_type` after all retries |
| `AgentHooks` | Base class for callbacks |
| `RunLimits`, `ContextPolicy`, `Reviewer`, `Review` | Settings for the run features |
| `RunState`, `PendingCall`, `PlanStep` | Saved progress of a run and its parts |
| `PAUSE` | Returned by an approval handler to decide later |
| `RunPaused`, `ReviewError`, `AgentDepthError` | Raised when a run pauses, a reviewer gives no verdict, or agents nest too deeply |
| `run_alone` | Decorator marking a tool that must not overlap with others |
| `requires_approval` | Decorator marking a tool that needs approval before each call |
| `build_tool_schema` | Builds an OpenAI-compatible tool schema from a function's hints and docstring |
| `execute_tool_loop` | Runs the agentic tool-calling loop against any OpenAI-compatible client; handles both structural `tool_calls` and inline JSON text tool calls |
