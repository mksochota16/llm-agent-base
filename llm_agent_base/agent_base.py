import asyncio
import base64
import mimetypes
import re
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator, Literal, Optional, Union

from ._drivers import Loop, drive_async, drive_sync, stream_async, stream_sync
from ._loop import LoopConfig, ToolLoop
from .approval import ApprovalHandler, check_approval_handler
from .knowledge_base import DocumentChunk, KnowledgeBase
from .limits import RunLimits
from .llm_connection_config import LLMConnectionConfig
from .output import OutputSpec
from .results import AgentHooks, RunResult, StreamEvent
from .state import RunState
from .tool_calling import _MAX_ITERATIONS, build_tool_schema

# Tool name -> (callable, JSON schema)
ToolDict = dict[str, tuple[Callable, dict]]

_DEFAULT_KNOWLEDGE_FILE_MAX_CHARS = 20_000

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_TEXT_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".xml", ".html", ".yaml", ".yml", ".py", ".js", ".ts"}
_SUPPORTED_EXTENSIONS = _IMAGE_EXTENSIONS | _TEXT_EXTENSIONS | {".pdf"}


def _read_file_as_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _truncate_attachment(name: str, text: str, budget_chars: int) -> str:
    """Keep the head and tail of an oversized attachment, marking the gap."""
    if len(text) <= budget_chars:
        return text
    head_len = (budget_chars + 1) // 2
    tail_len = budget_chars // 2
    # Slice from an explicit start: text[-0:] would return the whole text.
    tail_start = len(text) - tail_len
    marker = (
        f"[... FILE '{name}' TRUNCATED BY llm-agent-base: "
        f"kept the first {head_len} and last {tail_len} of "
        f"{len(text)} characters; {tail_start - head_len} "
        f"middle characters omitted ...]"
    )
    return f"{text[:head_len]}\n{marker}\n{text[tail_start:]}"


def _build_user_content(
    prompt: str,
    files: Optional[list[str]],
    budget_chars: Optional[int] = None,
) -> Union[str, list]:
    if not files:
        return prompt
    parts: list = [{"type": "text", "text": prompt}]
    for file_path in files:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext not in _SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{ext}' for '{path.name}'. Supported: {sorted(_SUPPORTED_EXTENSIONS)}")
        if ext in _IMAGE_EXTENSIONS:
            mime = mimetypes.guess_type(str(path))[0] or "image/png"
            data = base64.b64encode(path.read_bytes()).decode()
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{data}"},
            })
        else:
            text = _read_file_as_text(path)
            if budget_chars is not None:
                text = _truncate_attachment(path.name, text, budget_chars)
            parts.append({"type": "text", "text": f"[{path.name}]\n{text}"})
    return parts


class AgentBase:
    def __init__(
        self,
        system_prompt: str,
        llm_config: LLMConnectionConfig,
        knowledge_folder_path: Optional[str] = None,
        knowledge_index_dir: str = ".kb_index",
        knowledge_top_k: int = 5,
        knowledge_min_score: Optional[float] = None,
        auto_load_or_ingest: bool = False,
        knowledge_search_tool: bool = True,
        knowledge_file_tool: bool = True,
        knowledge_file_max_chars: int = _DEFAULT_KNOWLEDGE_FILE_MAX_CHARS,
        temperature: Optional[float] = None,
        response_format: Optional[dict] = None,
        max_iterations: int = _MAX_ITERATIONS,
        max_history_messages: Optional[int] = None,
        debug: bool = False,
        embedding_llm_config: Optional[LLMConnectionConfig] = None,
        attachment_budget_chars: Optional[int] = None,
        hooks: Optional[AgentHooks] = None,
        output_type: Any = None,
        output_retries: int = 2,
        approval_handler: Optional[ApprovalHandler] = None,
        limits: Optional[RunLimits] = None,
    ):
        if embedding_llm_config is not None and not knowledge_folder_path:
            raise ValueError(
                "embedding_llm_config was provided but knowledge_folder_path "
                "was not — there is no knowledge base to embed for."
            )
        if attachment_budget_chars is not None and attachment_budget_chars < 1:
            raise ValueError(
                "attachment_budget_chars must be a positive integer or None, "
                f"got {attachment_budget_chars}"
            )
        if output_retries < 0:
            raise ValueError(f"output_retries must not be negative, got {output_retries}")
        self.system_prompt = system_prompt
        self.llm_config = llm_config
        # Connection used for all knowledge-base embedding calls (ingest, sync,
        # retrieval). Defaults to the chat config; None when there is no KB.
        self.knowledge_llm_config: Optional[LLMConnectionConfig] = (
            (embedding_llm_config or llm_config) if knowledge_folder_path else None
        )
        self.knowledge_top_k = knowledge_top_k
        self.knowledge_min_score = knowledge_min_score
        self.knowledge_file_max_chars = knowledge_file_max_chars
        self.temperature = temperature
        self.response_format = response_format
        self.max_iterations = max_iterations
        self.max_history_messages = max_history_messages
        self.debug = debug
        # Per-file cap on attached text/PDF content; None means no limit.
        self.attachment_budget_chars = attachment_budget_chars
        self.hooks = hooks
        self.approval_handler = approval_handler
        self.limits = limits
        self.output_retries = output_retries
        self._output = OutputSpec(output_type) if output_type is not None else None
        self._client = llm_config.build_client()
        self._async_clients: dict = {}  # event loop -> client
        self._kb: Optional[KnowledgeBase] = None
        self._tools: dict[str, tuple[Callable, dict]] = {}
        self._conversation_messages: list[dict] = []

        if knowledge_folder_path:
            self._kb = KnowledgeBase(
                folder_path=knowledge_folder_path,
                llm_config=self.knowledge_llm_config,
                index_dir=knowledge_index_dir,
            )
            self._register_knowledge_tool(knowledge_search_tool, knowledge_file_tool)
            if auto_load_or_ingest:
                self.load_or_ingest_knowledge()

    def register_tool(self, fn: Callable) -> Callable:
        """Register a Python function as a callable tool. Can be used as a decorator.

        A tool must return a non-empty, human-readable string. When it finds
        nothing, it must say so explicitly (e.g. "No matching records found.")
        rather than returning ``None`` or ``""`` — an empty result leaves the
        model unable to tell "found nothing" from "the call failed". The tool
        loop replaces an empty/``None`` result with a generic "no results"
        message as a safety net, but a tool-specific message is clearer.
        """
        self._tools[fn.__name__] = (fn, build_tool_schema(fn))
        return fn

    def as_tool(self, name: str, description: str) -> Callable[[str], str]:
        """Wrap this agent as a tool function that another agent can call.

        Pass the result to ``register_tool`` or ``extra_tools``. Every call is an
        independent :meth:`run`: the agent sees only the task text it is given,
        and no conversation history. ``description`` tells the calling model when
        to delegate.
        """
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError(
                f"invalid tool name '{name}': use 1-64 letters, digits, underscores or hyphens"
            )
        if not description.strip():
            raise ValueError("description must not be empty: the calling model relies on it")

        def delegate(task: str) -> str:
            return self.run(task)

        delegate.__name__ = delegate.__qualname__ = name
        delegate.__doc__ = (
            f"{description.strip()}\n\n"
            "Args:\n"
            "    task: Complete, self-contained instructions. "
            "The agent sees nothing else of this conversation."
        )
        return delegate

    def _merge_tools(self, extra_tools: Optional[ToolDict]) -> ToolDict:
        """Combine registered and per-call tools without mutating the instance."""
        tools = dict(self._tools)
        for name, entry in (extra_tools or {}).items():
            if name in tools:
                raise ValueError(
                    f"extra_tools entry '{name}' collides with a tool already "
                    f"registered on this agent; pick a unique tool name"
                )
            tools[name] = entry
        check_approval_handler(tools, self.approval_handler)
        return tools

    def _register_knowledge_tool(self, search_tool: bool = True, file_tool: bool = True) -> None:
        def search_knowledge(query: str) -> str:
            """Search the knowledge base for information relevant to the query. Use this when you need to look up facts, context, or details that may be stored in the available knowledge.

            Args:
                query: What to look for, phrased as a natural-language question or topic.
            """
            chunks = self._kb.retrieve(
                query,
                top_k=self.knowledge_top_k,
                min_score=self.knowledge_min_score,
            )
            if not chunks:
                return "No relevant information found in the knowledge base."
            if self.debug:
                print(f"[debug] search_knowledge query={query!r} returned {len(chunks)} chunk(s)")
            return "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)

        def read_knowledge_files(
            keywords: list[str],
            search_in: Literal["filename", "content", "both"] = "both",
            match_mode: Literal["any", "all", "min"] = "any",
            min_matches: Optional[int] = None,
        ) -> str:
            """Find files in the knowledge base and return their full text. Use this when you need complete file contents rather than a few relevant chunks.

            Args:
                keywords: Phrases to search for. Each entry is matched as a whole phrase, not split into words.
                search_in: Where to match keywords: 'filename', 'content', or 'both'.
                match_mode: How many keywords must match: 'any' (at least one), 'all' (every keyword), or 'min' (at least min_matches).
                min_matches: Minimum number of matching keywords, used only when match_mode is 'min'.
            """
            terms = [k.lower() for k in keywords if isinstance(k, str) and k.strip()]
            if not terms:
                return "No keywords provided."

            def _hits(text: str) -> int:
                lower = text.lower()
                return sum(1 for t in terms if t in lower)

            def _matches(text: str) -> bool:
                n = _hits(text)
                if match_mode == "all":
                    return n == len(terms)
                if match_mode == "min":
                    return n >= (min_matches or 1)
                return n >= 1

            matches: list[tuple[str, str]] = []
            for path in sorted(self._kb.folder_path.rglob("*")):
                if path.suffix.lower() not in self._kb.SUPPORTED_EXTENSIONS:
                    continue
                relative = str(path.relative_to(self._kb.folder_path))
                check_filename = search_in in ("filename", "both")
                check_content = search_in in ("content", "both")
                if check_filename and _matches(path.name):
                    matches.append((relative, _read_file_as_text(path)))
                    continue
                if check_content:
                    text = _read_file_as_text(path)
                    if _matches(text):
                        matches.append((relative, text))
            if not matches:
                return f"No files found matching: {keywords}"
            if self.debug:
                print(f"[debug] read_knowledge_files keywords={keywords!r} matched {len(matches)} file(s)")

            # Cap the payload: a broad keyword can otherwise return the whole
            # knowledge base in a single tool result and blow the context window.
            budget = self.knowledge_file_max_chars
            results = []
            omitted = 0
            for relative, text in matches:
                if budget <= 0:
                    omitted += 1
                    continue
                if len(text) > budget:
                    text = f"{text[:budget]}\n[... file truncated, {len(text) - budget} character(s) omitted]"
                budget -= len(text)
                results.append(f"[{relative}]\n{text}")
            if omitted:
                results.append(
                    f"[{omitted} more matching file(s) omitted: the {self.knowledge_file_max_chars}-character "
                    f"limit was reached. Narrow the search with more specific keywords, "
                    f'search_in="filename", or match_mode="all".]'
                )
            return "\n\n---\n\n".join(results)

        if search_tool:
            self._tools["search_knowledge"] = (search_knowledge, build_tool_schema(search_knowledge))
        if file_tool:
            self._tools["read_knowledge_files"] = (read_knowledge_files, build_tool_schema(read_knowledge_files))

    def ingest_knowledge(self, save: bool = True) -> int:
        if self._kb is None:
            return 0
        count = self._kb.ingest()
        if save:
            self._kb.save()
        return count

    def load_knowledge(self):
        if self._kb is not None:
            self._kb.load()

    def sync_knowledge(self, save: bool = True) -> dict:
        """Re-embed only the source files that changed since the last ingest."""
        if self._kb is None:
            return {}
        summary = self._kb.sync()
        if save:
            self._kb.save()
        if self.debug:
            print(f"[debug] sync_knowledge {summary}")
        return summary

    def load_or_ingest_knowledge(self) -> int:
        """Load a saved index if one exists, otherwise ingest and save.

        A loaded index whose source files have changed is brought up to date
        incrementally, so editing a document no longer leaves a stale index.
        Returns the number of chunks embedded (0 when the index was reused
        unchanged).
        """
        if self._kb is None:
            return 0
        if self._kb.has_saved_index():
            self._kb.load()
            if not self._kb.is_stale():
                return 0
            if self.debug:
                print("[debug] knowledge index is stale; syncing changed files")
            summary = self._kb.sync()
            self._kb.save()
            return summary.get("embedded_chunks", 0)
        count = self._kb.ingest()
        self._kb.save()
        return count

    def retrieve_knowledge(self, query: str) -> list[DocumentChunk]:
        if self._kb is None:
            return []
        if self.debug:
            print("[debug] Retrieving knowledge")
        return self._kb.retrieve(
            query,
            top_k=self.knowledge_top_k,
            min_score=self.knowledge_min_score,
        )

    def _build_messages(self, prompt: str, files: Optional[list[str]], history: list) -> list:
        """Assemble system prompt, retrieved context, history and the new user turn."""
        chunks = self.retrieve_knowledge(prompt)
        system = self.system_prompt
        if chunks:
            context = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
            system = f"{system}\n\n<context>\n{context}\n</context>"
        if self._output is not None:
            system = f"{system}\n\n{self._output.instructions}"
        content = _build_user_content(prompt, files, self.attachment_budget_chars)
        return [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": content},
        ]

    def _loop(self, messages: list, tools: ToolDict) -> Loop:
        config = LoopConfig(
            self.llm_config.model,
            tools,
            debug=self.debug,
            temperature=self.temperature,
            response_format=self.response_format,
            max_iterations=self.max_iterations,
            hooks=self.hooks,
            output=self._output,
            approval_handler=self.approval_handler,
            limits=self.limits,
        )
        return ToolLoop(config, RunState(messages, output_retries=self.output_retries)).run()

    def _single_call(self, messages: list) -> Loop:
        """Like :meth:`_loop`, for ``ask()``: one answer, and no run features."""
        config = LoopConfig(
            self.llm_config.model,
            {},
            debug=self.debug,
            temperature=self.temperature,
            response_format=self.response_format,
            hooks=self.hooks,
            single_call=True,
            output=self._output,
        )
        return ToolLoop(config, RunState(messages, output_retries=self.output_retries)).run()

    def _async_client(self):
        # Pooled connections belong to the event loop that opened them, so a
        # client cannot be reused across separate asyncio.run() calls.
        for loop in list(self._async_clients):
            if loop.is_closed():
                self._async_clients.pop(loop, None)
        loop = asyncio.get_running_loop()
        if loop not in self._async_clients:
            self._async_clients[loop] = self.llm_config.build_async_client()
        return self._async_clients[loop]

    async def _build_messages_async(self, prompt: str, files: Optional[list[str]], history: list) -> list:
        # Retrieval and file reads block, so keep them off the event loop.
        return await asyncio.to_thread(self._build_messages, prompt, files, history)

    def _remember(self, user_message: dict, response: str) -> None:
        self._conversation_messages.append(user_message)
        self._conversation_messages.append({"role": "assistant", "content": response})
        self._trim_history()

    def chat(
        self,
        message: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> str:
        """Send a message and get a response, maintaining conversation history across calls.

        ``extra_tools`` maps tool names to ``(callable, schema)`` pairs (see
        ``build_tool_schema``) offered to the model for this call only. A name
        that is already registered on the agent raises ``ValueError``.
        """
        return self.chat_detailed(message, files, extra_tools).text

    def chat_detailed(
        self,
        message: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> RunResult:
        """Like :meth:`chat`, returning a :class:`RunResult`."""
        tools = self._merge_tools(extra_tools)
        messages = self._build_messages(message, files, self._conversation_messages)
        user_message = messages[-1]
        result = drive_sync(self._client, self._loop(messages, tools))
        self._remember(user_message, result.text)
        return result

    def _trim_history(self) -> None:
        """Drop the oldest turns once history exceeds ``max_history_messages``."""
        limit = self.max_history_messages
        if limit is None or len(self._conversation_messages) <= limit:
            return
        # Round up to a whole number of turns so history still starts on a user
        # message rather than a dangling assistant reply.
        dropped = len(self._conversation_messages) - limit
        dropped += dropped % 2
        self._conversation_messages = self._conversation_messages[dropped:]
        if self.debug:
            print(f"[debug] trimmed {dropped} message(s) from conversation history")

    def reset_conversation(self) -> None:
        """Clear the stored conversation history."""
        self._conversation_messages = []

    def ask(self, prompt: str, files: Optional[list[str]] = None) -> str:
        """Single LLM call with optional knowledge retrieval but no tool calling."""
        return self.ask_detailed(prompt, files).text

    def ask_detailed(self, prompt: str, files: Optional[list[str]] = None) -> RunResult:
        """Like :meth:`ask`, returning a :class:`RunResult`."""
        messages = self._build_messages(prompt, files, [])
        return drive_sync(self._client, self._single_call(messages))

    def run(
        self,
        prompt: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> str:
        """Run the full agentic loop: knowledge retrieval plus tool calling.

        ``extra_tools`` maps tool names to ``(callable, schema)`` pairs (see
        ``build_tool_schema``) offered to the model for this call only. A name
        that is already registered on the agent raises ``ValueError``.
        """
        return self.run_detailed(prompt, files, extra_tools).text

    def run_detailed(
        self,
        prompt: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> RunResult:
        """Like :meth:`run`, returning a :class:`RunResult`."""
        tools = self._merge_tools(extra_tools)
        messages = self._build_messages(prompt, files, [])
        return drive_sync(self._client, self._loop(messages, tools))

    # Streaming: the same calls, reported event by event.

    def run_stream(
        self,
        prompt: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> Iterator[StreamEvent]:
        """Like :meth:`run`, yielding :class:`StreamEvent` objects as they happen.

        The last event has type ``"result"`` and carries the :class:`RunResult`.
        Nothing happens until the returned iterator is consumed.
        """
        tools = self._merge_tools(extra_tools)
        messages = self._build_messages(prompt, files, [])
        yield from stream_sync(
            self._client, self._loop(messages, tools), self.llm_config.stream_usage, lambda result: None
        )

    def chat_stream(
        self,
        message: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> Iterator[StreamEvent]:
        """Like :meth:`chat`, yielding events as :meth:`run_stream` does.

        The turn is added to the conversation history only once it completes, so
        a stream that is abandoned early leaves no trace in it.
        """
        tools = self._merge_tools(extra_tools)
        messages = self._build_messages(message, files, self._conversation_messages)
        user_message = messages[-1]
        yield from stream_sync(
            self._client, self._loop(messages, tools), self.llm_config.stream_usage,
            lambda result: self._remember(user_message, result.text),
        )

    # Async: each method mirrors the one without the leading "a". Async tools
    # are awaited; sync tools run in a worker thread.

    async def arun(
        self,
        prompt: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> str:
        """Async version of :meth:`run`."""
        return (await self.arun_detailed(prompt, files, extra_tools)).text

    async def arun_detailed(
        self,
        prompt: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> RunResult:
        """Async version of :meth:`run_detailed`."""
        tools = self._merge_tools(extra_tools)
        messages = await self._build_messages_async(prompt, files, [])
        return await drive_async(self._async_client(), self._loop(messages, tools))

    async def achat(
        self,
        message: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> str:
        """Async version of :meth:`chat`."""
        return (await self.achat_detailed(message, files, extra_tools)).text

    async def achat_detailed(
        self,
        message: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> RunResult:
        """Async version of :meth:`chat_detailed`."""
        tools = self._merge_tools(extra_tools)
        messages = await self._build_messages_async(message, files, self._conversation_messages)
        user_message = messages[-1]
        result = await drive_async(self._async_client(), self._loop(messages, tools))
        self._remember(user_message, result.text)
        return result

    async def aask(self, prompt: str, files: Optional[list[str]] = None) -> str:
        """Async version of :meth:`ask`."""
        return (await self.aask_detailed(prompt, files)).text

    async def aask_detailed(self, prompt: str, files: Optional[list[str]] = None) -> RunResult:
        """Async version of :meth:`ask_detailed`."""
        messages = await self._build_messages_async(prompt, files, [])
        return await drive_async(self._async_client(), self._single_call(messages))

    async def arun_stream(
        self,
        prompt: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> AsyncIterator[StreamEvent]:
        """Async version of :meth:`run_stream`."""
        tools = self._merge_tools(extra_tools)
        messages = await self._build_messages_async(prompt, files, [])
        # aclosing: release the connection at once if the consumer stops early.
        async with aclosing(stream_async(
            self._async_client(), self._loop(messages, tools), self.llm_config.stream_usage,
            lambda result: None,
        )) as events:
            async for event in events:
                yield event

    async def achat_stream(
        self,
        message: str,
        files: Optional[list[str]] = None,
        extra_tools: Optional[ToolDict] = None,
    ) -> AsyncIterator[StreamEvent]:
        """Async version of :meth:`chat_stream`."""
        tools = self._merge_tools(extra_tools)
        messages = await self._build_messages_async(message, files, self._conversation_messages)
        user_message = messages[-1]
        # aclosing: release the connection at once if the consumer stops early.
        async with aclosing(stream_async(
            self._async_client(), self._loop(messages, tools), self.llm_config.stream_usage,
            lambda result: self._remember(user_message, result.text),
        )) as events:
            async for event in events:
                yield event
