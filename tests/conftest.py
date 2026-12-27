from types import SimpleNamespace

import pytest

from fakes import FakeCompletions
from llm_agent_base import LLMConnectionConfig


@pytest.fixture
def llm(monkeypatch):
    """Fake chat endpoint: set ``llm.responses``, then inspect ``llm.requests``."""
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: client)
    return completions
