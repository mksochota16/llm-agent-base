"""Tests for AgentBase knowledge lifecycle: staleness detection and auto-sync."""
import hashlib
from types import SimpleNamespace

import pytest

from llm_agent_base import AgentBase, LLMConnectionConfig

_DIM = 8


class FakeEmbeddings:
    def __init__(self):
        self.batches: list[int] = []

    def create(self, model, input):
        self.batches.append(len(input))
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=self._vector(t)) for i, t in enumerate(input)
        ])

    @staticmethod
    def _vector(text: str) -> list[float]:
        return [b / 255 for b in hashlib.sha256(text.encode()).digest()[:_DIM]]


@pytest.fixture
def fake(monkeypatch):
    embeddings = FakeEmbeddings()
    client = SimpleNamespace(embeddings=embeddings, chat=SimpleNamespace())
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: client)
    return embeddings


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "knowledge"
    folder.mkdir()
    (folder / "a.md").write_text("alpha document")
    (folder / "b.md").write_text("beta document")
    return folder


def _agent(docs, tmp_path, **kwargs):
    return AgentBase(
        system_prompt="s",
        llm_config=LLMConnectionConfig(model="m", api_key="k"),
        knowledge_folder_path=str(docs),
        knowledge_index_dir=str(tmp_path / "idx"),
        **kwargs,
    )


class TestLoadOrIngest:
    def test_first_call_ingests(self, fake, docs, tmp_path):
        assert _agent(docs, tmp_path).load_or_ingest_knowledge() == 2

    def test_second_call_reuses_index(self, fake, docs, tmp_path):
        _agent(docs, tmp_path).load_or_ingest_knowledge()
        fake.batches.clear()

        assert _agent(docs, tmp_path).load_or_ingest_knowledge() == 0
        assert fake.batches == []

    def test_edited_document_is_resynced(self, fake, docs, tmp_path):
        """The old behaviour left the index stale forever."""
        _agent(docs, tmp_path).load_or_ingest_knowledge()
        (docs / "a.md").write_text("alpha rewritten completely")
        fake.batches.clear()

        agent = _agent(docs, tmp_path)
        assert agent.load_or_ingest_knowledge() == 1
        assert fake.batches == [1]  # only the changed file

        hits = agent.retrieve_knowledge("alpha rewritten completely")
        assert hits[0].text == "alpha rewritten completely"

    def test_new_document_is_picked_up(self, fake, docs, tmp_path):
        _agent(docs, tmp_path).load_or_ingest_knowledge()
        (docs / "c.md").write_text("gamma document")

        agent = _agent(docs, tmp_path)
        assert agent.load_or_ingest_knowledge() == 1
        assert {c.source for c in agent._kb._chunks} == {"a.md", "b.md", "c.md"}

    def test_auto_load_or_ingest_in_constructor(self, fake, docs, tmp_path):
        agent = _agent(docs, tmp_path, auto_load_or_ingest=True)
        assert len(agent._kb._chunks) == 2


class TestRetrievalSettings:
    def test_min_score_is_applied(self, fake, docs, tmp_path):
        loose = _agent(docs, tmp_path, auto_load_or_ingest=True, knowledge_top_k=2)
        assert len(loose.retrieve_knowledge("alpha document")) == 2

        strict = _agent(docs, tmp_path, knowledge_top_k=2, knowledge_min_score=0.999)
        strict.load_or_ingest_knowledge()
        assert len(strict.retrieve_knowledge("alpha document")) == 1

    def test_no_knowledge_base_returns_empty(self, fake):
        agent = AgentBase("s", LLMConnectionConfig(model="m", api_key="k"))
        assert agent.retrieve_knowledge("anything") == []
        assert agent.sync_knowledge() == {}
        assert agent.load_or_ingest_knowledge() == 0


_CHAT_URL = "http://chat.example/api"
_EMBED_URL = "http://embed.example/api"


@pytest.fixture
def routed(monkeypatch):
    """One fake client per base_url, so tests can see which endpoint was called."""
    clients = {
        url: SimpleNamespace(embeddings=FakeEmbeddings(), chat=SimpleNamespace())
        for url in (_CHAT_URL, _EMBED_URL)
    }
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: clients[self.base_url])
    return SimpleNamespace(chat=clients[_CHAT_URL].embeddings, embed=clients[_EMBED_URL].embeddings)


def _chat_config():
    return LLMConnectionConfig(model="chat-b", base_url=_CHAT_URL, api_key="kb", embedding_model="emb-1")


def _embed_config():
    return LLMConnectionConfig(model="emb-2", base_url=_EMBED_URL, api_key="ka", embedding_model="emb-2")


class TestEmbeddingLlmConfig:
    def test_kb_uses_embedding_llm_config(self, routed, docs, tmp_path):
        chat_config, embed_config = _chat_config(), _embed_config()
        agent = AgentBase(
            system_prompt="s",
            llm_config=chat_config,
            knowledge_folder_path=str(docs),
            knowledge_index_dir=str(tmp_path / "idx"),
            embedding_llm_config=embed_config,
        )

        assert agent.llm_config is chat_config
        assert agent.knowledge_llm_config is embed_config
        assert agent._kb.embedding_model == "emb-2"

    def test_chat_and_embedding_routed_separately(self, routed, docs, tmp_path):
        agent = AgentBase(
            system_prompt="s",
            llm_config=_chat_config(),
            knowledge_folder_path=str(docs),
            knowledge_index_dir=str(tmp_path / "idx"),
            embedding_llm_config=_embed_config(),
        )
        agent.load_or_ingest_knowledge()
        agent.retrieve_knowledge("alpha document")

        assert agent._client.embeddings is routed.chat
        assert agent._kb._client.embeddings is routed.embed
        assert routed.embed.batches
        assert routed.chat.batches == []

    def test_auto_ingest_uses_embedding_llm_config(self, routed, docs, tmp_path):
        agent = AgentBase(
            system_prompt="s",
            llm_config=_chat_config(),
            knowledge_folder_path=str(docs),
            knowledge_index_dir=str(tmp_path / "idx"),
            auto_load_or_ingest=True,
            embedding_llm_config=_embed_config(),
        )
        assert len(agent._kb._chunks) == 2
        assert routed.embed.batches
        assert routed.chat.batches == []

    def test_kb_defaults_to_chat_config(self, routed, docs, tmp_path):
        chat_config = _chat_config()
        agent = AgentBase(
            system_prompt="s",
            llm_config=chat_config,
            knowledge_folder_path=str(docs),
            knowledge_index_dir=str(tmp_path / "idx"),
            auto_load_or_ingest=True,
        )
        assert agent.knowledge_llm_config is chat_config
        assert agent._kb.embedding_model == "emb-1"
        assert routed.chat.batches
        assert routed.embed.batches == []

    def test_embedding_config_without_kb_raises(self, routed):
        with pytest.raises(ValueError, match="knowledge_folder_path"):
            AgentBase("s", _chat_config(), embedding_llm_config=_embed_config())

    def test_no_kb_has_no_knowledge_config(self, routed):
        assert AgentBase("s", _chat_config()).knowledge_llm_config is None


class TestSyncKnowledge:
    def test_sync_reports_changes(self, fake, docs, tmp_path):
        agent = _agent(docs, tmp_path, auto_load_or_ingest=True)
        (docs / "b.md").write_text("beta changed")

        summary = agent.sync_knowledge()
        assert summary["updated"] == 1
        assert summary["reused_chunks"] == 1
        assert summary["embedded_chunks"] == 1
