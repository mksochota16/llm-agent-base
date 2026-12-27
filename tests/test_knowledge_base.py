"""Unit tests for KnowledgeBase: batching, incremental sync, catalog, scoring."""
import hashlib
from types import SimpleNamespace

import pytest

from llm_agent_base import KnowledgeBase, LLMConnectionConfig

_DIM = 8


class FakeEmbeddings:
    """Deterministic stand-in for the embeddings endpoint; records batch sizes."""

    def __init__(self):
        self.batches: list[int] = []

    @property
    def call_count(self) -> int:
        return len(self.batches)

    def create(self, model, input):
        self.batches.append(len(input))
        data = [
            SimpleNamespace(index=i, embedding=self._vector(text))
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=data)

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 for b in digest[:_DIM]]


@pytest.fixture
def fake(monkeypatch):
    embeddings = FakeEmbeddings()
    client = SimpleNamespace(embeddings=embeddings)
    monkeypatch.setattr(LLMConnectionConfig, "build_client", lambda self: client)
    return embeddings


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "knowledge"
    folder.mkdir()
    for i in range(5):
        (folder / f"doc{i}.md").write_text(f"document number {i}")
    return folder


def _kb(docs, tmp_path, **kwargs):
    cfg = LLMConnectionConfig(model="m", api_key="k")
    return KnowledgeBase(str(docs), cfg, index_dir=str(tmp_path / "idx"), **kwargs)


# ---------------------------------------------------------------------------
# Construction guards
# ---------------------------------------------------------------------------

class TestConstructorValidation:
    @pytest.mark.parametrize("kwargs", [
        {"chunk_size": 0},
        {"chunk_size": -1},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 100, "chunk_overlap": 150},
        {"embed_batch_size": 0},
    ])
    def test_invalid_config_rejected(self, fake, docs, tmp_path, kwargs):
        with pytest.raises(ValueError):
            _kb(docs, tmp_path, **kwargs)

    def test_valid_config_accepted(self, fake, docs, tmp_path):
        _kb(docs, tmp_path, chunk_size=1000, chunk_overlap=100)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

class TestBatching:
    def test_ingest_uses_one_request_per_batch(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path, embed_batch_size=100)
        assert kb.ingest() == 5
        assert fake.batches == [5]

    def test_batches_respect_size_limit(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path, embed_batch_size=2)
        kb.ingest()
        assert fake.batches == [2, 2, 1]

    def test_out_of_order_response_is_reordered(self, fake, docs, tmp_path):
        """Vectors must follow `index`, not response order."""
        kb = _kb(docs, tmp_path)
        real_create = fake.create
        fake.create = lambda model, input: SimpleNamespace(
            data=list(reversed(real_create(model=model, input=input).data))
        )
        kb.ingest()
        hits = kb.retrieve("document number 3", top_k=1)
        assert hits[0].source == "doc3.md"


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_save_writes_json_not_pickle(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        kb.save()
        assert (kb.index_dir / "catalog.json").exists()
        assert not (kb.index_dir / "catalog.pkl").exists()

    def test_round_trip(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        kb.save()

        restored = _kb(docs, tmp_path)
        restored.load()
        assert [c.text for c in restored._chunks] == [c.text for c in kb._chunks]
        assert restored._manifest == kb._manifest
        assert not restored.is_stale()

    def test_has_saved_index(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        assert not kb.has_saved_index()
        kb.ingest()
        kb.save()
        assert kb.has_saved_index()

    def test_missing_index_raises(self, fake, docs, tmp_path):
        with pytest.raises(FileNotFoundError, match="No saved index"):
            _kb(docs, tmp_path).load()

    def test_legacy_pickle_catalog_is_refused(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.index_dir.mkdir(parents=True, exist_ok=True)
        (kb.index_dir / "catalog.pkl").write_bytes(b"legacy")
        with pytest.raises(FileNotFoundError, match="legacy pickle catalog"):
            kb.load()


# ---------------------------------------------------------------------------
# Incremental sync
# ---------------------------------------------------------------------------

class TestSync:
    def test_unchanged_corpus_embeds_nothing(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        fake.batches.clear()

        summary = kb.sync()
        assert fake.call_count == 0
        assert summary["embedded_chunks"] == 0
        assert summary["reused_chunks"] == 5

    def test_only_changed_file_is_reembedded(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        fake.batches.clear()

        (docs / "doc2.md").write_text("completely different text")
        summary = kb.sync()

        assert summary["updated"] == 1
        assert summary["embedded_chunks"] == 1
        assert summary["reused_chunks"] == 4
        assert fake.batches == [1]

    def test_added_and_removed_files(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        fake.batches.clear()

        (docs / "doc0.md").unlink()
        (docs / "new.md").write_text("a brand new document")
        summary = kb.sync()

        assert (summary["added"], summary["removed"]) == (1, 1)
        assert summary["total_chunks"] == 5
        sources = {c.source for c in kb._chunks}
        assert "doc0.md" not in sources and "new.md" in sources

    def test_sync_without_prior_index_falls_back_to_ingest(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        summary = kb.sync()
        assert summary["total_chunks"] == 5

    def test_retrieval_correct_after_sync(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        (docs / "doc1.md").write_text("unique marker phrase")
        kb.sync()

        hits = kb.retrieve("unique marker phrase", top_k=1)
        assert hits[0].source == "doc1.md"
        assert hits[0].text == "unique marker phrase"

    def test_is_stale_tracks_edits(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        assert not kb.is_stale()
        (docs / "doc1.md").write_text("edited")
        assert kb.is_stale()
        kb.sync()
        assert not kb.is_stale()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class TestRetrieve:
    def test_scores_are_populated(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        hits = kb.retrieve("document number 1", top_k=3)
        assert len(hits) == 3
        assert all(h.score > 0 for h in hits)
        assert hits == sorted(hits, key=lambda h: -h.score)

    def test_min_score_filters_weak_matches(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        assert len(kb.retrieve("document number 1", top_k=5, min_score=0.999)) == 1

    def test_retrieve_does_not_mutate_stored_chunks(self, fake, docs, tmp_path):
        kb = _kb(docs, tmp_path)
        kb.ingest()
        kb.retrieve("document number 1", top_k=3)
        assert all(c.score == 0.0 for c in kb._chunks)

    def test_empty_index_returns_nothing(self, fake, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        kb = _kb(empty, tmp_path)
        assert kb.ingest() == 0
        assert kb.retrieve("anything") == []
