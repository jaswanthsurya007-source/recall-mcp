"""Tests for the DocumentStore.

Most tests use keyword mode (use_embeddings=False) so they run fast and fully
offline -- no model download needed. The semantic path is covered too, using a
tiny stub embedder and a hand-built embedding matrix, so no model is required.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from recall.embeddings import Embedder
from recall.store import DocumentStore

FIXTURES = Path(__file__).parent / "fixtures"


class _StubEmbedder:
    """A fake embedder that returns deterministic vectors, so semantic search
    can be tested without downloading a real model."""

    def __init__(self, query_vec: list[float]) -> None:
        self._query_vec = np.asarray(query_vec, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self._query_vec


@pytest.fixture
def store(tmp_path: Path) -> DocumentStore:
    """A store backed by two small documents in a temporary folder."""
    (tmp_path / "git.md").write_text(
        "# Git\n\n"
        "Use git revert to undo a commit safely.\n\n"
        "Use git branch to list branches.\n",
        encoding="utf-8",
    )
    (tmp_path / "python.md").write_text(
        "# Python\n\nA list is an ordered collection of items.\n",
        encoding="utf-8",
    )
    return DocumentStore(tmp_path, use_embeddings=False)


def test_loads_and_chunks_documents(store: DocumentStore) -> None:
    # Two files; bare headings are merged into the following paragraph.
    assert store.sources() == ["git.md", "python.md"]
    assert len(store.chunks) >= 3


def test_keyword_search_finds_relevant_chunk(store: DocumentStore) -> None:
    results = store.search("undo a commit", limit=3)
    assert results, "expected at least one result"
    assert results[0].chunk.source == "git.md"
    assert "revert" in results[0].chunk.text
    assert results[0].method == "keyword"


def test_empty_query_returns_no_results(store: DocumentStore) -> None:
    assert store.search("", limit=5) == []
    assert store.search("   ", limit=5) == []


def test_search_with_no_matches(store: DocumentStore) -> None:
    assert store.search("xylophone zebra", limit=5) == []


def test_get_document_valid_and_invalid(store: DocumentStore) -> None:
    text = store.get_document("python.md")
    assert text is not None and "ordered collection" in text
    assert store.get_document("missing.md") is None


def test_add_note_creates_and_indexes(store: DocumentStore) -> None:
    source = store.add_note("Shopping List", "Buy milk and eggs at the store.")
    assert source == "shopping-list.md"
    # Immediately searchable after adding.
    results = store.search("buy milk", limit=1)
    assert results and results[0].chunk.source == "shopping-list.md"


def test_add_note_rejects_empty_title(store: DocumentStore) -> None:
    with pytest.raises(ValueError):
        store.add_note("!!!", "body")


def test_add_note_transliterates_accents(store: DocumentStore) -> None:
    source = store.add_note("Café Résumé", "notes about my CV")
    assert source == "cafe-resume.md"


def test_add_note_rejects_oversized_content(store: DocumentStore) -> None:
    with pytest.raises(ValueError):
        store.add_note("Big", "x" * 100_001)


def test_add_note_prevents_path_traversal(store: DocumentStore, tmp_path: Path) -> None:
    # tmp_path is the store's docs_dir (the `store` fixture is built on it).
    source = store.add_note("../../etc/passwd", "malicious")
    # The slug stays inside the docs folder; no parent-directory escape.
    assert "/" not in source
    assert source == "etc-passwd.md"
    assert (tmp_path / source).exists()


def test_add_note_avoids_overwriting(store: DocumentStore) -> None:
    first = store.add_note("Note", "first body")
    second = store.add_note("Note", "second body")
    assert first == "note.md"
    assert second == "note-2.md"


def test_slugify_output_is_always_filesystem_safe() -> None:
    """The slug must never contain path separators, dots, or null bytes."""
    nasty = [
        "../../etc/passwd",
        r"....//....//etc/passwd",
        r"C:\Windows\system32",
        "with\x00null",
        "..",
        ".",
        "normal Title 123",
    ]
    for title in nasty:
        slug = DocumentStore._slugify(title)
        for bad in ("/", "\\", ".", "\x00"):
            assert bad not in slug, f"{title!r} -> {slug!r} contains {bad!r}"
        assert all(c.islower() or c.isdigit() or c == "-" for c in slug)


def test_semantic_search_ranks_by_meaning(store: DocumentStore) -> None:
    # Inject a stub embedder + matrix so we exercise the semantic path offline.
    store.embedder = _StubEmbedder([1.0, 0.0])
    store.embeddings = np.asarray(
        [[1.0, 0.0]] + [[0.0, 1.0]] * (len(store.chunks) - 1), dtype=np.float32
    )
    results = store.search("undo a commit", limit=2, mode="semantic")
    assert results, "expected the aligned chunk to score above the floor"
    assert results[0].chunk is store.chunks[0]
    assert results[0].method == "semantic"


def test_forced_semantic_without_model_raises(store: DocumentStore) -> None:
    # The fixture store has no embeddings; forcing semantic should fail loudly.
    with pytest.raises(ValueError):
        store.search("anything", mode="semantic")


def test_hybrid_search_fuses_rankings(store: DocumentStore) -> None:
    store.embedder = _StubEmbedder([1.0, 0.0])
    store.embeddings = np.asarray(
        [[1.0, 0.0]] + [[0.0, 1.0]] * (len(store.chunks) - 1), dtype=np.float32
    )
    results = store.search("undo a commit", limit=3, mode="hybrid")
    assert results, "hybrid should return fused results"
    assert results[0].method == "hybrid"
    # Chunk 0 ("git revert ... undo a commit") wins both retrievers -> ranks first.
    assert results[0].chunk is store.chunks[0]


def test_forced_hybrid_without_model_raises(store: DocumentStore) -> None:
    with pytest.raises(ValueError):
        store.search("anything", mode="hybrid")


def test_reads_pdf_documents(tmp_path: Path) -> None:
    shutil.copy(FIXTURES / "sample.pdf", tmp_path / "sample.pdf")
    store = DocumentStore(tmp_path, use_embeddings=False)
    assert "sample.pdf" in store.sources()
    # Searchable by content extracted from the PDF.
    results = store.search("powerhouse of the cell", limit=1)
    assert results and results[0].chunk.source == "sample.pdf"
    # get_document returns extracted text, not raw PDF bytes.
    text = store.get_document("sample.pdf")
    assert text is not None and "mitochondria" in text


def test_normalize_makes_unit_rows() -> None:
    m = np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = Embedder._normalize(m)
    assert np.allclose(np.linalg.norm(out[0]), 1.0)  # 3-4-5 triangle -> length 1
    assert np.allclose(out[1], [0.0, 0.0])           # zero row stays zero, no NaN
