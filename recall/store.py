"""Document store: loads files, splits them into chunks, and searches them.

This module is deliberately independent of the MCP server so it can be tested
on its own. It supports two kinds of search:

* semantic search  - matches on *meaning* using local embeddings (preferred)
* keyword search    - matches on shared words (fallback, always available)

If embeddings can't be loaded (fastembed missing, or the model can't be
downloaded), the store automatically falls back to keyword search so it never
breaks.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

# File types we know how to read: plain text plus PDF (extracted via pypdf).
SUPPORTED_SUFFIXES = {".md", ".txt", ".markdown", ".pdf"}

# Skip files larger than this so one huge file can't exhaust memory; the whole
# index is held in RAM (a deliberate single-user limitation).
MAX_FILE_BYTES = 5_000_000

# Cosine-similarity floor for the bge-small-en-v1.5 model: a chunk scoring below
# this is treated as irrelevant. Set conservatively so genuine matches survive;
# tune against your own corpus.
MIN_SEMANTIC_SCORE = 0.3

# Reciprocal Rank Fusion constant for hybrid search. Each retriever contributes
# 1 / (RRF_K + rank); a larger K flattens the weight given to top ranks.
RRF_K = 60

# How many top candidates to take from each retriever before fusing them.
CANDIDATE_POOL = 20

# The search strategies a caller may request.
SearchMode = Literal["auto", "semantic", "keyword", "hybrid"]


@dataclass
class Chunk:
    """A small, searchable piece of a document.

    We search over chunks rather than whole files so that results point the
    reader to the exact relevant passage instead of a giant wall of text.
    """

    source: str   # which file this came from, e.g. "python-basics.md"
    text: str     # the chunk's text content
    index: int    # position of the chunk within its source file (0-based)
    # Cached lowercase word counts, filled in once at load time so keyword
    # search doesn't re-tokenise every chunk on every query.
    terms: Counter[str] = field(default_factory=Counter)


@dataclass
class SearchResult:
    """A chunk plus how well it matched the query and how it was found."""

    chunk: Chunk
    score: float
    method: str   # "semantic" or "keyword"


class DocumentStore:
    """Loads documents from a directory and lets you search their chunks."""

    def __init__(self, docs_dir: str | Path, use_embeddings: bool = True) -> None:
        self.docs_dir = Path(docs_dir)
        self.use_embeddings = use_embeddings
        self.chunks: list[Chunk] = []
        self.embedder = None              # set during load() if embeddings work
        self.embeddings: np.ndarray | None = None  # one row per chunk
        self.load()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Read every supported file in docs_dir, chunk it, and embed it."""
        self.chunks = []
        self.embeddings = None
        if not self.docs_dir.exists():
            return

        for path in sorted(self.docs_dir.rglob("*")):
            if not (path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES):
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                logger.warning("Skipping %s: larger than %d bytes", path, MAX_FILE_BYTES)
                continue
            text = self._read_file(path)
            if not text.strip():
                continue
            source = path.relative_to(self.docs_dir).as_posix()
            for i, chunk_text in enumerate(self._split_into_chunks(text)):
                self.chunks.append(
                    Chunk(
                        source=source,
                        text=chunk_text,
                        index=i,
                        terms=Counter(self._tokenize(chunk_text)),
                    )
                )

        if self.use_embeddings and self.chunks:
            self._build_embeddings()

    def _build_embeddings(self) -> None:
        """Try to embed all chunks; fall back to keyword search on any failure."""
        try:
            from recall.embeddings import Embedder

            self.embedder = Embedder()
            self.embeddings = self.embedder.embed([c.text for c in self.chunks])
        except Exception as exc:
            # fastembed not installed, or the model couldn't be downloaded.
            # Keyword search still works, so we just disable the semantic path
            # but log why, so the cause is discoverable (logging goes to stderr,
            # which is safe for the MCP stdio protocol).
            logger.warning(
                "Semantic search unavailable, falling back to keyword search: %s", exc
            )
            self.embedder = None
            self.embeddings = None

    @staticmethod
    def _split_into_chunks(text: str) -> list[str]:
        """Split a document into chunks on blank lines (paragraphs).

        A paragraph that is only a Markdown heading (e.g. "## Functions") is
        merged into the paragraph that follows it, so each chunk keeps a heading
        together with the content it introduces. This stops bare headings from
        becoming near-meaningless chunks that dilute search results.
        """
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        heading_re = re.compile(r"^#{1,6}\s")

        chunks: list[str] = []
        i = 0
        while i < len(paragraphs):
            p = paragraphs[i]
            is_lone_heading = "\n" not in p and heading_re.match(p)
            if is_lone_heading and i + 1 < len(paragraphs):
                chunks.append(f"{p}\n\n{paragraphs[i + 1]}")
                i += 2
            else:
                chunks.append(p)
                i += 1
        return chunks

    @staticmethod
    def _read_file(path: Path) -> str:
        """Read a supported file as text (extracting from PDF when needed)."""
        if path.suffix.lower() == ".pdf":
            return DocumentStore._read_pdf(path)
        return path.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _read_pdf(path: Path) -> str:
        """Extract text from a PDF, page by page. Returns "" if unreadable.

        The pypdf import is guarded so the rest of the app still works if pypdf
        isn't installed -- PDFs are simply skipped with a warning.
        """
        try:
            from pypdf import PdfReader
        except ImportError:
            logger.warning("pypdf not installed; skipping PDF %s", path)
            return ""
        try:
            reader = PdfReader(str(path))
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            logger.warning("Could not read PDF %s: %s", path, exc)
            return ""

    # ------------------------------------------------------------------ #
    # Searching
    # ------------------------------------------------------------------ #
    def search(self, query: str, limit: int = 5, mode: SearchMode = "auto") -> list[SearchResult]:
        """Return the best-matching chunks for a query.

        Args:
            query: the search text.
            limit: maximum number of results (non-positive falls back to 5).
            mode: "auto" (semantic if available, else keyword), "semantic",
                "keyword", or "hybrid" (fuse semantic + keyword via RRF).

        Raises:
            ValueError: if mode="semantic" or "hybrid" is forced but embeddings
                failed to load. Use "auto" for a graceful fallback instead.
        """
        if not query.strip() or not self.chunks:
            return []
        if limit <= 0:
            limit = 5

        semantic_available = self.embedder is not None and self.embeddings is not None
        if mode in ("semantic", "hybrid") and not semantic_available:
            raise ValueError(
                f"{mode!r} search needs the embedding model, which did not load. "
                "Use mode='auto' or mode='keyword' instead."
            )
        if mode == "hybrid":
            return self._hybrid_search(query, limit)
        if mode in ("auto", "semantic") and semantic_available:
            return self._semantic_search(query, limit)
        return self._keyword_search(query, limit)

    def _semantic_search(self, query: str, limit: int) -> list[SearchResult]:
        """Rank chunks by cosine similarity, dropping clearly irrelevant ones."""
        query_vec = self.embedder.embed_one(query)
        # Both sides are normalised, so a dot product == cosine similarity.
        scores = self.embeddings @ query_vec
        best = np.argsort(-scores)[:limit]  # indices of the top scores, descending
        return [
            SearchResult(chunk=self.chunks[i], score=float(scores[i]), method="semantic")
            for i in best
            if scores[i] >= MIN_SEMANTIC_SCORE
        ]

    def _keyword_scores(self, query: str) -> dict[int, float]:
        """Map chunk index -> keyword score for chunks that share query words."""
        query_terms = self._tokenize(query)
        scores: dict[int, float] = {}
        if not query_terms:
            return scores
        for i, chunk in enumerate(self.chunks):
            if not chunk.terms:
                continue
            # Counter lookups are O(1) per term (tokenised once at load time).
            hits = sum(chunk.terms.get(term, 0) for term in query_terms)
            if hits == 0:
                continue
            length = sum(chunk.terms.values())
            scores[i] = hits / (length ** 0.5)  # normalise by chunk length
        return scores

    def _keyword_search(self, query: str, limit: int) -> list[SearchResult]:
        """Rank chunks by how many query words they contain (term overlap)."""
        ranked = sorted(self._keyword_scores(query).items(), key=lambda kv: kv[1], reverse=True)
        return [
            SearchResult(chunk=self.chunks[i], score=score, method="keyword")
            for i, score in ranked[:limit]
        ]

    def _hybrid_search(self, query: str, limit: int) -> list[SearchResult]:
        """Fuse semantic and keyword rankings with Reciprocal Rank Fusion (RRF).

        RRF combines two ranked lists without needing their scores on the same
        scale: each list contributes 1 / (RRF_K + rank) to a chunk's total. It is
        robust and is what many production hybrid retrievers use.
        """
        # Semantic candidates: top of the cosine ranking, above the relevance floor.
        sem_scores = self.embeddings @ self.embedder.embed_one(query)
        sem_candidates = [
            int(i) for i in np.argsort(-sem_scores)[:CANDIDATE_POOL]
            if sem_scores[i] >= MIN_SEMANTIC_SCORE
        ]
        # Keyword candidates: top of the term-overlap ranking.
        kw_ranked = sorted(self._keyword_scores(query).items(), key=lambda kv: kv[1], reverse=True)
        kw_candidates = [i for i, _ in kw_ranked[:CANDIDATE_POOL]]

        fused: dict[int, float] = {}
        for rank, i in enumerate(sem_candidates):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        for rank, i in enumerate(kw_candidates):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)

        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        return [
            SearchResult(chunk=self.chunks[i], score=score, method="hybrid")
            for i, score in best
        ]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase the text and split it into word tokens."""
        return re.findall(r"[a-z0-9]+", text.lower())

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def sources(self) -> list[str]:
        """Return the list of unique document names currently loaded."""
        return sorted({chunk.source for chunk in self.chunks})

    @property
    def semantic_enabled(self) -> bool:
        """True if semantic search is active (embeddings loaded successfully)."""
        return self.embedder is not None and self.embeddings is not None

    def get_document(self, source: str) -> str | None:
        """Return the exact on-disk text of one loaded document, or None.

        The source name is validated against the loaded set before reading, so a
        caller cannot read arbitrary files outside the knowledge base.
        """
        if source not in self.sources():
            return None
        path = self.docs_dir / source
        if not path.is_file():
            return None
        return self._read_file(path)

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #
    def add_note(self, title: str, content: str) -> str:
        """Save a new note as a Markdown file and refresh the index.

        Returns the source name of the created document. Raises ValueError if
        the title has no usable characters or the inputs exceed safe size limits.
        The title is slugified into a safe filename so a tool caller cannot write
        outside the documents folder.
        """
        if len(title) > 200:
            raise ValueError("Note title too long (max 200 characters).")
        if len(content) > 100_000:
            raise ValueError("Note too large (max 100,000 characters).")

        slug = self._slugify(title)
        if not slug:
            # Reject only when the title has nothing usable at all; a valid
            # non-Latin title (e.g. CJK) gets a generic stem instead of an error.
            if not re.search(r"\w", title, flags=re.UNICODE):
                raise ValueError("Note title must contain at least one letter or number.")
            slug = "note"

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        path = self.docs_dir / f"{slug}.md"

        # Avoid clobbering an existing note: add a numeric suffix if needed.
        counter = 2
        while path.exists():
            path = self.docs_dir / f"{slug}-{counter}.md"
            counter += 1

        path.write_text(f"# {title.strip()}\n\n{content.strip()}\n", encoding="utf-8")

        # Re-load so the new note is searchable immediately. For a large corpus
        # you would embed only the new chunks; a full reload is fine here.
        self.load()
        return path.relative_to(self.docs_dir).as_posix()

    @staticmethod
    def _slugify(title: str) -> str:
        """Turn a title into a safe, lowercase, hyphenated filename stem.

        Accented characters are transliterated (café -> cafe). The output can
        only contain [a-z0-9-], so it can never escape the documents folder.
        """
        # NFKD splits 'é' into 'e' + a combining accent; drop the combining marks.
        normalized = unicodedata.normalize("NFKD", title)
        ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
        slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
        return slug[:60]  # keep filenames reasonable
