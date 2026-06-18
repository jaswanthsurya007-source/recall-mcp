"""Recall MCP server.

Exposes a personal knowledge base to any MCP client (Claude Desktop, Claude
Code, etc.) as a set of callable *tools*. Run it with:

    python -m recall.server

By default it serves documents from the ./data/documents folder. Override with
the RECALL_DOCS_DIR environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from recall.store import DocumentStore, SearchMode

# Where the knowledge-base documents live. Configurable via env var so users
# can point Recall at their own notes without editing code.
DOCS_DIR = Path(os.environ.get("RECALL_DOCS_DIR", "data/documents")).expanduser()

# Upper bound on results, to keep tool output sensible regardless of client input.
MAX_LIMIT = 50

# Create the MCP server. The name shows up in the client's tool list.
mcp = FastMCP("recall")

# Load the documents once at startup.
store = DocumentStore(DOCS_DIR)


@mcp.tool()
def search_documents(query: str, limit: int = 5, mode: SearchMode = "auto") -> str:
    """Search the knowledge base for passages relevant to a query.

    Args:
        query: What to look for, in natural language or keywords.
        limit: Maximum number of passages to return (1-50, default 5).
        mode: "auto" (semantic if available, else keyword), "semantic",
            "keyword" (exact-word matching), or "hybrid" (fuse semantic +
            keyword for the best of both).

    Returns:
        The most relevant passages, each labelled with its source and score.
    """
    valid_modes = ("auto", "semantic", "keyword", "hybrid")
    if mode not in valid_modes:
        return f"Unknown mode {mode!r}. Choose one of: {', '.join(valid_modes)}."
    limit = max(1, min(int(limit), MAX_LIMIT))

    try:
        results = store.search(query, limit=limit, mode=mode)
    except ValueError as exc:
        return f"Could not search: {exc}"

    if not results:
        return f"No matching passages found for: {query!r}"

    blocks = []
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        blocks.append(
            f"[{rank}] {chunk.source} "
            f"(via {result.method} search, relevance {result.score:.2f})\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


@mcp.tool()
def list_sources() -> str:
    """List the documents in the knowledge base and the active search mode."""
    sources = store.sources()
    mode = "semantic (meaning-based)" if store.semantic_enabled else "keyword"
    if not sources:
        return f"No documents loaded from {DOCS_DIR}/. Search mode: {mode}."
    listing = "\n".join(f"- {s}" for s in sources)
    return f"{len(sources)} document(s) loaded (search mode: {mode}):\n{listing}"


@mcp.tool()
def get_document(source: str) -> str:
    """Return the full text of one document by its source name.

    Use list_sources first to see valid names. The caller can then read or
    summarise the returned text.
    """
    text = store.get_document(source)
    if text is None:
        available = ", ".join(store.sources()) or "(none)"
        return f"No document named {source!r}. Available: {available}"
    return text


@mcp.tool()
def add_note(title: str, content: str) -> str:
    """Save a new note to the knowledge base and index it immediately.

    Args:
        title: A short title; also used to name the file.
        content: The note body (plain text or Markdown).

    Returns:
        A confirmation with the created document's source name.
    """
    try:
        source = store.add_note(title, content)
    except ValueError as exc:
        return f"Could not save note: {exc}"
    return f"Saved note as {source!r}. It is now searchable."


def main() -> None:
    """Entry point: run the server over stdio (how MCP clients connect)."""
    mcp.run()


if __name__ == "__main__":
    main()
