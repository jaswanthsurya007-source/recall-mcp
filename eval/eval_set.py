"""A small labelled evaluation set for measuring retrieval quality.

Each case is a (query, expected_source) pair. The queries are deliberately
paraphrased so they share few words with the target document -- that is exactly
where semantic search should beat keyword search.
"""

CASES = [
    ("throw away local edits I haven't committed yet", "git-cheatsheet.md"),
    ("move the branch back and discard later work", "git-cheatsheet.md"),
    ("combine another line of work into this one", "git-cheatsheet.md"),
    ("stop a language model from making things up", "rag-explained.md"),
    ("supply an AI with facts beyond its training data", "rag-explained.md"),
    ("find passages by meaning instead of exact words", "rag-explained.md"),
    ("let an assistant call functions and use external data", "mcp-protocol.md"),
    ("how a server and client talk over standard input and output", "mcp-protocol.md"),
    ("an isolated copy of Python so project packages don't clash", "python-basics.md"),
    ("record dependencies so others can reproduce the setup", "python-basics.md"),
]
