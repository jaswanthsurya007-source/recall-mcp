"""Measure retrieval quality: semantic vs. keyword search.

Runs the labelled queries in eval_set.py against the knowledge base and reports
recall@k -- the fraction of queries whose expected document appears in the top-k
results -- for each search mode.

Usage (from the repo root, with the project installed):

    python eval/run_eval.py

This needs the embedding model, so it triggers the one-time model download.
Note: with a small corpus the numbers are low-N; treat them as illustrative.
"""

from __future__ import annotations

from pathlib import Path

from eval_set import CASES

from recall.store import DocumentStore

# Resolve the docs folder relative to the repo, so it works from any cwd.
DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
KS = (1, 3)


def recall_at_k(store: DocumentStore, mode: str, k: int) -> float:
    hits = 0
    for query, expected in CASES:
        results = store.search(query, limit=k, mode=mode)
        if any(r.chunk.source == expected for r in results):
            hits += 1
    return hits / len(CASES)


def main() -> None:
    store = DocumentStore(DOCS_DIR, use_embeddings=True)
    if not store.semantic_enabled:
        print("WARNING: embeddings unavailable; semantic numbers will match keyword.")

    print(f"Evaluating {len(CASES)} queries over {len(store.sources())} documents\n")
    header = f"{'mode':<10}" + "".join(f"recall@{k:<6}" for k in KS)
    print(header)
    print("-" * len(header))
    for mode in ("keyword", "semantic", "hybrid"):
        row = f"{mode:<10}"
        for k in KS:
            row += f"{recall_at_k(store, mode, k):<13.0%}"
        print(row)


if __name__ == "__main__":
    main()
