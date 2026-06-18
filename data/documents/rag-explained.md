# Retrieval-Augmented Generation (RAG)

RAG is a technique that gives a language model access to external knowledge it
was not trained on. Instead of relying only on what the model memorised, you
*retrieve* relevant documents at question time and feed them into the prompt.

## Why RAG matters

Language models have a fixed knowledge cutoff and cannot know about your private
documents. RAG solves both problems: it keeps answers grounded in real,
up-to-date, source material and reduces hallucination because the model is
answering from provided text rather than memory.

## How RAG works

1. Split your documents into small chunks.
2. Convert each chunk into an embedding (a list of numbers capturing meaning).
3. Store the embeddings in a vector index.
4. When a question arrives, embed the question and find the chunks whose
   embeddings are closest to it.
5. Put those chunks into the prompt and let the model answer using them.

## Semantic vs keyword search

Keyword search matches exact words. Semantic search matches *meaning*, so a
query for "how to undo a commit" can find a passage about "reverting changes"
even though no words overlap. Embeddings are what make semantic search possible.
