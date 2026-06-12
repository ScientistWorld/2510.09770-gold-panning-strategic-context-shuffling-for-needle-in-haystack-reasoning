# Problem Definition

## Research Question

Long-context question answering and retrieval systems often receive many candidate documents but only a small subset contains the information needed to answer the query. The problem is to identify the relevant document or documents reliably when the model used to inspect the context may be sensitive to where evidence appears in the input.

## Why It Matters

Reliable evidence retrieval is a bottleneck for long-context QA, RAG, legal/scientific review, and agentic search. A good solution should reduce repeated model calls while preserving retrieval quality.

## Success Criteria

A successful system should recover the relevant document among many distractors with high Top-k F1, use fewer repeated queries than random permutation ensembling, remain fair under the same query budget, and lose its advantage when the evaluation removes position-dependent signal.
