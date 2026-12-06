# Problem Definition

## Research Question

A long-context question answering or retrieval system receives many candidate documents, of which exactly one (here: `k=1`, known in advance) contains the needed evidence. The only tool for finding it is a black-box model that, when shown the documents in some order, returns the set of documents it cites. Its citation behaviour depends strongly on *where* a document sits in the context: some positions surface relevant documents reliably, others hide them, and some positions also attract citations of irrelevant documents. The model can be queried a fixed, small number of times per question (eight), and each query may present the documents in any order.

How should the queries be spent, and how should the answers be combined, so that the relevant document is identified as reliably and as early as possible?

## What Is Available

- The number of documents `N`, the number of relevant documents `k`, the query budget `T`.
- A one-off calibration run of the black-box model on synthetic instances with a known relevant document placed at a sparse grid of positions (counts of how often the relevant document, and how often irrelevant documents, were cited at each position). In some settings the calibration was collected under conditions that differ from deployment.
- After each query, the set of cited documents.

## Why It Matters

Reliable evidence retrieval is a bottleneck for long-context QA, retrieval-augmented generation, legal/scientific review and agentic search. Each extra model call costs latency and money, and the strongest models are only reachable as black boxes, so their internals cannot be modified.

## Success Criteria

A successful approach identifies the relevant document among many distractors with high top-1 F1 within the query budget, reaches the quality of the simple repeated-random-ordering baseline with fewer queries, keeps working when the calibration is imperfect and when the candidate set grows to hundreds of documents, and does not do worse than that baseline when the model has no position-dependent behaviour to exploit.
