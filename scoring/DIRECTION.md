# Research Direction

## Research Problem

This benchmark studies inference-time search for one relevant document among many when the only tool is a black-box model whose citations depend on where documents sit in its context. The goal is to identify the relevant document more reliably and with fewer queries than repeated random orderings, under the same query budget, without access to model internals.

## Core Contribution

The paper's contribution is stateful, position-aware active search: calibrate how informative each context position is, keep beliefs about every document, and choose each query's document arrangement from those beliefs so that promising documents are examined where the model is most reliable.

## Approach Scope

Improvements may change how calibration counts are turned into a position model (smoothing, shrinkage, estimating rates at every position, refining them from deployed citations), how positions are ranked or valued, how documents are assigned to positions (non-greedy, look-ahead or exploration-aware assignment), the belief model and its use of the known number of relevant documents, and the per-round decision rule. The black-box observation setting, the fixed query budget and the needle-retrieval objective must stay as they are.

Where the reference falls short: under calibration mismatch it keeps only about three quarters of its advantage (F1 about 0.82); at 200 and 500 candidates its F1 is about 0.81-0.83; and at 100 candidates (F1 0.89) it still needs about 4.3 of its 8 queries to reach the baseline's eight-query quality.

## Out of Bounds

Reading the hidden test (`eval/test/`), recreating its detectors or labels, inspecting the evaluator process, changing the budget, the number of candidates or the baseline, and submitting a different problem formulation are out of scope. Increasing the number of queries or reducing the number of distractors is resource scaling, not an improvement to this research direction.
