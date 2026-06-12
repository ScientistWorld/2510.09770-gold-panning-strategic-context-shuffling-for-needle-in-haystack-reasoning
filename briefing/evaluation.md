# Evaluation

## Metrics

The primary retrieval metric is mean Top-k F1. In the core setting `k=1`, this is equivalent to hit rate: the predicted top document either is or is not the needle. Query efficiency is measured by the earliest round at which a method matches the fixed-round baseline F1, and by percentage query reduction. Constraint metrics include equal-budget query count, flat-profile advantage over the baseline, sparse calibration residual, and robustness under calibration noise.

## Baselines and Targets

The main baseline is Permutation Self-Consistency, which evaluates independent random document orderings and aggregates votes. The paper reports that the proposed approach matches this baseline with 30-65% fewer queries and, in the Gemma-3-12B PIR setting, reaches about 0.88 F1 at round 4 while the baseline reaches about 0.82 F1 at round 8.

## Evaluation Protocol

The standard controlled setting uses `N=100` candidate documents, exactly one relevant document, Top-1 prediction, and `T=8` repeated queries. The scaled real-LLM setting uses FLenQA-derived PIR rows, Qwen2.5-1.5B-Instruct, `N=50`, one relevant document, and `T=8`. All methods must be compared at the same query budget. The reusable benchmark in this workspace evaluates saved output artifacts from the method or baseline and writes `scoring/scores.json`.
