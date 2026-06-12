# Research Direction

## Research Problem

This benchmark studies inference-time search for relevant evidence in long contexts when a black-box model's citation behavior depends on context position. The goal is to improve retrieval reliability and query efficiency without changing the underlying black-box detector.

## Core Contribution

The paper's contribution is stateful, position-aware active search over document orderings. Future work should stay within methods that use repeated black-box observations, position reliability information, and sequential decisions about which documents to expose in which positions.

## Approach Scope

Improvements may change the document scoring rule, belief model, calibration estimator, assignment policy, stopping rule, or robustness strategy. The black-box observation setting and the needle retrieval objective must remain central.

## Out of Bounds

Solving the task by directly reading hidden labels, training a supervised classifier on the test labels, replacing the black-box detector with a stronger oracle, or switching to a different problem formulation is out of scope. Increasing the query budget or reducing the number of distractors is resource scaling, not an improvement to this research direction.
