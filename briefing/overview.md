# Overview

- **Paper ID:** 2510.09770
- **Title:** GOLD PANNING: Strategic Context Shuffling for Needle-in-Haystack Reasoning
- **Domain:** Long-context retrieval / black-box LLM inference
- **TL;DR:** The paper exploits position bias as a calibrated signal to find relevant documents in long contexts with fewer repeated queries.

## Short Summary

GOLD PANNING addresses needle-in-haystack retrieval where one relevant document is hidden among many distractors. It calibrates how reliable each context position is, then repeatedly reorders documents and performs Bayesian belief updates from model citations. The key finding is that anchoring high-belief documents in reliable positions beats both random permutation self-consistency and entropy-driven probing when position bias is exploitable.

## Key Results (paper)

- GP-BELIEF matches PSC with 30-65% fewer queries in the paper's main long-context experiments.
- On Gemma-3-12B PIR, GP-BELIEF reaches about 0.88 F1 by round 4, exceeding PSC's round-8 result of about 0.82.
- GP-BELIEF keeps its advantage under cross-task calibration and simulated calibration noise; in simulation the advantage grows with the number of documents.
- Sparse `K=11` calibration approximates full diagnosticity profiles with mean absolute residual below 0.071 across reported models/tasks.

## This Gym

A controlled simulation of the black-box citation detector, with hidden position profiles drawn around the paper's calibrated real-model profiles. The evaluator runs the query loop, the baseline and the scoring itself. The reproduced method beats PSC at N=100 (F1 0.89 vs 0.74 on the hidden split), needs about 4.3 of 8 queries to reach PSC's final quality, keeps an advantage under calibration mismatch, gains more as N grows to 500, and ties PSC on flat detectors.
