# Overview

- **Paper ID:** 2510.09770
- **Title:** GOLD PANNING: Strategic Context Shuffling for Needle-in-Haystack Reasoning
- **Domain:** Long-context retrieval / black-box LLM inference
- **TL;DR:** The paper exploits position bias as a calibrated signal to find relevant documents in long contexts with fewer repeated queries.

## Short Summary

GOLD PANNING addresses needle-in-haystack retrieval where one relevant document is hidden among many distractors. It calibrates how reliable each context position is, then repeatedly reorders documents and performs Bayesian belief updates from model citations. The key finding is that anchoring high-belief documents in reliable positions beats both random permutation self-consistency and entropy-driven probing when position bias is exploitable.

## Key Results

- GP-BELIEF matches PSC with 30-65% fewer queries in the paper's main long-context experiments.
- On Gemma-3-12B PIR, GP-BELIEF reaches about 0.88 F1 by round 4, exceeding PSC's round-8 result of about 0.82.
- Sparse `K=11` calibration approximates full diagnosticity profiles with mean absolute residual below 0.071 across reported models/tasks.
