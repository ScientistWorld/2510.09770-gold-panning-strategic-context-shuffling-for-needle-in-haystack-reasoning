# Experiment Overview

Every experiment is run by the evaluator itself: it holds the hidden detectors, the hidden relevant documents and the citation randomness, runs the random-ordering baseline on the same questions, and queries the submitted search policy round by round. Scores are recomputed from the policy's raw per-round orderings and predictions. A policy that fails anywhere is scored at the worst value of every metric.

## main_biased_profile

Establishes whether a search policy finds the single relevant document among many distractors better than repeated random orderings, within the same eight-query budget, when the black-box model's citation reliability depends on context position. It is measured at 100 candidates (the standard setting) and at 200 and 500 candidates, where random orderings rarely place the relevant document somewhere useful and the room for improvement is largest.

## query_efficiency

Establishes how quickly retrieval quality builds up over the query budget on the standard setting: how many queries are needed to reach the baseline's final quality, and the quality averaged over all eight queries. This is the "same quality with fewer model calls" question.

## calibration_mismatch

Establishes whether the improvement survives when the one-off calibration of the model's position behaviour was collected under conditions that differ from deployment, so the calibration counts describe a different detector than the one being queried.

## flat_profile_control

A constraint: when the model has no position-dependent behaviour, reordering cannot help, and a method must not end up worse than the random-ordering baseline. Only shortfalls below the baseline are penalised.
