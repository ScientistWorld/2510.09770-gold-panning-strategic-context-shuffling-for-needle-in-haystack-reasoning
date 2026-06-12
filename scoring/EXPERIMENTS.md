# Experiment Overview

## main_biased_profile

Tests whether the reproduced system can identify a single relevant document among many distractors under the paper's standard controlled setting where context positions differ in reliability.

## query_efficiency

Tests whether the same retrieval quality can be achieved with fewer repeated queries than the random-ordering baseline.

## flat_profile_control

Tests whether the claimed advantage depends on a genuine position-sensitive evaluation condition rather than a generic ensembling or scoring artifact.

## sparse_calibration

Tests whether a small fixed set of sampled positions is enough to approximate the full position-reliability profile.

## calibration_mismatch

Tests whether the retrieval improvement remains when the position-reliability estimate is imperfect.

## context_scaling

Tests whether the retrieval advantage changes as the number of candidate documents increases.

## real_flenqa_pir_qwen_scaled

Tests whether the position-aware search loop improves query efficiency on actual local-model citation outputs rather than on a simulated detector.
