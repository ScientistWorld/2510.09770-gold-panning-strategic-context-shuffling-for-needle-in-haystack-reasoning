# Evaluation Targets

## Primary: main_biased_profile

Tests retrieval quality in the standard controlled needle setting with many distractors and a position-sensitive black-box detector.
- **Metric**: `f1_at_8` (higher is better)
- **Constraint**: `query_count` must remain fixed across methods.

## Primary: query_efficiency

Tests whether the system reaches the baseline's final retrieval quality with fewer repeated queries.
- **Metric**: `query_reduction_pct` (higher is better)
- **Constraint**: `f1_at_matched_query` must be comparable to the baseline target.

## Constraint: flat_profile_control

Tests whether any claimed advantage disappears when the detector has no position-dependent reliability pattern.
- **Metric**: `absolute_advantage_over_psc` (lower is better)

## Constraint: sparse_calibration

Tests whether a sparse fixed-grid estimate accurately approximates the full diagnosticity profile.
- **Metric**: `calibration_residual_mae` (lower is better)

## Primary: calibration_mismatch

Tests whether retrieval quality remains above the baseline when the position profile estimate is noisy.
- **Metric**: `advantage_over_psc` (higher is better)

## Primary: context_scaling

Tests whether the advantage over random placement grows as the document set becomes larger.
- **Metric**: `advantage_over_psc` (higher is better)

## Primary: real_flenqa_pir_qwen_scaled

Tests the central paper claim on real local LLM citation behavior: position-aware GOLD PANNING should reach or exceed the PSC baseline with fewer repeated queries on FLenQA-derived PIR MDQA instances.
- **Metric**: `query_reduction_pct` (higher is better)
- **Constraint**: `f1_at_8` and `hit_rate_at_8` must remain comparable to or better than PSC under the same model, data, document count, and query budget.
