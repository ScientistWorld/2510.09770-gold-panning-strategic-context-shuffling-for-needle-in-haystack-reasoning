# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 13:04] - none
- Started reproduction work for GOLD PANNING.
- Read the paper and identified the core algorithm: calibrated positional diagnosticity, greedy document-position assignment, and Bayesian belief updates from citation observations.

### [2026-06-12 13:08] - method_runs
- Implemented the paper's Algorithm 1 in `method/gold_panning.py`.
- Implemented PSC in `baseline/psc.py` and method-agnostic evaluation in `eval/`.
- Added scripts for download, method, baseline, evaluation, and end-to-end reproduction.

### [2026-06-12 13:12] - core_claim
- Ran the controlled detector setting from the paper's Section 4.5 end to end.
- GP-BELIEF outperformed PSC and GP-ENTROPY on the biased profile, demonstrating the central signal-anchoring claim.

### [2026-06-12 13:17] - core_claim_plus
- Added and validated extra settings beyond the minimum: flat-profile no-bias control, sparse calibration residual, noisy calibration mismatch, and context scaling at multiple document counts.
- Final packaged scores pass `python validate.py --compare`.
