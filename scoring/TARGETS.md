# Evaluation Targets

All targets are measured by `scripts/evaluate_test.sh` (hidden split) and `scripts/evaluate_train.sh` / `scripts/evaluate.sh` (visible split) on the ranked entry `gp_belief`. Baseline = permutation self-consistency, run by the evaluator on the same questions and citation randomness. Budget: 8 queries, k=1.

## Primary: main_biased_profile

Retrieval quality with position-dependent detectors.
- **Metrics**: `advantage_over_psc` (N=100, coefficient 1.0), `advantage_over_psc_n200` (0.8), `advantage_over_psc_n500` (0.8), all higher is better. `f1_at_8`, `f1_at_8_n200`, `f1_at_8_n500` are reported.
- **Constraint**: one ordering of all N documents per question per round, eight rounds, a prediction of exactly k distinct documents every round. The evaluator enforces all three.

## Primary: query_efficiency

Speed of identification on the N=100 runs.
- **Metrics**: `queries_to_match_psc` (lower is better, coefficient 1.0), `mean_f1_over_rounds` (higher is better, 1.0). `f1_at_4` is reported.
- **Constraint**: it is measured against the baseline's eighth-query F1 on the same questions, so it cannot improve by weakening the baseline.

## Secondary: calibration_mismatch

Robustness when the calibration counts come from a detector that differs from the deployed one.
- **Metric**: `advantage_over_psc` (higher is better, 1.0). `f1_at_8` is reported.

## Constraint: flat_profile_control

No loss when there is no position structure to exploit.
- **Metric**: `shortfall_vs_psc` (lower is better, 1.0; bound 0). `f1_at_8` is reported and is the experiment's primary marker.
