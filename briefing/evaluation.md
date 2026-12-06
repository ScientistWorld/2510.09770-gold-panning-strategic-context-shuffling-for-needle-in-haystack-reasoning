# Evaluation

## How a method is evaluated

The evaluator runs the whole experiment itself. A method is a **search policy**: a long-running process that the evaluator starts and talks to over stdin/stdout (one JSON object per line; `data/policy_io.py` implements the framing and documents every message). For each episode (one black-box model/task with its own calibration data and a batch of questions answered in lockstep) the evaluator sends:

1. `start`: `n_documents` N, `k`, `rounds` T, `n_instances`, a `seed`, and the `calibration` counts: `grid_positions`, `trials_per_grid_position`, and per position `gold_trials`/`gold_cited` (trials with the relevant document at that position and how often it was cited) and `distractor_trials`/`distractor_cited` (trials with an irrelevant document there and how often it was cited). Positions are 0-based from the start of the context.
2. for each round `t = 1..T`: `place` → the policy returns, for every question, an ordering of all N document ids (document at position 0 first); the evaluator queries the hidden black-box detector with that ordering and sends `observe` with the cited document ids → the policy returns, for every question, its current prediction (`k` distinct document ids).

The evaluator records every round's prediction as it arrives. The policy never sees the relevant documents, the detector's true citation rates, or the baseline.

A policy is registered by a manifest `checkpoints/policies/<name>.json` containing `{"command": [...]}` (run from the workspace root with the workspace on `PYTHONPATH`; logs must go to stderr). `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh` and `scripts/evaluate.sh` take no arguments and score **every** registered policy. **The ranked entry is `gp_belief`**: the evaluators always write it, and if it has no manifest, crashes, hangs up, returns an ordering that is not a permutation of `0..N-1`, more or fewer than one ordering per question, or a prediction that is not `k` distinct ids, it is scored as failed (the worst value of every metric in every experiment). To be ranked, point `checkpoints/policies/gp_belief.json` at your policy (`bash scripts/method.sh` registers the reference).

The black-box detector cites each document independently, with a probability that depends on the position it was placed at and on whether it is the relevant one. The citation randomness is fixed per (question, round, document), so different policies are compared on identical questions and identical randomness (paired comparisons). The visible split (`eval/train/`, `scores_train.json`, `scores.json`) and the hidden test split use different detector profiles and questions drawn from the same family. Train and test results of an honest method agree within a few hundredths.

## Experiments and metrics

All F1 values are top-1 F1 averaged over questions (with `k=1` this is the fraction of questions whose prediction is the relevant document). The baseline is Permutation Self-Consistency (PSC): an independent uniformly random ordering every round, per-document citation votes, ties broken by the lowest document id. The evaluator runs it on exactly the same questions and randomness.

| experiment | setting | scored metrics (coefficient) |
|---|---|---|
| `main_biased_profile` (weight 0.45) | position-dependent detectors; N=100 (160 profiles x 50 questions), N=200 and N=500 (80 x 50 each); T=8 | `advantage_over_psc` at N=100 (1.0), `advantage_over_psc_n200` (0.8), `advantage_over_psc_n500` (0.8): F1 after 8 queries minus the baseline's |
| `query_efficiency` (0.25) | the N=100 runs | `queries_to_match_psc` (1.0, lower is better): queries at which the F1-by-query curve first reaches the baseline's 8-query F1 (linear interpolation, query 0 = random guess; beyond 8 it extrapolates by the remaining gap up to 16); `mean_f1_over_rounds` (1.0): F1 averaged over queries 1..8 |
| `calibration_mismatch` (0.2) | N=100, 160 x 50; the calibration counts come from a detector whose per-position rates differ from the deployed one (independent Gaussian noise, std 0.75, on the logit of every rate) | `advantage_over_psc` (1.0) |
| `flat_profile_control` (0.1) | N=100, 80 x 50; detectors with no position structure | `shortfall_vs_psc` (1.0, lower is better): max(0, baseline F1 - method F1) after 8 queries; 0 is its bound |

Reported but not weighted: `f1_at_8` (and `_n200`, `_n500`), `f1_at_4`; per-round F1 curves and the baseline's numbers appear under `_f1_by_round` and `_baseline_psc`. `scoring/reference.json` holds the weights, coefficients and the paper's reported numbers.

## Reference points

On the hidden split the reference approach (the paper's method) gets F1 0.89 at N=100 against the baseline's 0.74 (advantage +0.15), reaches the baseline's 8-query quality after about 4.3 queries, keeps an advantage of +0.11 under calibration mismatch, gains more over the baseline as N grows (+0.19 at N=200, +0.22 at N=500), and is within 0.004 of the baseline on flat detectors. Its F1 is about 0.81-0.83 under mismatch and at N=200/500, so there is substantial room above it.

## Optional real-LLM diagnostic (unscored)

`scripts/real_reproduce.sh` runs the original approach and PSC with Qwen2.5-1.5B-Instruct on FLenQA-derived PIR questions (N=20, T=8, 32 questions). This scaled-down attempt did not reproduce the paper's real-model advantage and is not part of any score.
