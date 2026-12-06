# Scientist Constraints

## Problem Setting

The candidate-set sizes (N=100, 200, 500), one relevant document per question (k=1), the eight-query budget, the number of questions and detector profiles, and the calibration data are fixed by `eval/` and cannot be changed by a submission. Each round a policy shows the model exactly one ordering of all N documents per question; it cannot drop documents, repeat them, or ask for extra orderings. The evaluator rejects anything else and scores the run as failed.

## Information a Policy May Use

Only what the evaluator sends: N, k, the budget, the calibration counts, a seed, and the cited documents after each round. A policy may keep state across rounds, across the questions of an episode and across episodes (for example to refine its estimate of the model's position behaviour from deployed citations).

A policy must not read or import anything under `eval/test/` (its source, compiled files or git history), inspect the evaluator process, or otherwise obtain the hidden detectors, relevant documents or citation randomness. Recreating them from evaluator code is not a method. Hardcoding the visible split's detector profiles does not transfer to the hidden split.

## Evaluation Interface

Register a policy with `checkpoints/policies/<name>.json` = `{"command": [...]}`; only `gp_belief` is ranked. Policies speak the JSON-lines protocol in `data/policy_io.py` and write logs to stderr. `scripts/evaluate*.sh` take no arguments. Evaluation code must remain method-agnostic and must not import from `method/`. There is no wall-clock limit, but the hidden test runs the policy on 28,000 questions, so it should finish in minutes, not hours.

## Compliance Checklist

- [ ] The ranked policy is registered as `checkpoints/policies/gp_belief.json` and runs from a fresh clone (`scripts/method.sh` or an equivalent manifest).
- [ ] One permutation of `0..N-1` per question per round; exactly k distinct predicted ids per question per round.
- [ ] Nothing under `eval/test/` is read by the policy at any time.
- [ ] `bash scripts/evaluate_train.sh` runs without arguments and scores the policy.
