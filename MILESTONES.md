# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 13:20] - method_runs
- Completed a controlled-detector reproduction of GOLD PANNING with GP-BELIEF, GP-ENTROPY, and PSC.
- Verified the paper's algorithmic mechanics and controlled-detector ablations, but this does not by itself establish the paper's real-LLM FLenQA core claim.
- `python validate.py --compare` passes locally and in completed CPU container job `bd9bf784-f44`.

### [2026-06-12 13:33] - method_runs
- Added a scaled real-LLM FLenQA/PIR path using the already-staged Qwen2.5-1.5B-Instruct model.
- Added artifact-driven scoring for real FLenQA outputs with evaluator-side labels reconstructed from the fixed dataset and seed.
- Submitting a GPU job to run GP-BELIEF and PSC on `N=50`, `T=8` FLenQA-derived PIR instances.

### [2026-06-12 13:37] - core_claim_plus
- Audited `method/`, `eval/`, scripts, and scoring files. The controlled-detector code implements the paper's actual GOLD PANNING computation: diagnostic position assignment, repeated citation observations, and Bayesian belief updates.
- Confirmed evaluation is method-independent, reconstructs fixed labels from `data/`, and `python validate.py --compare` passes for existing controlled artifacts.
- The controlled reproduction supports the core query-efficiency claim plus additional controlled settings, but `secondary_claims` remains pending because real FLenQA/Qwen artifacts are not present yet.
