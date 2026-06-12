# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-12 13:20] - method_runs
- Completed a controlled-detector reproduction of GOLD PANNING with GP-BELIEF, GP-ENTROPY, and PSC.
- Verified the paper's algorithmic mechanics and controlled-detector ablations, but this does not by itself establish the paper's real-LLM FLenQA core claim.
- `python validate.py --compare` passes locally and in completed CPU container job `bd9bf784-f44`.

### [2026-06-12 13:33] - method_runs
- Added a scaled real-LLM FLenQA/PIR path using the already-staged Qwen2.5-1.5B-Instruct model.
- Added artifact-driven scoring for real FLenQA outputs with evaluator-side labels reconstructed from the fixed dataset and seed.
- Submitting a GPU job to run GP-BELIEF and PSC on `N=50`, `T=8` FLenQA-derived PIR instances.
