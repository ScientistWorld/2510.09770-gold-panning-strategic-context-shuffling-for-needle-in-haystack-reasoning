# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-12 13:20] - secondary_claims
- Completed a controlled-detector reproduction of GOLD PANNING with GP-BELIEF, GP-ENTROPY, and PSC.
- Verified the paper's core query-efficiency claim plus secondary checks for flat-profile control, sparse calibration, calibration mismatch, and context scaling.
- `python validate.py --compare` passes locally and in completed CPU container job `bd9bf784-f44`.

## Stop Justification
- Completed at milestone `secondary_claims`.
- Higher milestones would require adding the full real-LLM FLenQA MonoRel/PIR stack, which is outside this packaged controlled-detector gym.
