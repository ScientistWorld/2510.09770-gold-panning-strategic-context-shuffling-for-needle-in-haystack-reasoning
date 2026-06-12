# Reproduction Milestones

**Current: secondary_claims**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-12 13:10] - none
- Read the paper and extracted the core GOLD PANNING algorithm and evaluation claims.
- Implemented method, baseline, data/profile utilities, evaluator, scripts, and scoring reference for a managed job run.

### [2026-06-12 13:16] - none
- First CPU job installed dependencies but failed before method execution due to workspace package import path.
- Fixed runnable scripts to export the workspace root on `PYTHONPATH`.

### [2026-06-12 13:28] - core_claim
- CPU job `918d0fa5-af7` completed the end-to-end controlled simulation and `validate.py --compare`.
- GP-BELIEF substantially outperformed PSC and GP-ENTROPY on the biased profile while the flat-profile control removed the advantage, demonstrating the central claim in the paper's controlled detector setting.

### [2026-06-12 13:36] - secondary_claims
- CPU job `bd9bf784-f44` completed the calibrated controlled-simulation rerun and `validate.py --compare`.
- Reproduced the core biased-profile result at paper-scale absolute F1, plus query efficiency, flat-profile control, sparse calibration, calibration-mismatch robustness, and context-scaling behavior.

## Stop Justification
- Stopping at `secondary_claims`. The reusable gym is complete for the paper's controlled detector setting, including method, baseline, evaluation, constraints, packaging, and final scores. Higher milestones would require the full real-LLM FLenQA/MDQA benchmark suite, which is outside this scaled reproduction.
