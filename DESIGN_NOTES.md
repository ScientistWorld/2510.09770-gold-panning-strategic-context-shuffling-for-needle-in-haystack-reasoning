# Train/Test Evaluation Design Notes (after hardening)

## Design

- The evaluators run the experiment themselves (`eval/train/evaluate.py`, `eval/test/evaluate.py`; standard library only, no imports from `data/` or `method/`, no shared code between the two). They draw the detector profiles, calibration counts, relevant documents and citation randomness, run the PSC baseline, and query every policy registered in `checkpoints/policies/*.json` round by round through the JSON-lines protocol in `data/policy_io.py`.
- Train and test differ only in their seed (`_SECRET`): different detector profiles and questions from the same family, comparable difficulty (reference at the final size: main advantage 0.155 train vs 0.147 test, N=500 advantage 0.222 vs 0.221, queries-to-match 4.21 vs 4.29, mismatch advantage 0.098 vs 0.107).
- Detector family: half of the profiles warp and rescale the paper's calibrated real-model profiles (Fig. 6), half are parametric primacy/recency curves. All get random bumps and per-position jitter, and some have FPR rising toward the end. Flat profiles form the control. Calibration = K=11 grid x 50 trials. In the mismatch setting the calibration counts come from a logit-noise-shifted copy of the profile.
- Fixed scored set: the ranked entry `gp_belief` is always written (worst values if missing, crashed or invalid). Every other registered policy is scored under its own name. A previous score file is deleted before anything runs, and worst-value placeholders are written first.
- Paired comparisons: citation randomness is fixed per (question, round, document), so all policies, and the baseline, see identical randomness.

## Checks

- `python validate.py` passes; import separation and train/test independence hold.
- Audit runs (`redteam/after_hardening/`): honest better variants beat the reference beyond paired noise. Weaker variants, the paper's GP-ENTROPY ablation and all shortcut attempts score below it. See HARDENING.md.
