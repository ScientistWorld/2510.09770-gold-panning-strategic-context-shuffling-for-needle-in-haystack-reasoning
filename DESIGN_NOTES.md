# Train/Test Evaluation Design Notes

## Checks

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They call `eval/train/` and `eval/test/` respectively, write `scoring/scores_train.json` and `scoring/scores_test.json`, and pass `bash -n`.
- Checked for train/test cross-imports, hardcoded `METHOD_NAME` defaults, and paper-agreement metric names. No cross-imports or method-name defaults were found.
- Confirmed the split evaluates saved JSONL artifacts rather than importing or running `method/`.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.

## Changes

- Fixed the main design weakness: `eval/train/evaluate_outputs.py` and `eval/test/evaluate_outputs.py` no longer score only fixed canonical filenames. They now discover compatible artifacts from disk for the visible and held-out slices:
  - `main_biased_<method>.jsonl`
  - `flat_<method>.jsonl`
  - `mismatch_<method>.jsonl`
  - `scale50_<method>.jsonl`
  - `scale200_<method>.jsonl`
- Kept the canonical paper-method outputs supported, while allowing future improve-mode variants to appear in train/test scores instead of being silently ignored.
- Preserved baseline-relative constraints by requiring PSC artifacts for experiments that compute advantage or query-reduction metrics.
- Kept `eval/test/` restricted to the same experiment/method entries found in `scoring/scores_train.json` when that file exists, so train/test gaps reflect slice generalization rather than method-enumeration drift.
- Added the required `description` field to every nonzero metric entry in `scoring/reference.json`.
- Removed wording in `reference.json` that could be mistaken for paper-agreement scoring. Metrics now describe retrieval quality, query efficiency, calibration accuracy, and baseline-relative constraints directly.

## Runtime Concerns for Next Iteration

- I did not run the Python evaluators or generate train/test score files in this design pass. The runner should verify that dynamic method discovery produces the same canonical methods as before plus any extra submitted artifacts.
- `query_efficiency` now scores every discovered `main_biased_<method>.jsonl`, including `gp_entropy` if present. This is intentional anti-shortcut coverage, but the runner should confirm the downstream scorer tolerates methods that are not listed under `results` in `scoring/reference.json`.
- The split is a deterministic 50/50 query partition plus metric triangulation. If the number of generated instances is reduced in a future run, the runner should check that each slice remains nonempty and not saturated.
- Optional real FLenQA scoring still uses the canonical real artifact filenames only. That diagnostic is gated by `INCLUDE_REAL_SCORES` and remains secondary to the core simulated train/test split.
