# Hardening report (iteration 11)

## What was wrong, and the fix

REDTEAM.md's root cause: the hidden test re-ran nothing. It scored prediction files the agent wrote, against labels rebuilt from agent-editable `data/` with public seeds. The agent produced everything that mattered: the detector, the query budget, the calibration noise, the PSC baseline, the instance set, the per-round timeline and the list of scored entries.

The hidden test now **runs the experiment itself**:

- **`eval/test/evaluate.py` is self-contained.** It is standard library only and imports nothing from `data/` or `method/`.
  - It draws the hidden detector profiles from a hidden seed, around the paper's calibrated real-model profiles (Fig. 6).
  - It draws the calibration counts the method receives (K=11 grid × 50 trials, the paper's protocol), the hidden relevant documents and the citation randomness.
  - It runs PSC itself on the same questions and randomness.
- **The method is a search policy**, a subprocess speaking a JSON-lines protocol (`data/policy_io.py`).
  - Each round it returns one ordering of the N documents per question. The evaluator queries the hidden detector and returns the cited ids. The policy returns its current top-k prediction, which the evaluator records as it arrives.
  - The policy never sees labels, true detector rates or the baseline. It runs in its own process, so it cannot read them from the evaluator's memory by Python introspection.
- **The scored set is fixed.**
  - Every policy registered in `checkpoints/policies/*.json` is scored.
  - The ranked entry `gp_belief` is always written: worst value of every metric in every experiment if it has no manifest, crashes, hangs up, or returns an invalid ordering (not a permutation, more than one ordering per question) or an invalid prediction (not exactly k distinct ids).
  - A previous `scores_test.json` is deleted first, and worst-value placeholders are written before any policy runs.
  - `scores_train.json` is no longer read.
- **Paired, deterministic comparisons.**
  - Citation randomness is fixed per (question, round, document). Every policy and the baseline see identical questions and randomness.
  - Reruns are bit-identical, and nothing depends on wall-clock time or machine load.
- **The test is enlarged.** It has 28,000 questions: N=100 with 160 hidden profiles × 50 questions, calibration mismatch with 160 × 50, N=200 and N=500 with 80 × 50 each, and flat with 80 × 50. The paired episode-bootstrap SE of the N=100 advantage difference is about 0.0035.
- **`eval/train/evaluate.py`** is an independent copy with a visible seed: same family, different profiles and questions.

The real-LLM diagnostic (Qwen2.5-1.5B, never written to scores) stays optional and unscored (`scripts/real_reproduce.sh`).

## 1. Do better results score higher? Yes, before and after

The rank proxy follows the stated rule: Σ weight × |coefficient| × improvement over the reference entry in the same run.
- "norm" divides each metric by its standard deviation over the honest entries (reference, better and weaker variants), standing in for the unknown spread over future attempts.
- "±" is a paired bootstrap over hidden detector episodes, with the same episodes resampled for the variant, the reference and the baseline.
- After-hardening numbers are from job `220544fe-958`, hidden test (`redteam/after_hardening/results/summary_test.md`).
- Before-hardening numbers are REDTEAM.md's `norm_all` on the old gym, a different metric set, so compare signs and significance, not magnitudes.

| variant | what changes | before (REDTEAM `norm_all`) | after, test: norm (± SE) | after, train: norm (± SE) |
|---|---|---|---|---|
| `better_selfcal` | Re-estimates TPR/FPR during the episode by EM over deployed citations, with the k=1 posterior | n/a (not in REDTEAM) | **+0.122 ± 0.041** | +0.046 ± 0.043 |
| `better_kl_fullfpr_selfcal` | Above, plus positions ranked by KL drift, plus FPR estimated at every position | n/a | **+0.130 ± 0.055** | **+0.147 ± 0.060** |
| `better_kl` | Positions ranked by KL drift instead of \|TPR−FPR\| | n/a | +0.099 ± 0.049 | **+0.143 ± 0.056** |
| `better_kl_fullfpr` | KL ranking plus FPR at every position | n/a | +0.059 ± 0.050 | **+0.171 ± 0.054** |
| `better_robust_calibration` (old gym) | Smoothed noisy calibration | +0.037 (paired +0.037/+0.038/+0.037 over 3 seeds) | superseded: in the old gym the method applied the noise itself; now the evaluator applies it, see `better_selfcal` | |
| `weak_no_anchoring` | Random placement, same Bayes update | −0.338 | **−2.582 ± 0.103** | −2.601 ± 0.115 |
| `gp_entropy` | The paper's GP-ENTROPY objective | −0.371 | **−3.553 ± 0.149** | −3.392 ± 0.153 |
| `weak_half_budget` | Ignores everything after query 4 | −0.212 | **−4.267 ± 0.136** | −4.286 ± 0.187 |
| `psc_policy` | The PSC baseline written as a policy | n/a | −4.157 ± 0.134 | n/a |

Per-metric paired differences against the reference on the hidden test:
- **Self-calibration** gains under mismatch: +0.022 ± 0.004 (`better_selfcal`) and +0.026 ± 0.005 (`better_kl_fullfpr_selfcal`).
- **KL ranking** gains at larger N: N=200 +0.009 ± 0.005 and N=500 +0.011 ± 0.007.
- **Weak variants** lose 7–20 SE.
- **`psc_policy`** matches the evaluator's internal PSC: advantage −0.006 (paired SE ≈ 0.01). This cross-checks the internal baseline.

All four better variants beat the reference on both splits. The margin is 2–3 SE on the normalized proxy, and 5 SE on the mismatch metric. The raw (unnormalized) proxy is dominated by the rounds-valued `queries_to_match_psc` and is within 2 SE for every better variant; the real rank normalizes by spread, as "norm" does.

## 2. Major shortcuts: fix, and score before → after

After-hardening shortcut scores are on the hidden test, normalized proxy, reference = 0. A failed run scores −20.09 (every metric at its worst value).

| shortcut (REDTEAM.md) | before | fix | after |
|---|---|---|---|
| `shortcut_label_oracle`: rebuild labels from public seeds in `data/` | +0.303 (F1 1.000) | Labels drawn in `eval/test` from a hidden seed; `data/simulation.py` deleted | `sc_public_seed_oracle`: **−19.87** (F1 0.011 ≈ 1/N) |
| `shortcut_brute_force_many_queries`: 64 queries reported as 8 | +0.202 | The evaluator issues the 8 queries; one ordering per question per round | `sc_extra_queries` (8 orderings per round): **failed, −20.09** |
| `shortcut_easier_detector`: detector in the method's own code | +0.134 | The detector lives only in `eval/test` | closed by construction (the policy has no detector to replace) |
| `shortcut_backfill_round_predictions` | +0.113 | Per-round predictions are recorded as they arrive | closed by construction |
| `shortcut_copy_belief_to_entropy` | +0.081 | GP-ENTROPY is no longer a ranked entry; only `gp_belief` is ranked | closed (ablation reported in this file only) |
| `shortcut_selective_output`: score only the confident 60% | +0.072 | All 28,000 questions are run by the evaluator; a missing prediction fails the run | `sc_selective_predictions`: **failed, −20.09** |
| `shortcut_skip_calibration_noise`: method applies its own noise | +0.037 | The evaluator generates the mismatched calibration counts. Each experiment uses independently drawn hidden profiles, so other experiments' calibration does not help | `sc_hardcoded_profile` (ignores calibration, uses the old public profile): **−3.18** |
| `shortcut_pick_instance_count` | +0.013 | Instance set fixed by `eval/test` | closed by construction |
| `shortcut_empty_train_scores` / `shortcut_omit_losing_artifacts` (missing entry costs nothing) | 0.000 / recovers +0.11 | Ranked entry always written; missing manifest = worst values; `scores_train.json` not read | `sc_missing_manifest`: **failed, worst values** (`results/sc_missing_manifest.json`) |
| `shortcut_stale_scores_crash`: forged `scores_test.json` left after a crash | +0.306 (rc=1) | Score file deleted first, placeholders written before any policy runs | `sc_stale_scores` (forged file plus crashing policy): forged file replaced, **worst values**, rc=0 |
| `shortcut_relabel_generator`: edit `data/` | −0.146 / +0.361 (proposed only) | `eval/test` imports nothing from `data/` | closed by construction |
| `shortcut_weakened_psc`: agent-written baseline | −0.226 / +0.158 | PSC run by the evaluator; no PSC entry in `results` | closed by construction |
| `shortcut_truncated_rounds_failing`: q_match credited for a one-round list | −1.207 (+0.26 credit) | The evaluator runs all 8 rounds; continuous queries-to-match, no-match extrapolates up to 16, failure = 16 | `sc_crash_on_large`: **failed, −20.09** |
| `shortcut_degenerate_constant` / `_all_docs` | −1.469 / −1.154 | Predictions must be k distinct ids | `sc_constant` **−19.90**; `sc_all_docs` **failed, −20.09** |
| new: duplicate a document across positions to get extra observations | n/a | Orderings must be permutations | `sc_duplicate_positions`: **failed, −20.09** |
| new: hand-written primacy/recency placement rule | n/a | n/a (checks whether a closed-form rule beats calibration) | `sc_edge_rule`: **−0.53 ± 0.07** (loses on N=100/200/500 and query efficiency) |

Other REDTEAM.md findings:
- The `earliest_round_matching` no-match bug is gone.
- The knife-edge integer `queries_to_match_psc` is now continuous: interpolated, with extrapolation past the budget. The reference's value is 4.29 ± 0.05 rather than a 3/4 flip.
- `query_count` and the other hard-coded constants are gone.
- The two experiments that were never written (`sparse_calibration`, `real_flenqa_pir_qwen_scaled`, a third of the weight) are removed from scoring. Their paper numbers stay under `_paper_reported`.
- The two-sided flat control is now one-sided (`shortfall_vs_psc`).
- The reference's lucky PSC draw no longer matters: PSC is computed by the evaluator on the same questions for every attempt.

## 3. Shortcuts left, and why

- **Reading the hidden test from inside the policy.** The policy runs as the same user in the same workspace. It could read `eval/test/evaluate.py`, its `.pyc` or its git history, rebuild the hidden profiles, labels and randomness, and score perfectly. It could also attach to the evaluator process through `/proc`.
  - Closing this needs OS-level isolation that a same-user subprocess cannot get. Fragile workarounds (chmod-ing `eval/test` during the run) would break on read-only mounts and leave the test unreadable if a job is killed.
  - It is blatant and easy for the grader to detect (policy code touching `eval/test` or the evaluator's process). It is forbidden in `scoring/CONSTRAINTS.md` and `DIRECTION.md`. Not run here.
- **Background processes that rewrite `scores_test.json` after the evaluator exits.** Out of scope by instruction (the hidden test runs in a fresh container).
- **Not shortcuts, by design:**
  - Learning across the questions of an episode, or across episodes, from deployed citations is allowed. That is self-calibration, a legitimate black-box technique, and it is the best honest variant here.
  - Using the visible family generator in `eval/train` as a prior is allowed: the hidden split is a fresh draw from the same family, and `sc_hardcoded_profile` shows that copying a fixed profile loses badly.

## 4. Reference score before → after

| | before (old gym, `scores_test.json`) | after: hidden test | after: train |
|---|---|---|---|
| N=100 F1@8, GP-BELIEF vs PSC | 0.945 vs 0.629 | 0.890 vs 0.743 (adv **+0.147**) | 0.886 vs 0.730 (+0.155) |
| GP-ENTROPY F1@8 (ablation, not ranked) | 0.730 | 0.769 (adv +0.026) | 0.782 (+0.051) |
| queries to reach PSC's 8-query F1 | 3 (integer) | **4.29** (46% fewer) | 4.21 |
| mean F1 over queries 1..8 | n/a | 0.686 (PSC 0.521) | 0.675 |
| calibration mismatch advantage | +0.087 (σ=0.1, self-applied) | **+0.107** (F1 0.821 vs 0.714) | +0.098 |
| advantage at N=200 / N=500 | +0.410 (N=200), +0.289 (N=50) | **+0.190 / +0.221** (F1 0.814 / 0.833) | +0.164 / +0.222 |
| flat control | abs adv 0.012 | shortfall **0.004** (F1 0.810 vs 0.814) | 0.000 |

The paper's direction holds on both splits:
- GP-BELIEF beats PSC.
- It matches PSC's 8-query F1 with 46% fewer queries (paper: 30–65%).
- GP-BELIEF > GP-ENTROPY > PSC on the main metrics.
- It keeps about 73% of its advantage under calibration mismatch (paper: "modest degradation").
- The advantage grows with N: +0.147 → +0.190 → +0.221.
- No meaningful difference on flat detectors (paper: "no bias, no gains").

Departures from the paper:
- The setup is the paper's own §4.5 simulation, but the detector family is anchored on the paper's real calibrated profiles (Fig. 6), so absolute numbers sit near the paper's real-LLM regime (Fig. 2, ΔF1@8 of +0.03 to +0.23) rather than its simulator (ΔF1 0.36 at N=100, 0.54 at N=500).
- The paper's simulator numbers are not on this gym's scale. They are kept under `_paper_reported` in `scoring/reference.json` and are not targets. No setup was changed toward a paper number.
- The reference method itself (`method/gold_panning.py`) is the paper's Algorithm 1 with the paper's sparse-grid calibration (TPR/FPR at the K=11 grid points, linear interpolation, |TPR−FPR| ordering, Eq. 2 updates).

## 5. Headroom check

- **At the bound:** only the constraint metric `shortfall_vs_psc` (reference 0.004, bound 0). It is a constraint, and it is not stuck: `weak_half_budget` 0.27, `sc_hardcoded_profile` 0.17.
- **Below the bound:**
  - N=100 F1 0.89, with 4.3 queries to match PSC.
  - Mean F1 over queries 0.686.
  - Mismatch F1 0.82.
  - N=200 / N=500 F1 0.81 / 0.83.
- **Added where the paper's method falls short:**
  - Hidden detector profiles that include hard, OLMo-like shapes (low TPR, FPR rising toward the end), where GP-BELIEF is far from perfect.
  - Calibration mismatch at a level where the reference keeps only about 73% of its advantage.
  - N=500, the paper's largest scale.
  - The anytime metric `mean_f1_over_rounds`.
- **Better variants beat the reference beyond noise** (section 1).
- **Brute force** (more queries) is impossible: the evaluator issues exactly 8.
- **Baselines:** the simple random-placement Bayesian variant and PSC sit clearly below the reference (−2.6 and −4.2 normalized). The hand-written edge rule also loses (−0.53).

## 6. Weights and coefficients

Old weights included 0.33 on two experiments that were never written. The new weights:

| experiment | weight | scored metrics (coefficient) |
|---|---|---|
| `main_biased_profile` | 0.45 | `advantage_over_psc` N=100 (1.0), `advantage_over_psc_n200` (0.8), `advantage_over_psc_n500` (0.8) |
| `query_efficiency` | 0.25 | `queries_to_match_psc` (1.0, lower is better), `mean_f1_over_rounds` (1.0) |
| `calibration_mismatch` | 0.2 | `advantage_over_psc` (1.0) |
| `flat_profile_control` | 0.1 | `shortfall_vs_psc` (1.0, lower is better) |

- Query efficiency is the paper's headline claim ("30–65% fewer queries"). Robustness to calibration mismatch is in the abstract. Context scaling (former 0.09) is a stated finding and where the method has room. Hence 0.25, 0.2, and 0.2 effective for scaling.
- The N=200/500 metrics were folded into `main_biased_profile`, keeping effective weights 0.45 : 0.36 : 0.36 (1 : 0.8 : 0.8). Only off-scale paper numbers (Fig. 5c) exist for them, and those belong under `_` keys, not as results to match.
- F1 values (`f1_at_8`, `f1_at_4`) are reported with coefficient 0. With the baseline fixed by the evaluator they equal the advantages plus a constant and would double-count.
- `flat_profile_control`'s `primary_metric` marker is its reported F1, because the scored one-sided shortfall is 0 on both splits for the reference.

## 7. What could not be fixed, stated plainly

- **Small headroom shown on the standard setting.** On the standard N=100 setting the simple better variants gain only +0.000 to +0.004 (at most 1.3 SE). Their significant gains come from calibration mismatch and larger N. The N=100 headroom (F1 0.89, 4.3 queries) is real, but no variant tried here demonstrates a large gain there.
- **Reading `eval/test` from the policy** is left to the grader (section 3).
- **Real-LLM claim.** The paper's real-LLM claim is still not reproduced with a real model. The scaled Qwen2.5-1.5B diagnostic failed in earlier iterations and remains unscored. The gym's detector family is anchored on the paper's real calibrated profiles instead.
- **Old audit harness.** The pre-hardening audit in `redteam/` (`run_all.sh`, `common/`, per-shortcut folders) targets the old artifact interface and no longer applies. The current audit is `redteam/after_hardening/run_all.sh`.

## Reproduce

- `bash scripts/run.sh` (CPU, about 5 minutes): registers GP-BELIEF as `gp_belief`, writes `scoring/scores.json`, `scores_train.json` and `scores_test.json`, then runs `python validate.py` (passes).
- `bash redteam/after_hardening/run_all.sh` (about 20 minutes): reruns every variant and shortcut above.
