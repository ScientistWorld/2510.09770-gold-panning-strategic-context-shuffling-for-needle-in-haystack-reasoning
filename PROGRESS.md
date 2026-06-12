# Progress

## What Works

- Read the paper and identified the core algorithm: GOLD PANNING with position diagnosticity, greedy assignment, citation observations, and Bayesian belief updates.
- Implemented a controlled simulation benchmark matching the paper's Section 4.5 setting: Top-1 needle retrieval with `N` documents, position-specific TPR/FPR detectors, GP-BELIEF, GP-ENTROPY, and PSC.
- Added reusable evaluation that reads saved JSONL artifacts and writes `scoring/scores.json` without importing from `method/`.

## Results

- `scoring/reference.json` contains the paper's reported/approximate targets for the main F1, query-efficiency, sparse-calibration, robustness, and scaling claims.
- Full reproduction results are pending the submitted CPU job because the login environment does not have `numpy`; `numpy` is declared in `environment/setup.sh` for the container.

## Remaining

- Run `scripts/run.sh` in the managed container to generate artifacts and `scoring/scores.json`.
- Inspect reproduced scores and, if needed, tune only the controlled detector profile or trial count while preserving the paper's algorithm and protocol.

## Issues

- A local smoke test failed because `numpy` is not installed on the login Python. I did not install packages manually; dependencies are handled through `environment/setup.sh`.
- Job `070ad35f-be0` built the container and installed `numpy`, then failed before running experiments because Python path execution from `baseline/psc.py` could not import the workspace `data` package. Fixed by exporting `PYTHONPATH=/home/user` in scripts and adding package markers.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The paper's main empirical tables use real LLMs on FLenQA-derived MonoRel and PIR MDQA instances. This first reproduction uses the paper's own controlled simulated detector setting from Section 4.5 instead of downloading/running 7B-32B LLMs. The algorithm itself is unchanged: the simulator supplies citation observations according to the paper's TPR/FPR observation model, and the method performs the same GOLD PANNING assignment and Bayesian update steps.
