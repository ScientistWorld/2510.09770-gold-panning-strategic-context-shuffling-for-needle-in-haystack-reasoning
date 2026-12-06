# Paper's Method

## Key Contribution

GOLD PANNING is a black-box inference-time framework that treats context positions as noisy detectors with calibrated true-positive and false-positive citation rates. It turns model position bias into a search signal instead of trying to remove or average it away.

## Approach

Calibration (once per model): the relevant-document citation rate TPR_j and the irrelevant-document citation rate FPR_j are measured at a sparse grid of K=11 positions (50 trials each) and linearly interpolated to all N positions. Positions are ranked by diagnosticity `|TPR_j - FPR_j|`.

Search (per question): every document starts with belief 0.5. Each round the documents are ranked either by current belief (GP-BELIEF, "signal anchoring") or by belief entropy (GP-ENTROPY), the ranked documents are zipped with the ranked positions, the model is queried with that arrangement, and every document's belief is updated with Bayes' rule given whether it was cited at its position (Eq. 2). The prediction after each round is the top-k documents by belief.

In this workspace the method is `method/gold_panning.py` (pure Python, served through `data/policy_io.py`); `bash scripts/method.sh` registers GP-BELIEF as the ranked policy `gp_belief`, and `OBJECTIVE=entropy NAME=gp_entropy bash scripts/method.sh` registers the GP-ENTROPY ablation. `method/llm_gold_panning.py` is the same algorithm wired to a local LLM for the optional, unscored real-model diagnostic.

## Main Claims

The primary claim is that GP-BELIEF identifies relevant documents with 30-65% fewer model queries than stateless random permutation ensembling while maintaining F1. Secondary claims: belief-based signal anchoring outperforms entropy-based uncertainty reduction in sparse needle search; sparse fixed-grid calibration is sufficient; the advantage survives calibration mismatch (cross-task calibration, injected calibration noise); the advantage grows with the number of documents; and it vanishes when the model has no exploitable position bias.
