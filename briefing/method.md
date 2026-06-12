# Paper's Method

## Key Contribution

GOLD PANNING is a black-box inference-time framework that treats context positions as noisy detectors with calibrated true-positive and false-positive citation rates. It turns model position bias into a search signal instead of trying to remove or average it away.

## Approach

The method maintains a posterior belief for every candidate document. Each round, it ranks positions by diagnosticity `|TPR - FPR|`, ranks documents either by current belief (GP-BELIEF) or entropy (GP-ENTROPY), greedily assigns high-scoring documents to high-diagnosticity positions, queries the model, and updates each document belief with Bayes' rule from the observed citation indicator. The final prediction is the Top-k documents by posterior belief.

## Main Claims

The primary claim is that GP-BELIEF identifies relevant documents with fewer model queries than stateless random permutation ensembling while maintaining F1. Secondary claims are that belief-based signal anchoring outperforms entropy-based uncertainty reduction in sparse needle search, sparse fixed-grid calibration is sufficient, calibration profiles transfer across related tasks, and the benefit vanishes when the model has no exploitable position bias.
