#!/bin/bash
# End-to-end real-model scaled reproduction on FLenQA-derived PIR MDQA.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
REAL_ARTIFACTS_DIR="${1:-checkpoints/real_outputs}"
SIM_ARTIFACTS_DIR="${2:-checkpoints/sim_outputs}"

bash scripts/real_baseline.sh "$REAL_ARTIFACTS_DIR"
bash scripts/real_method.sh "$REAL_ARTIFACTS_DIR"
bash scripts/evaluate.sh "$SIM_ARTIFACTS_DIR" "$REAL_ARTIFACTS_DIR"

python -m eval.evaluate_outputs \
    --artifacts-dir "$SIM_ARTIFACTS_DIR" \
    --real-artifacts-dir "$REAL_ARTIFACTS_DIR" \
    --include-real \
    --scores scoring/real_qwen_diagnostic_scores.json
