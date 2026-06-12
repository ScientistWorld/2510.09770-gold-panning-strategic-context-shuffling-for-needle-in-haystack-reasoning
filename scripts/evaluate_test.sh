#!/bin/bash
# Evaluate the held-out test slice of saved artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_test.sh <artifacts_dir> <real_artifacts_dir>
#
# The script writes scoring/scores_test.json via eval/test/. When
# scoring/scores_train.json exists, the test evaluator scores the same
# experiment/method entries that appeared in the train slice.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p scoring

ARTIFACTS_DIR="${1:-checkpoints/sim_outputs}"
REAL_ARTIFACTS_DIR="${2:-checkpoints/real_outputs}"
EXTRA_ARGS=()
if [ "${INCLUDE_REAL_SCORES:-0}" = "1" ]; then
    EXTRA_ARGS+=(--include-real)
fi

python -m eval.test.evaluate_outputs \
    --artifacts-dir "$ARTIFACTS_DIR" \
    --real-artifacts-dir "$REAL_ARTIFACTS_DIR" \
    --scores scoring/scores_test.json \
    --match-train-scores scoring/scores_train.json \
    "${EXTRA_ARGS[@]}"
