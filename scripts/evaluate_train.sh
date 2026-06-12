#!/bin/bash
# Evaluate the visible train slice of saved artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh <artifacts_dir> <real_artifacts_dir>
#
# The script writes scoring/scores_train.json. It reads artifacts only and does
# not import or run method code.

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

python -m eval.train.evaluate_outputs \
    --artifacts-dir "$ARTIFACTS_DIR" \
    --real-artifacts-dir "$REAL_ARTIFACTS_DIR" \
    --scores scoring/scores_train.json \
    "${EXTRA_ARGS[@]}"
