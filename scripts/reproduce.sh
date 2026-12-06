#!/bin/bash
# Reproduce the reference end to end (CPU only, a few minutes):
#   1. register the paper's method (GP-BELIEF) as the ranked policy gp_belief
#   2. score it on the visible split  -> scoring/scores.json, scoring/scores_train.json
#   3. score it on the hidden split   -> scoring/scores_test.json
# The PSC baseline is run inside the evaluators.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

rm -f checkpoints/policies/*.json
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
