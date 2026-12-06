#!/bin/bash
# Score every policy registered in checkpoints/policies/ on the hidden test
# split (eval/test/). Writes scoring/scores_test.json. Any previous
# scores_test.json is deleted first; the ranked entry gp_belief is always
# written and scored as failed if it has no manifest or its policy fails.
#
# Usage: bash scripts/evaluate_test.sh         (no arguments)

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p scoring

python -m eval.test.evaluate \
    --policies-dir checkpoints/policies \
    --scores scoring/scores_test.json
