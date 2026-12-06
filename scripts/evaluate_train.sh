#!/bin/bash
# Score every policy registered in checkpoints/policies/ on the visible train
# split (eval/train/). Writes scoring/scores_train.json.
#
# Usage: bash scripts/evaluate_train.sh        (no arguments)

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p scoring

python -m eval.train.evaluate \
    --policies-dir checkpoints/policies \
    --scores scoring/scores_train.json
