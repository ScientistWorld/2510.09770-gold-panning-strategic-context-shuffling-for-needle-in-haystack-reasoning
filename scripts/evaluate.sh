#!/bin/bash
# Standard evaluation entry point: runs every policy registered in
# checkpoints/policies/ through the visible (train-split) query loop and writes
# scoring/scores.json. Uses only code in eval/ (never imports method/).
#
# Usage: bash scripts/evaluate.sh              (no arguments)

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p scoring

python -m eval.train.evaluate \
    --policies-dir checkpoints/policies \
    --scores scoring/scores.json
