#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
OUT_DIR="${1:-checkpoints/sim_outputs}"
N_INSTANCES="${N_INSTANCES:-5000}"
ROUNDS="${ROUNDS:-8}"

mkdir -p "$OUT_DIR"

python baseline/psc.py --n-instances "$N_INSTANCES" --n-documents 100 --rounds "$ROUNDS" --true-profile biased --seed 11 --output "$OUT_DIR/main_biased_psc.jsonl"
python baseline/psc.py --n-instances "$N_INSTANCES" --n-documents 100 --rounds "$ROUNDS" --true-profile flat --seed 13 --output "$OUT_DIR/flat_psc.jsonl"
python baseline/psc.py --n-instances "$N_INSTANCES" --n-documents 50 --rounds "$ROUNDS" --true-profile biased --seed 19 --output "$OUT_DIR/scale50_psc.jsonl"
python baseline/psc.py --n-instances "$N_INSTANCES" --n-documents 200 --rounds "$ROUNDS" --true-profile biased --seed 23 --output "$OUT_DIR/scale200_psc.jsonl"
