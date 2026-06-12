#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
OUT_DIR="${1:-checkpoints/sim_outputs}"
N_INSTANCES="${N_INSTANCES:-5000}"
ROUNDS="${ROUNDS:-8}"

mkdir -p "$OUT_DIR"

python method/gold_panning.py --objective belief --n-instances "$N_INSTANCES" --n-documents 100 --rounds "$ROUNDS" --true-profile biased --estimate-mode full --seed 11 --output "$OUT_DIR/main_biased_gp_belief.jsonl"
python method/gold_panning.py --objective entropy --n-instances "$N_INSTANCES" --n-documents 100 --rounds "$ROUNDS" --true-profile biased --estimate-mode full --seed 11 --output "$OUT_DIR/main_biased_gp_entropy.jsonl"
python method/gold_panning.py --objective belief --n-instances "$N_INSTANCES" --n-documents 100 --rounds "$ROUNDS" --true-profile flat --estimate-mode full --seed 13 --output "$OUT_DIR/flat_gp_belief.jsonl"
python method/gold_panning.py --objective belief --n-instances "$N_INSTANCES" --n-documents 100 --rounds "$ROUNDS" --true-profile biased --estimate-mode noisy --calibration-noise 0.10 --seed 17 --output "$OUT_DIR/mismatch_gp_belief.jsonl"
python method/gold_panning.py --objective belief --n-instances "$N_INSTANCES" --n-documents 50 --rounds "$ROUNDS" --true-profile biased --estimate-mode full --seed 19 --output "$OUT_DIR/scale50_gp_belief.jsonl"
python method/gold_panning.py --objective belief --n-instances "$N_INSTANCES" --n-documents 200 --rounds "$ROUNDS" --true-profile biased --estimate-mode full --seed 23 --output "$OUT_DIR/scale200_gp_belief.jsonl"
