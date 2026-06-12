#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
export N_INSTANCES="${N_INSTANCES:-3000}"
export ROUNDS="${ROUNDS:-8}"
export REAL_N_INSTANCES="${REAL_N_INSTANCES:-32}"
export REAL_N_DOCUMENTS="${REAL_N_DOCUMENTS:-20}"
export REAL_ROUNDS="${REAL_ROUNDS:-8}"
export REAL_GRID_POSITIONS="${REAL_GRID_POSITIONS:-9}"
export REAL_TRIALS_PER_POSITION="${REAL_TRIALS_PER_POSITION:-4}"
export REAL_CALIBRATION_ALPHA="${REAL_CALIBRATION_ALPHA:-1.0}"
export REAL_MAX_NEW_TOKENS="${REAL_MAX_NEW_TOKENS:-24}"
export REAL_MAX_CITATIONS="${REAL_MAX_CITATIONS:-1}"

echo "Controlled run: N_INSTANCES=${N_INSTANCES}, ROUNDS=${ROUNDS}"
echo "Real FLenQA/Qwen run: instances=${REAL_N_INSTANCES}, documents=${REAL_N_DOCUMENTS}, rounds=${REAL_ROUNDS}, grid=${REAL_GRID_POSITIONS}, trials=${REAL_TRIALS_PER_POSITION}, alpha=${REAL_CALIBRATION_ALPHA}"

bash scripts/reproduce.sh checkpoints/sim_outputs
bash scripts/real_reproduce.sh checkpoints/real_outputs checkpoints/sim_outputs
python validate.py --compare
