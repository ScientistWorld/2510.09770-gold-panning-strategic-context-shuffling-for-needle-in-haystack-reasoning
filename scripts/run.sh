#!/bin/bash
# Fresh controlled GOLD PANNING reproduction job.
#
# This entrypoint regenerates the controlled simulator artifacts, refreshes the
# official scores.json, then writes the visible train and held-out test slices.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

bash scripts/reproduce.sh checkpoints/sim_outputs
bash scripts/evaluate_train.sh checkpoints/sim_outputs checkpoints/real_outputs
bash scripts/evaluate_test.sh checkpoints/sim_outputs checkpoints/real_outputs
python validate.py --compare
