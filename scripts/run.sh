#!/bin/bash
# Score the visible train slice and held-out test slice against existing
# final-method artifacts. This job performs post-hoc evaluation only.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
export INCLUDE_REAL_SCORES=1

bash scripts/evaluate_train.sh checkpoints/sim_outputs checkpoints/real_outputs
bash scripts/evaluate_test.sh checkpoints/sim_outputs checkpoints/real_outputs
