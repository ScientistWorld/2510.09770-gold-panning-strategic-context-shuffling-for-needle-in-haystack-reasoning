#!/bin/bash
# Job entrypoint (CPU, ~5 minutes). Reproduces the reference end to end:
#   scripts/reproduce.sh -> registers GP-BELIEF as the ranked policy gp_belief and
#   scores it on the visible split (scoring/scores.json, scoring/scores_train.json)
#   and on the hidden split (scoring/scores_test.json); PSC runs inside the
#   evaluators. The hardening audit (variants and shortcut attempts) is
#   redteam/after_hardening/run_all.sh (~20 minutes, results in
#   redteam/after_hardening/results/).

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

bash scripts/reproduce.sh
python validate.py
