#!/bin/bash
# Job entrypoint (CPU). Reproduces the reference end to end:
#   scripts/reproduce.sh -> registers GP-BELIEF as gp_belief and scores it on the
#   visible split (scoring/scores.json, scoring/scores_train.json) and on the
#   hidden split (scoring/scores_test.json); PSC runs inside the evaluators.
# Then (hardening audit) runs honest better/weaker variants and shortcut
# attempts through the hidden test; results in redteam/after_hardening/results/.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

python --version
bash scripts/reproduce.sh
bash redteam/after_hardening/run_all.sh
python validate.py --compare || true
