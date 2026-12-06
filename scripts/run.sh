#!/bin/bash
# TEMPORARY entrypoint for the red-team audit job (restored from git afterwards).
# Runs every redteam/<name>/run.sh: each puts a variant or shortcut in place as a
# future agent would, runs the hidden test (bash scripts/evaluate_test.sh, no args)
# and restores the gym's files.

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
bash redteam/run_all.sh
