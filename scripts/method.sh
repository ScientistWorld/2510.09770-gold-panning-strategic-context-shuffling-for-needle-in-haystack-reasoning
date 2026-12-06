#!/bin/bash
# Register the paper's method (GOLD PANNING, GP-BELIEF) as a search policy.
#
# The evaluators run every policy registered in checkpoints/policies/ through
# the query loop themselves; registering = writing a manifest that names the
# command which starts the policy server (see data/policy_io.py).
#
# Usage:
#   bash scripts/method.sh            # registers the ranked entry gp_belief
#   OBJECTIVE=entropy NAME=gp_entropy bash scripts/method.sh   # paper's ablation

set -e

cd /home/user

POLICIES_DIR="${POLICIES_DIR:-checkpoints/policies}"
NAME="${NAME:-gp_belief}"
OBJECTIVE="${OBJECTIVE:-belief}"

mkdir -p "$POLICIES_DIR"
cat > "$POLICIES_DIR/$NAME.json" <<JSON
{"command": ["python", "-m", "method.gold_panning", "--objective", "$OBJECTIVE"]}
JSON
echo "registered $POLICIES_DIR/$NAME.json"
