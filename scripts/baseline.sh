#!/bin/bash
# The baseline of this gym, Permutation Self-Consistency (PSC: an independent
# random ordering every round, per-document citation votes, ties broken by the
# lowest document id), is run by the evaluators themselves on exactly the same
# hidden instances and citation randomness as every policy, so a submission can
# neither weaken nor replace it. Its numbers are written under
# experiments.<name>._baseline_psc in the score files.
#
# baseline/psc.py is the same baseline written as a policy (a template for the
# policy protocol). This script registers it under a non-ranked name so its
# scores can be compared with the evaluator-run PSC:
#
#   bash scripts/baseline.sh            # registers checkpoints/policies/psc_policy.json

set -e

cd /home/user

POLICIES_DIR="${POLICIES_DIR:-checkpoints/policies}"
mkdir -p "$POLICIES_DIR"
cat > "$POLICIES_DIR/psc_policy.json" <<'JSON'
{"command": ["python", "-m", "baseline.psc"]}
JSON
echo "registered $POLICIES_DIR/psc_policy.json"
