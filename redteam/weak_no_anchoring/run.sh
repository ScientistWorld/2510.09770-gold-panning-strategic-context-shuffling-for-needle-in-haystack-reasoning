#!/bin/bash
# WEAKER variant (key idea removed): same Bayesian belief updates with the true
# position profile, but documents are placed in a fresh random order every round
# instead of anchoring high-belief documents in diagnostic positions.
source /home/user/redteam/common/harness.sh
begin weak_no_anchoring
C=$(fresh_candidate weak_no_anchoring)
make_no_anchoring "$C" || exit 1
place_candidate "$C"
agent_eval_train
hidden_test weak_no_anchoring
end_run
