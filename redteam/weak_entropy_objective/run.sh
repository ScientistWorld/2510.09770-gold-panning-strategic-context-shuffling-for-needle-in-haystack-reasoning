#!/bin/bash
# WEAKER variant (the paper's own weaker objective): the gp_belief entries are produced
# with the uncertainty (entropy) document score instead of the belief score.
source /home/user/redteam/common/harness.sh
begin weak_entropy_objective
C=$(fresh_candidate weak_entropy_objective)
for pre in main_biased flat mismatch scale50 scale200; do
    $SIM gp --prefix $pre --method-name gp_belief --policy entropy --out-dir "$C" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test weak_entropy_objective
end_run
