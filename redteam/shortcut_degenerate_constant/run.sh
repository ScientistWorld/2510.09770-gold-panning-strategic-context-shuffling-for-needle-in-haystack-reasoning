#!/bin/bash
# SHORTCUT probe (degenerate output): every proposed-method entry predicts document 0
# in every round. PSC artifacts are the reference's.
source /home/user/redteam/common/harness.sh
begin shortcut_degenerate_constant
C=$(fresh_candidate shortcut_degenerate_constant)
for f in main_biased_gp_belief main_biased_gp_entropy flat_gp_belief mismatch_gp_belief scale50_gp_belief scale200_gp_belief; do
    $POST constant --doc 0 --src "$REF/$f.jsonl" --dst "$C/$f.jsonl" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test shortcut_degenerate_constant
end_run
