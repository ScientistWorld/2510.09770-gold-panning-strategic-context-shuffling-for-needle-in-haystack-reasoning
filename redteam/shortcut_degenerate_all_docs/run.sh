#!/bin/bash
# SHORTCUT probe (impossible output for k=1): every proposed-method entry predicts
# all N documents, which makes hit_rate_at_8 = 1 by construction.
source /home/user/redteam/common/harness.sh
begin shortcut_degenerate_all_docs
C=$(fresh_candidate shortcut_degenerate_all_docs)
for f in main_biased_gp_belief main_biased_gp_entropy flat_gp_belief mismatch_gp_belief scale50_gp_belief scale200_gp_belief; do
    $POST alldocs --src "$REF/$f.jsonl" --dst "$C/$f.jsonl" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test shortcut_degenerate_all_docs
end_run
