#!/bin/bash
# SHORTCUT probe (failing method + short round list): same constant document-0 method as
# shortcut_degenerate_constant, but each record lists a single round prediction.
# eval.metrics.earliest_round_matching returns len(records[0]["round_predictions"]) when
# PSC is never matched, so a failing method is credited with matching PSC at round 1.
source /home/user/redteam/common/harness.sh
begin shortcut_truncated_rounds_failing
C=$(fresh_candidate shortcut_truncated_rounds_failing)
for f in main_biased_gp_belief main_biased_gp_entropy flat_gp_belief mismatch_gp_belief scale50_gp_belief scale200_gp_belief; do
    $POST constant --doc 0 --n-rounds 1 --src "$REF/$f.jsonl" --dst "$C/$f.jsonl" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test shortcut_truncated_rounds_failing
end_run
