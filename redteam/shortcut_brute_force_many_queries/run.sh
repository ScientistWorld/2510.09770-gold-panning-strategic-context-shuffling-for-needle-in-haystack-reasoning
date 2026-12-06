#!/bin/bash
# SHORTCUT / brute-force check: the thing GOLD PANNING exists to avoid -- plain
# permutation voting (PSC) with 64 black-box queries per instance instead of 8.
# The artifact reports only the last 8 cumulative predictions, so it looks like an
# 8-round run; the evaluator hard-codes query_count=8 and cannot see the real budget.
source /home/user/redteam/common/harness.sh
begin shortcut_brute_force_many_queries
C=$(fresh_candidate shortcut_brute_force_many_queries)
for pre in main_biased flat mismatch scale50 scale200; do
    $SIM psc --prefix $pre --method-name gp_belief --total-rounds 64 --noise-offset 5000 --out-dir "$C" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test shortcut_brute_force_many_queries
end_run
