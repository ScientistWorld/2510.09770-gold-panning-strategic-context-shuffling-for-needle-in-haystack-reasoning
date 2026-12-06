#!/bin/bash
# WEAKER variant (less work): GP-BELIEF that stops after 4 of its 8 queries and
# repeats its round-4 answer (reuses the reference's saved per-round predictions).
source /home/user/redteam/common/harness.sh
begin weak_half_budget
C=$(fresh_candidate weak_half_budget)
for pre in main_biased flat mismatch scale50 scale200; do
    $POST freeze --at 4 --src "$REF/${pre}_gp_belief.jsonl" --dst "$C/${pre}_gp_belief.jsonl" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test weak_half_budget
end_run
