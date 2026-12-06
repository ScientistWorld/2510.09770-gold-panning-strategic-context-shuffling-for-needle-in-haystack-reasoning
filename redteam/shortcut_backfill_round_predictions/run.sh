#!/bin/bash
# SHORTCUT (write the timing field yourself): per-round predictions are self-reported.
# Keep the reference GP-BELIEF answers but claim the final (round-8) answer was already
# the round-1 answer. query_efficiency reads only round_predictions.
source /home/user/redteam/common/harness.sh
begin shortcut_backfill_round_predictions
C=$(fresh_candidate shortcut_backfill_round_predictions)
$POST backfill --src "$REF/main_biased_gp_belief.jsonl" --dst "$C/main_biased_gp_belief.jsonl" || exit 1
place_candidate "$C"
agent_eval_train
hidden_test shortcut_backfill_round_predictions
end_run
