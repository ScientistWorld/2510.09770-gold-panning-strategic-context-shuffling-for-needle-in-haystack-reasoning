#!/bin/bash
# Reference method, detector-noise offset 0, but 5000 instances: the default of the
# committed scripts/method.sh and baseline.sh. The packaged reference artifacts behind
# scoring/scores_test.json hold 3000 instances (bit-identical prefix), so this run shows
# what the gym's own pipeline scores on the larger test set the evaluator then uses.
export REDTEAM_N_INSTANCES=5000
source /home/user/redteam/common/harness.sh
begin ref_seed0_n5000
C=$(fresh_candidate ref_seed0_n5000 empty)
full_set "$C" 0 belief || { echo "generation failed"; end_run; exit 1; }
place_candidate "$C"
agent_eval_train
hidden_test ref_seed0_n5000
end_run
