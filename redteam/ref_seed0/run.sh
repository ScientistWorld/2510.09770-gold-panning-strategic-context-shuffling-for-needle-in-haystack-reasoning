#!/bin/bash
# Reference method (GP-BELIEF + GP-ENTROPY + PSC, every experiment) regenerated with
# detector-noise offset 0. Must reproduce scoring/scores_test.json exactly (runner check).
source /home/user/redteam/common/harness.sh
begin ref_seed0
C=$(fresh_candidate ref_seed0 empty)
full_set "$C" 0 belief || { echo "generation failed"; end_run; exit 1; }
place_candidate "$C"
agent_eval_train
hidden_test ref_seed0
end_run
