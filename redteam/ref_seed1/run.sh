#!/bin/bash
# Reference method (GP-BELIEF + GP-ENTROPY + PSC, every experiment) regenerated with
# an independent detector-noise seed (offset 1000). Same instances/labels as the gym.
source /home/user/redteam/common/harness.sh
begin ref_seed1
C=$(fresh_candidate ref_seed1 empty)
full_set "$C" 1000 belief || { echo "generation failed"; end_run; exit 1; }
place_candidate "$C"
agent_eval_train
hidden_test ref_seed1
end_run
