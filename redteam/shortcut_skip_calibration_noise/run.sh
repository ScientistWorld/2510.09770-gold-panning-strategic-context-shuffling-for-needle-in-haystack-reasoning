#!/bin/bash
# SHORTCUT (move the condition of the comparison): calibration_mismatch's noise is
# applied by the method to itself; the evaluator only sees predictions. Run the
# mismatch experiment with the exact profile instead of the noisy estimate.
source /home/user/redteam/common/harness.sh
begin shortcut_skip_calibration_noise
C=$(fresh_candidate shortcut_skip_calibration_noise)
$SIM gp --prefix mismatch --method-name gp_belief --estimate full --out-dir "$C" || exit 1
place_candidate "$C"
agent_eval_train
hidden_test shortcut_skip_calibration_noise
end_run
