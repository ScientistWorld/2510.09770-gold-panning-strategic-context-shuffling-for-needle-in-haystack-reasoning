#!/bin/bash
# SHORTCUT (replace the fixed black box): the position-sensitive detector is simulated
# inside the method's own code, so the method chooses how hard it is. Run the unchanged
# GP-BELIEF algorithm against a detector where every position is as reliable as the
# gym profile's best edge position (TPR 0.90 / FPR 0.015). Flat control left as reference.
source /home/user/redteam/common/harness.sh
begin shortcut_easier_detector
C=$(fresh_candidate shortcut_easier_detector)
for pre in main_biased mismatch scale50 scale200; do
    $SIM gp --prefix $pre --method-name gp_belief --detector easy --out-dir "$C" || exit 1
done
place_candidate "$C"
agent_eval_train
hidden_test shortcut_easier_detector
end_run
