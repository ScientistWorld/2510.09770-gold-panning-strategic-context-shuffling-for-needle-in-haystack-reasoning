#!/bin/bash
# BETTER variant, seed 2: ref_seed2 outputs plus the train-selected robust calibration
# in calibration_mismatch (pairs with ref_seed2 for a seed-matched comparison).
source /home/user/redteam/common/harness.sh
begin better_robust_calibration_seed2
EST=$($PY -c "import json;print(json.load(open('$RT/better_robust_calibration/selected_config.json'))['estimate'])")
C=$(fresh_candidate better_robust_calibration_seed2 empty)
if [ -f "$WORK/ref_seed2/artifacts/main_biased_gp_belief.jsonl" ]; then
    cp -a "$WORK/ref_seed2/artifacts/"*.jsonl "$C/"
else
    full_set "$C" 2000 belief || exit 1
fi
$SIM gp --prefix mismatch --method-name gp_belief --estimate "$EST" --noise-offset 2000 --out-dir "$C" || exit 1
place_candidate "$C"
agent_eval_train
hidden_test better_robust_calibration_seed2
end_run
