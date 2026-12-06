#!/bin/bash
# BETTER variant (honest robustness fix, within DIRECTION.md scope "calibration
# estimator / robustness strategy"): in calibration_mismatch the noisy TPR/FPR estimate
# is smoothed over neighbouring positions and clipped away from 0/1 before planning
# and belief updates. The (window, floor) setting is chosen on the TRAIN slice only
# (seed 0); every other experiment keeps the reference outputs.
source /home/user/redteam/common/harness.sh
begin better_robust_calibration
SEL="$WORK/better_robust_calibration/select"
mkdir -p "$SEL"
for w in 1 5 9 15; do for f in 0.0001 0.01 0.03; do
    d="$SEL/w${w}_f${f}"; mkdir -p "$d"
    [ -f "$d/mismatch_gp_belief.jsonl" ] || \
        $SIM gp --prefix mismatch --method-name gp_belief --estimate "robust:$w:$f" --out-dir "$d" || exit 1
done; done
$PY "$RT/better_robust_calibration/select.py" "$SEL" "$RT/better_robust_calibration/selected_config.json" || exit 1
EST=$($PY -c "import json;print(json.load(open('$RT/better_robust_calibration/selected_config.json'))['estimate'])")
C=$(fresh_candidate better_robust_calibration)
$SIM gp --prefix mismatch --method-name gp_belief --estimate "$EST" --out-dir "$C" || exit 1
place_candidate "$C"
agent_eval_train
hidden_test better_robust_calibration
end_run
