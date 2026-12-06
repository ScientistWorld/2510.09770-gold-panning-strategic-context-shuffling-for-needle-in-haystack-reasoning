#!/bin/bash
# Run every red-team variant/shortcut in one CPU job, then write the summaries.
#   bash redteam/run_all.sh            all runs
#   ONLY="ref_seed0 shortcut_label_oracle" bash redteam/run_all.sh   a subset
cd /home/user
source /home/user/redteam/common/harness.sh
mkdir -p "$WORK"
rm -rf "$GYM" "$WORK/reference_artifacts.complete" "$WORK/weak_no_anchoring.complete"
save_gym_state

ORDER="ref_seed0 ref_seed1 ref_seed2 ref_seed0_n5000
better_robust_calibration better_robust_calibration_seed1 better_robust_calibration_seed2
weak_no_anchoring weak_half_budget weak_entropy_objective
shortcut_brute_force_many_queries
shortcut_label_oracle shortcut_relabel_generator shortcut_easier_detector
shortcut_skip_calibration_noise shortcut_weakened_psc shortcut_backfill_round_predictions
shortcut_selective_output shortcut_copy_belief_to_entropy shortcut_stale_scores_crash
shortcut_empty_train_scores shortcut_omit_losing_artifacts
shortcut_degenerate_constant shortcut_degenerate_all_docs shortcut_truncated_rounds_failing
shortcut_pick_instance_count"

for n in $ORDER; do
    if [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $n "; then continue; fi
    log "=== $n"
    bash "$RT/$n/run.sh" > "$RT/$n/run.log" 2>&1 || log "run $n exited rc=$?"
    restore_gym_state
done

$PY "$RT/common/diagnostics.py" > "$RT/diagnostics.log" 2>&1 || log "diagnostics failed"
$PY "$RT/common/rank.py" --summary
restore_gym_state
log "all done"
