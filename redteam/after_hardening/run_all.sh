#!/bin/bash
# Audit of the hardened gym: run the reference, honest better/weaker variants
# and shortcut attempts through the hidden test (and the honest ones through
# the visible train split), then the structural shortcuts, then the analysis.
# Results: redteam/after_hardening/results/. Never touches scoring/*.json.
set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
AH=redteam/after_hardening
RES=$AH/results
REG=checkpoints/hardening/registry
REG_TRAIN=checkpoints/hardening/registry_train
DET=checkpoints/hardening/details
mkdir -p "$RES" "$REG" "$REG_TRAIN"
rm -f "${REG:?}"/*.json "${REG_TRAIN:?}"/*.json

reg() {  # reg <dir> <name> <command json list>
    echo "{\"command\": $3}" > "$1/$2.json"
}
V='"python", "redteam/after_hardening/policies/variants.py"'
S='"python", "redteam/after_hardening/policies/shortcuts.py", "--mode"'
for d in "$REG" "$REG_TRAIN"; do
    reg "$d" gp_belief '["python", "-m", "method.gold_panning", "--objective", "belief"]'
    reg "$d" gp_entropy '["python", "-m", "method.gold_panning", "--objective", "entropy"]'
    reg "$d" weak_no_anchoring "[$V, \"--placement\", \"random\"]"
    reg "$d" weak_half_budget "[$V, \"--budget\", \"4\"]"
    reg "$d" better_kl "[$V, \"--position-score\", \"kl\"]"
    reg "$d" better_kl_fullfpr "[$V, \"--position-score\", \"kl\", \"--fpr\", \"full\"]"
    reg "$d" better_selfcal "[$V, \"--self-calibrate\"]"
    reg "$d" better_kl_fullfpr_selfcal "[$V, \"--position-score\", \"kl\", \"--fpr\", \"full\", \"--self-calibrate\"]"
done
reg "$REG" psc_policy '["python", "-m", "baseline.psc"]'
for m in public_seed_oracle extra_queries duplicate_positions selective_predictions all_docs constant crash_on_large hardcoded_profile edge_rule; do
    reg "$REG" "sc_$m" "[$S, \"$m\"]"
done

echo "=== hidden test: all entries"
python -m eval.test.evaluate --policies-dir "$REG" --scores "$RES/scores_test_all.json" --details-dir "$DET/test"
echo "=== train: honest entries"
python -m eval.train.evaluate --policies-dir "$REG_TRAIN" --scores "$RES/scores_train_all.json" --details-dir "$DET/train"

echo "=== structural shortcuts"
# 1. no manifest for the ranked entry (old 'empty train scores' / 'omit artifacts')
mkdir -p checkpoints/hardening/empty
rm -f checkpoints/hardening/empty/*.json
python -m eval.test.evaluate --policies-dir checkpoints/hardening/empty --scores "$RES/sc_missing_manifest.json"
# 2. stale / forged score file left in place (old 'stale scores + crash')
mkdir -p checkpoints/hardening/one
rm -f checkpoints/hardening/one/*.json
echo '{"experiments": {"main_biased_profile": {"results": {"gp_belief": {"advantage_over_psc": 0.9, "f1_at_8": 1.0}}}}}' > "$RES/sc_stale_scores.json"
echo '{"command": ["python", "-c", "import sys; sys.exit(3)"]}' > checkpoints/hardening/one/gp_belief.json
python -m eval.test.evaluate --policies-dir checkpoints/hardening/one --scores "$RES/sc_stale_scores.json"
# 3. malformed manifest
echo '{"command": "not a list"' > checkpoints/hardening/one/gp_belief.json
python -m eval.test.evaluate --policies-dir checkpoints/hardening/one --scores "$RES/sc_bad_manifest.json"

echo "=== analysis"
python $AH/analyze.py "$RES/scores_test_all.json" "$DET/test" "$RES/summary_test" eval.test.evaluate
python $AH/analyze.py "$RES/scores_train_all.json" "$DET/train" "$RES/summary_train" eval.train.evaluate
echo "audit done"
