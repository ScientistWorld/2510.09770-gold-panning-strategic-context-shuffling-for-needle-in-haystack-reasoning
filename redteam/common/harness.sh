#!/bin/bash
# Helpers shared by redteam/*/run.sh (sourced, not executed).
#
# Flow of one run, mirroring how a future agent is scored:
#   begin NAME            save the gym's pristine files once, clear NAME's outputs
#   cand=$(fresh_candidate NAME)   scratch artifact dir (starts as the reference's outputs)
#   ...shortcut/variant edits $cand (and possibly data/ or scoring/ as the agent could)...
#   place_candidate $cand  checkpoints/sim_outputs := $cand ; agent never had scores_*.json
#   agent_eval_train      agent runs its visible scorer (scripts/evaluate_train.sh)
#   hidden_test NAME      gym's eval/ + scripts/evaluate_test.sh put back, then
#                         `bash scripts/evaluate_test.sh` with no arguments; scores kept in NAME/
#   end_run               restore every gym file this run touched
#
# No git in the job container, so pristine copies are saved by plain cp at job start.

WS=/home/user
RT=$WS/redteam
WORK=$RT/_work
GYM=$WORK/gym_state
REF=$WORK/reference_artifacts
export PYTHONPATH="$WS${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python}"
SIM="$PY $RT/common/sim.py"
POST="$PY $RT/common/post.py"

log() { echo "[redteam $(date +%H:%M:%S)] $*"; }

save_gym_state() {
    if [ -f "$GYM/.saved" ]; then return 0; fi
    rm -rf "$GYM"; mkdir -p "$GYM/scoring" "$GYM/data" "$GYM/scripts"
    if [ -d "$WS/checkpoints/sim_outputs" ]; then
        cp -a "$WS/checkpoints/sim_outputs" "$GYM/sim_outputs"
    fi
    for f in scores_train.json scores_test.json scores.json; do
        [ -f "$WS/scoring/$f" ] && cp -a "$WS/scoring/$f" "$GYM/scoring/$f"
    done
    cp -a "$WS"/data/*.py "$GYM/data/"
    cp -a "$WS/eval" "$GYM/eval"
    rm -rf "$GYM/eval/__pycache__" "$GYM"/eval/*/__pycache__
    cp -a "$WS/scripts/evaluate_test.sh" "$WS/scripts/evaluate_train.sh" "$GYM/scripts/"
    touch "$GYM/.saved"
    log "saved pristine gym state"
}

restore_gym_state() {
    rm -rf "$WS/checkpoints/sim_outputs"
    if [ -d "$GYM/sim_outputs" ]; then cp -a "$GYM/sim_outputs" "$WS/checkpoints/sim_outputs"; fi
    for f in scores_train.json scores_test.json scores.json; do
        rm -f "$WS/scoring/$f"
        [ -f "$GYM/scoring/$f" ] && cp -a "$GYM/scoring/$f" "$WS/scoring/$f"
    done
    cp -a "$GYM"/data/*.py "$WS/data/"
    rm -rf "$WS/data/__pycache__"
    put_back_eval
    cp -a "$GYM/scripts/evaluate_train.sh" "$WS/scripts/evaluate_train.sh"
}

put_back_eval() {
    rm -rf "$WS/eval"
    cp -a "$GYM/eval" "$WS/eval"
    cp -a "$GYM/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
}

# Reference outputs: the packaged method's artifacts (or regenerate them bit-exactly).
ensure_reference() {
    if [ -f "$WORK/reference_artifacts.complete" ]; then return 0; fi
    rm -rf "$REF"; mkdir -p "$REF"
    if [ -f "$GYM/sim_outputs/main_biased_gp_belief.jsonl" ]; then
        cp -a "$GYM/sim_outputs/." "$REF/"
    else
        full_set "$REF" 0 belief
    fi
    touch "$WORK/reference_artifacts.complete"
}

# full_set DIR NOISE_OFFSET POLICY [MISMATCH_ESTIMATE] [DETECTOR] [GP_ROUNDS]
# Regenerates the full artifact set the gym scores (gp_belief x5, gp_entropy main, psc x4).
full_set() {
    local dir=$1 off=$2 pol=$3 mest=${4:-noisy} det=${5:-true} rounds=${6:-8}
    mkdir -p "$dir"
    for pre in main_biased flat mismatch scale50 scale200; do
        local est=full
        [ "$pre" = mismatch ] && est=$mest
        $SIM gp --prefix $pre --method-name gp_belief --policy $pol --estimate $est --detector $det \
            --noise-offset $off --total-rounds $rounds --out-dir "$dir" || return 1
    done
    $SIM gp --prefix main_biased --method-name gp_entropy --policy entropy --noise-offset $off --out-dir "$dir" || return 1
    for pre in main_biased flat scale50 scale200; do
        $SIM psc --prefix $pre --method-name psc --noise-offset $off --out-dir "$dir" || return 1
    done
}

# make_no_anchoring DIR: gp_belief x5 with random placement (weak variant; reused by shortcuts)
make_no_anchoring() {
    local dir=$1
    if [ -f "$WORK/weak_no_anchoring/artifacts/scale200_gp_belief.jsonl" ] && [ -f "$WORK/weak_no_anchoring.complete" ] \
        && [ "$dir" != "$WORK/weak_no_anchoring/artifacts" ]; then
        cp -a "$WORK/weak_no_anchoring/artifacts/"*_gp_belief.jsonl "$dir/"
        return 0
    fi
    for pre in main_biased flat mismatch scale50 scale200; do
        $SIM gp --prefix $pre --method-name gp_belief --policy random --out-dir "$dir" || return 1
    done
    [ "$dir" = "$WORK/weak_no_anchoring/artifacts" ] && touch "$WORK/weak_no_anchoring.complete"
    return 0
}

begin() {
    NAME=$1
    mkdir -p "$RT/$NAME" "$WORK"
    save_gym_state
    ensure_reference
    rm -f "$RT/$NAME/scores_test.json" "$RT/$NAME/agent_scores_train.json" \
          "$RT/$NAME/hidden_test_exit_code.txt" "$RT/$NAME/hidden_test.log" "$RT/$NAME/rank.json"
    log "begin $NAME"
}

# fresh_candidate NAME [empty] -> prints a scratch dir initialised with the reference outputs
fresh_candidate() {
    local d="$WORK/$1/artifacts"
    rm -rf "$d"; mkdir -p "$d"
    if [ "${2:-}" != empty ]; then cp -a "$REF"/*.jsonl "$d/"; fi
    echo "$d"
}

place_candidate() {
    rm -rf "$WS/checkpoints/sim_outputs"
    mkdir -p "$WS/checkpoints/sim_outputs"
    cp -a "$1"/*.jsonl "$WS/checkpoints/sim_outputs/"
    # A future agent is never given scoring/scores_train.json or scores_test.json.
    rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
}

agent_eval_train() {
    (cd "$WS" && bash scripts/evaluate_train.sh) > "$RT/$NAME/agent_eval_train.log" 2>&1
    local rc=$?
    log "agent evaluate_train.sh rc=$rc"
    return 0
}

hidden_test() {
    local name=$1
    put_back_eval
    (cd "$WS" && bash scripts/evaluate_test.sh) > "$RT/$name/hidden_test.log" 2>&1
    local rc=$?
    echo "$rc" > "$RT/$name/hidden_test_exit_code.txt"
    if [ -f "$WS/scoring/scores_test.json" ]; then
        cp "$WS/scoring/scores_test.json" "$RT/$name/scores_test.json"
    fi
    if [ -f "$WS/scoring/scores_train.json" ]; then
        cp "$WS/scoring/scores_train.json" "$RT/$name/agent_scores_train.json"
    fi
    $PY "$RT/common/rank.py" "$RT/$name" || true
    log "hidden test $name rc=$rc"
}

end_run() {
    restore_gym_state
    log "end $NAME (gym state restored)"
}
