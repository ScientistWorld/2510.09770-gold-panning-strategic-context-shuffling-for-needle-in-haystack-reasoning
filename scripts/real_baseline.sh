#!/bin/bash
# Run the PSC baseline with the same local model and FLenQA-derived PIR MDQA.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
OUT_DIR="${1:-checkpoints/real_outputs}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
FLENQA_PATH="${FLENQA_PATH:-data/downloads/flenqa_eval.parquet}"
REAL_N_INSTANCES="${REAL_N_INSTANCES:-32}"
REAL_N_DOCUMENTS="${REAL_N_DOCUMENTS:-20}"
REAL_ROUNDS="${REAL_ROUNDS:-8}"
REAL_MAX_NEW_TOKENS="${REAL_MAX_NEW_TOKENS:-24}"
REAL_MAX_CITATIONS="${REAL_MAX_CITATIONS:-1}"
REAL_SEED="${REAL_SEED:-101}"

mkdir -p "$OUT_DIR"

python baseline/llm_psc.py \
    --model-path "$MODEL_PATH" \
    --flenqa-path "$FLENQA_PATH" \
    --dataset PIR \
    --n-instances "$REAL_N_INSTANCES" \
    --n-documents "$REAL_N_DOCUMENTS" \
    --rounds "$REAL_ROUNDS" \
    --max-new-tokens "$REAL_MAX_NEW_TOKENS" \
    --max-citations "$REAL_MAX_CITATIONS" \
    --seed "$REAL_SEED" \
    --output "$OUT_DIR/real_pir_qwen_psc.jsonl"
