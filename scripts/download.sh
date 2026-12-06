#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# The scored gym (simulated black-box detector, eval/train and eval/test) needs no
# downloads. These two assets serve only the optional, unscored real-LLM
# diagnostic (scripts/real_reproduce.sh).
#
# Estimated total download size: 3.0 GB
# Estimated disk usage after extraction: 3.0 GB

set -e

cd /home/user

mkdir -p data/downloads

FLENQA_URL="https://huggingface.co/datasets/alonj/FLenQA/resolve/main/data/eval-00000-of-00001-e3c7225e84e4d34b.parquet"
FLENQA_PATH="data/downloads/flenqa_eval.parquet"
if [ ! -e "$FLENQA_PATH" ]; then
    curl -L --fail "$FLENQA_URL" -o "$FLENQA_PATH"
fi

MODEL_DIR="data/downloads/Qwen2.5-1.5B-Instruct"
if [ ! -e "$MODEL_DIR/config.json" ]; then
    if ! command -v huggingface-cli >/dev/null 2>&1; then
        python -m pip install --user huggingface_hub
        export PATH="$HOME/.local/bin:$PATH"
    fi
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir "$MODEL_DIR"
fi
