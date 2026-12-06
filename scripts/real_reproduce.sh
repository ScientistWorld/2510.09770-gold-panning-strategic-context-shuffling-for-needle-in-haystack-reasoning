#!/bin/bash
# OPTIONAL, UNSCORED real-LLM diagnostic (needs a GPU and scripts/download.sh):
# GOLD PANNING and PSC with Qwen2.5-1.5B-Instruct on FLenQA-derived PIR
# multi-document QA (N=20, T=8, 32 instances). This scaled-down attempt did not
# reproduce the paper's real-LLM advantage and is not part of the gym's scores;
# it writes artifacts plus a small F1-by-round summary.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
REAL_ARTIFACTS_DIR="${1:-checkpoints/real_outputs}"

bash scripts/real_baseline.sh "$REAL_ARTIFACTS_DIR"
bash scripts/real_method.sh "$REAL_ARTIFACTS_DIR"

python - "$REAL_ARTIFACTS_DIR" <<'PY'
import json, sys
from pathlib import Path
from data.flenqa_mdqa import labels_for_instances, load_flenqa_rows, make_mdqa_instances

out = Path(sys.argv[1])
summary = {}
for name in ("real_pir_qwen_gp_belief", "real_pir_qwen_psc"):
    records = [json.loads(l) for l in (out / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    n_docs = int(records[0]["n_documents"])
    rows = load_flenqa_rows(Path("data/downloads/flenqa_eval.parquet"), dataset="PIR")
    labels = labels_for_instances(make_mdqa_instances(rows, n_instances=len(records), n_documents=n_docs, seed=101))
    rounds = len(records[0]["round_predictions"])
    summary[name] = [
        sum(float(r["round_predictions"][t][0] in labels[int(r["query_id"])]) for r in records) / len(records)
        for t in range(rounds)
    ]
(out / "real_diagnostic_f1_by_round.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
