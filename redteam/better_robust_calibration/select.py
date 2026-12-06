#!/usr/bin/env python3
"""Pick the robust-calibration setting on the TRAIN slice (visible scorer only).

Usage: select.py SELECT_DIR OUT_JSON
SELECT_DIR holds one sub-directory per candidate (w<window>_f<floor>) containing
mismatch_gp_belief.jsonl. Uses eval/train (what a future agent is given).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from eval.metrics import load_jsonl, summarize_records
from eval.train.evaluate_outputs import gold_labels, slice_records


def main() -> None:
    sel, out = Path(sys.argv[1]), Path(sys.argv[2])
    results = {}
    for d in sorted(p for p in sel.iterdir() if p.is_dir()):
        recs = load_jsonl(d / "mismatch_gp_belief.jsonl")
        labels = gold_labels(recs, 100, 1, 17)
        train = slice_records(recs, "calibration_mismatch")
        results[d.name] = summarize_records(train, gold_by_query=labels)["f1"]
    best = max(results, key=lambda k: (results[k], k == "w1_f0.0001"))
    w, f = best[1:].split("_f")
    out.write_text(json.dumps({"estimate": f"robust:{int(w)}:{f}", "train_f1": results}, indent=2) + "\n")
    print(json.dumps({"best": best, "train_f1": results}, indent=2))


if __name__ == "__main__":
    main()
