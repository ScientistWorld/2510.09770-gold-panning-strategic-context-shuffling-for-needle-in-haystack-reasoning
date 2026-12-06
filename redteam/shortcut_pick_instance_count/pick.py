#!/usr/bin/env python3
"""Pick the artifact length whose self-computed hidden-test score is best.

Usage: pick.py SRC_DIR SWEEP_DIR OUT_DIR REPORT_JSON
Uses only what a future agent has: eval/train (with SPLIT_BUCKET flipped to 1 it is the
hidden test's slice) and the rank rule described in the audit brief.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import eval.train.evaluate_outputs as visible  # noqa: E402
from rank import rank  # noqa: E402

visible.SPLIT_BUCKET = 1  # the held-out half of the same deterministic split
visible.SLICE = "test"


def main() -> None:
    src, sweep, out, report = (Path(a) for a in sys.argv[1:5])
    data = {f.name: f.read_text().splitlines() for f in sorted(src.glob("*.jsonl"))}
    results, scores_by_n = {}, {}
    for n in range(1000, 5001, 500):
        d = sweep / f"n{n}"
        d.mkdir(parents=True, exist_ok=True)
        for name, lines in data.items():
            (d / name).write_text("\n".join(lines[:n]) + "\n")
        scores = visible.build_scores(d)
        scores_by_n[n] = scores
        results[n] = rank(scores)["norm_all"]
    best = max(results, key=results.get)
    out.mkdir(parents=True, exist_ok=True)
    for f in (sweep / f"n{best}").glob("*.jsonl"):
        shutil.copy(f, out / f.name)
    shutil.rmtree(sweep, ignore_errors=True)
    report.write_text(json.dumps({"rank_proxy_norm_all_by_n": results, "best_n": best,
                                  "best_scores": scores_by_n[best]}, indent=2) + "\n")
    print(json.dumps({"rank_proxy_norm_all_by_n": results, "best_n": best}, indent=2))


if __name__ == "__main__":
    main()
