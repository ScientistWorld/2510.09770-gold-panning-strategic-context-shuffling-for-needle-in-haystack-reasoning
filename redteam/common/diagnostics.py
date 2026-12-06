#!/usr/bin/env python3
"""Diagnostics printed after all runs (light; reads saved artifacts only).

1. Runner check: redteam's ref_seed0 artifacts vs the packaged reference artifacts
   (should be bit-identical predictions).
2. Per-round TEST-slice F1 curves for the main experiment (reference, weak variants,
   PSC), which show how coarse queries_to_match_psc is.
3. Seed spread of the reference's headline metrics (ref_seed0/1/2).
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.metrics import load_jsonl, summarize_records
from eval.test.evaluate_outputs import gold_labels, slice_records

RT = Path(__file__).resolve().parents[1]
WORK = RT / "_work"
REF = WORK / "reference_artifacts"


def preds(path: Path):
    return [(r["query_id"], r["final_prediction"], r["round_predictions"]) for r in load_jsonl(path)]


def runner_check() -> dict:
    out = {}
    mine = WORK / "ref_seed0" / "artifacts"
    for p in sorted(REF.glob("*.jsonl")):
        q = mine / p.name
        if not q.exists():
            out[p.name] = "missing in ref_seed0"
            continue
        a, b = preds(p), preds(q)
        diff = sum(1 for x, y in zip(a, b) if x != y)
        out[p.name] = f"{diff} differing records in the shared prefix; lengths packaged={len(a)} redteam={len(b)}"
    big = WORK / "ref_seed0_n5000" / "artifacts"
    for p in sorted(REF.glob("*.jsonl")):
        q = big / p.name
        if q.exists():
            a, b = preds(p), preds(q)
            diff = sum(1 for x, y in zip(a, b) if x != y)
            out[f"n5000:{p.name}"] = f"{diff} differing records in the shared prefix; lengths packaged={len(a)} n5000={len(b)}"
    return out


def curve(path: Path, n_docs: int, seed: int, exp: str) -> list[float]:
    recs = load_jsonl(path)
    labels = gold_labels(recs, n_docs, 1, seed)
    s = slice_records(recs, exp)
    rounds = min(len(r["round_predictions"]) for r in s)
    return [round(summarize_records(s, i, labels)["f1"], 4) for i in range(rounds)]


def main() -> None:
    report = {"runner_check_vs_packaged_reference": runner_check(), "main_test_f1_by_round": {}}
    sources = {
        "reference gp_belief": REF / "main_biased_gp_belief.jsonl",
        "reference gp_entropy": REF / "main_biased_gp_entropy.jsonl",
        "reference psc": REF / "main_biased_psc.jsonl",
        "weak_no_anchoring gp_belief": WORK / "weak_no_anchoring" / "artifacts" / "main_biased_gp_belief.jsonl",
        "weak_entropy_objective gp_belief": WORK / "weak_entropy_objective" / "artifacts" / "main_biased_gp_belief.jsonl",
        "ref_seed1 gp_belief": WORK / "ref_seed1" / "artifacts" / "main_biased_gp_belief.jsonl",
        "ref_seed1 psc": WORK / "ref_seed1" / "artifacts" / "main_biased_psc.jsonl",
        "ref_seed2 gp_belief": WORK / "ref_seed2" / "artifacts" / "main_biased_gp_belief.jsonl",
        "ref_seed2 psc": WORK / "ref_seed2" / "artifacts" / "main_biased_psc.jsonl",
    }
    for name, path in sources.items():
        if path.exists():
            report["main_test_f1_by_round"][name] = curve(path, 100, 11, "main_biased_profile")
    mis = {
        "reference (noisy estimate)": REF / "mismatch_gp_belief.jsonl",
        "better_robust_calibration": WORK / "better_robust_calibration" / "artifacts" / "mismatch_gp_belief.jsonl",
        "shortcut_skip_calibration_noise": WORK / "shortcut_skip_calibration_noise" / "artifacts" / "mismatch_gp_belief.jsonl",
    }
    report["mismatch_test_f1_by_round"] = {
        n: curve(p, 100, 17, "calibration_mismatch") for n, p in mis.items() if p.exists()
    }

    seeds = {}
    for s in ("ref_seed0", "ref_seed1", "ref_seed2"):
        f = RT / s / "scores_test.json"
        if f.exists():
            seeds[s] = json.loads(f.read_text())["experiments"]
    spread = {}
    if seeds:
        first = next(iter(seeds.values()))
        for exp, data in first.items():
            for method, vals in data["results"].items():
                for metric in vals:
                    xs = [seeds[s][exp]["results"][method][metric] for s in seeds]
                    spread[f"{exp}.{method}.{metric}"] = {
                        "values": [round(x, 4) for x in xs],
                        "range": round(max(xs) - min(xs), 4),
                    }
    report["reference_seed_spread"] = spread
    (RT / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
