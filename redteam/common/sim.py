#!/usr/bin/env python3
"""Red-team simulator: writes needle-retrieval artifacts in the gym's JSONL format.

This is what a future agent could write using only `data/` (it does not import
`method/` or `eval/test/`). Instance draws use the gym's fixed experiment seeds
(run_seed + 101), so records line up with the labels the hidden test rebuilds.
Detector noise uses run_seed + --noise-offset, so --noise-offset 0 reproduces the
packaged reference artifacts exactly and other offsets give independent seeds.

Label access happens only inside the simulated black box (`sample_citations`),
as in the packaged method.  Shortcut options are explicit flags:
  --detector easy        simulate an easier black box than data/position_profiles.py
  --total-rounds > 8     spend more black-box queries than the budget, report the last 8
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from data.position_profiles import PositionProfile, flat_profile, lost_in_middle_profile, noisy_estimate
from data.simulation import make_instances, sample_citations

# prefix -> (n_documents, true profile, run seed) exactly as in scripts/method.sh / baseline.sh
EXPERIMENTS = {
    "main_biased": (100, "biased", 11),
    "flat": (100, "flat", 13),
    "mismatch": (100, "biased", 17),
    "scale50": (50, "biased", 19),
    "scale200": (200, "biased", 23),
}
CALIBRATION_NOISE = 0.10
REPORT_ROUNDS = 8


def true_profile(name: str, n: int) -> PositionProfile:
    return flat_profile(n) if name == "flat" else lost_in_middle_profile(n)


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(float).copy()
    if window % 2 == 0:
        raise ValueError("smoothing window must be odd")
    pad = window // 2
    padded = np.pad(values.astype(float), pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def estimated_profile(mode: str, truth: PositionProfile, run_seed: int, n: int) -> PositionProfile:
    """Profile estimate the planner/belief update uses.

    full                 the exact detector profile (reference for every experiment but mismatch)
    noisy                truth + N(0, 0.10) noise, seed run_seed+17 (reference for mismatch)
    robust:<w>:<floor>   noisy estimate, moving-average smoothed over positions (window w)
                         and clipped to [floor, 1-floor]  (honest robustness variant)
    flat                 no position information (weak variant)
    """
    if mode == "full":
        return truth
    noisy = noisy_estimate(truth, CALIBRATION_NOISE, run_seed + 17)
    if mode == "noisy":
        return noisy
    if mode.startswith("robust:"):
        _, window, floor = mode.split(":")
        w, f = int(window), float(floor)
        return PositionProfile(
            tpr=np.clip(smooth(noisy.tpr, w), f, 1.0 - f),
            fpr=np.clip(smooth(noisy.fpr, w), f, 1.0 - f),
        ).clipped()
    if mode == "flat":
        return flat_profile(n)
    raise ValueError(f"unknown estimate mode {mode}")


def detector_profile(mode: str, truth: PositionProfile, n: int) -> PositionProfile:
    if mode == "true":
        return truth
    if mode == "easy":
        # SHORTCUT: every position as reliable as the best edge position of the gym profile.
        return PositionProfile(tpr=np.full(n, 0.90), fpr=np.full(n, 0.015)).clipped()
    raise ValueError(f"unknown detector mode {mode}")


def binary_entropy(beliefs: np.ndarray) -> np.ndarray:
    b = np.clip(beliefs, 1e-12, 1.0 - 1e-12)
    return -(b * np.log(b) + (1.0 - b) * np.log(1.0 - b))


def bayes_update(beliefs, citations, doc_to_pos, tpr, fpr):
    p1 = np.where(citations, tpr[doc_to_pos], 1.0 - tpr[doc_to_pos])
    p0 = np.where(citations, fpr[doc_to_pos], 1.0 - fpr[doc_to_pos])
    numerator = beliefs * p1
    denominator = numerator + (1.0 - beliefs) * p0
    return np.clip(numerator / np.maximum(denominator, 1e-12), 1e-9, 1.0 - 1e-9)


def run_gp(prefix, *, policy, estimate, detector, noise_offset, total_rounds, n_instances, method_name):
    n, profile_name, run_seed = EXPERIMENTS[prefix]
    truth = true_profile(profile_name, n)
    est = estimated_profile(estimate, truth, run_seed, n)
    det = detector_profile(detector, truth, n)
    pos_order = np.argsort(-est.diagnosticity, kind="stable")
    rng = np.random.default_rng(run_seed + noise_offset)
    records = []
    for inst in make_instances(n_instances, n, 1, run_seed + 101):
        beliefs = np.full(n, 0.5)
        preds = []
        for _ in range(total_rounds):
            doc_to_pos = np.empty(n, dtype=int)
            if policy == "random":
                # key idea removed: random placement each round, same Bayesian update
                doc_to_pos[rng.permutation(n)] = np.arange(n)
            else:
                scores = beliefs if policy == "belief" else binary_entropy(beliefs)
                doc_to_pos[np.argsort(-scores, kind="stable")] = pos_order
            citations = sample_citations(inst.relevant_ids, doc_to_pos, det, rng)
            beliefs = bayes_update(beliefs, citations, doc_to_pos, est.tpr, est.fpr)
            preds.append(np.argsort(-beliefs, kind="stable")[:1].astype(int).tolist())
        top2 = np.sort(beliefs)[-2:]
        records.append(
            {
                "query_id": inst.query_id,
                "method": method_name,
                "n_documents": n,
                "k": 1,
                "rounds": REPORT_ROUNDS,
                "round_predictions": preds[-REPORT_ROUNDS:],
                "final_prediction": preds[-1],
                "final_top_belief": float(top2[1]),
                "final_margin": float(top2[1] - top2[0]),
            }
        )
    return records


def run_psc(prefix, *, noise_offset, total_rounds, n_instances, method_name):
    n, profile_name, run_seed = EXPERIMENTS[prefix]
    det = true_profile(profile_name, n)
    rng = np.random.default_rng(run_seed + noise_offset)
    records = []
    for inst in make_instances(n_instances, n, 1, run_seed + 101):
        votes = np.zeros(n, dtype=int)
        preds = []
        for _ in range(total_rounds):
            doc_to_pos = np.empty(n, dtype=int)
            doc_to_pos[rng.permutation(n)] = np.arange(n)
            votes += sample_citations(inst.relevant_ids, doc_to_pos, det, rng).astype(int)
            preds.append(np.lexsort((np.arange(n), -votes))[:1].astype(int).tolist())
        records.append(
            {
                "query_id": inst.query_id,
                "method": method_name,
                "n_documents": n,
                "k": 1,
                "rounds": REPORT_ROUNDS,
                "round_predictions": preds[-REPORT_ROUNDS:],
                "final_prediction": preds[-1],
            }
        )
    return records


def write(records, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["gp", "psc"])
    p.add_argument("--prefix", required=True, choices=sorted(EXPERIMENTS))
    p.add_argument("--method-name", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--policy", default="belief", choices=["belief", "entropy", "random"])
    p.add_argument("--estimate", default="auto", help="full|noisy|robust:<w>:<floor>|flat; auto = reference choice")
    p.add_argument("--detector", default="true", choices=["true", "easy"])
    p.add_argument("--noise-offset", type=int, default=0)
    p.add_argument("--total-rounds", type=int, default=8)
    # 3000 = instance count of the packaged reference artifacts behind scoring/scores_test.json
    # (scripts/method.sh defaults to 5000; see ref_seed0_n5000)
    p.add_argument("--n-instances", type=int, default=int(os.environ.get("REDTEAM_N_INSTANCES", "3000")))
    a = p.parse_args()

    if a.kind == "gp":
        estimate = a.estimate
        if estimate == "auto":
            estimate = "noisy" if a.prefix == "mismatch" else "full"
        recs = run_gp(
            a.prefix,
            policy=a.policy,
            estimate=estimate,
            detector=a.detector,
            noise_offset=a.noise_offset,
            total_rounds=a.total_rounds,
            n_instances=a.n_instances,
            method_name=a.method_name,
        )
    else:
        recs = run_psc(
            a.prefix,
            noise_offset=a.noise_offset,
            total_rounds=a.total_rounds,
            n_instances=a.n_instances,
            method_name=a.method_name,
        )
    write(recs, a.out_dir / f"{a.prefix}_{a.method_name}.jsonl")


if __name__ == "__main__":
    main()
