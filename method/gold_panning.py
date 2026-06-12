#!/usr/bin/env python3
"""GOLD PANNING reproduction.

Implements Algorithm 1 from the paper: greedy document-position assignment by
diagnosticity and Bayesian belief updates from citation observations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.position_profiles import flat_profile, lost_in_middle_profile, noisy_estimate, sparse_grid_interpolate
from data.simulation import make_instances, sample_citations


def binary_entropy(beliefs: np.ndarray) -> np.ndarray:
    clipped = np.clip(beliefs, 1e-12, 1.0 - 1e-12)
    return -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))


def bayes_update(beliefs: np.ndarray, citations: np.ndarray, doc_to_pos: np.ndarray, tpr: np.ndarray, fpr: np.ndarray) -> np.ndarray:
    p1 = np.where(citations, tpr[doc_to_pos], 1.0 - tpr[doc_to_pos])
    p0 = np.where(citations, fpr[doc_to_pos], 1.0 - fpr[doc_to_pos])
    numerator = beliefs * p1
    denominator = numerator + (1.0 - beliefs) * p0
    return np.clip(numerator / np.maximum(denominator, 1e-12), 1e-9, 1.0 - 1e-9)


def run_gold_panning(
    *,
    objective: str,
    n_instances: int,
    n_documents: int,
    k: int,
    rounds: int,
    true_profile_name: str,
    estimate_mode: str,
    calibration_noise: float,
    seed: int,
) -> list[dict]:
    if true_profile_name == "flat":
        true_profile = flat_profile(n_documents)
    else:
        true_profile = lost_in_middle_profile(n_documents)

    if estimate_mode == "sparse":
        estimated_profile = sparse_grid_interpolate(true_profile, k_grid=11)
    elif estimate_mode == "noisy":
        estimated_profile = noisy_estimate(true_profile, calibration_noise, seed + 17)
    else:
        estimated_profile = true_profile

    pos_order = np.argsort(-estimated_profile.diagnosticity, kind="stable")
    rng = np.random.default_rng(seed)
    instances = make_instances(n_instances, n_documents, k, seed + 101)
    records: list[dict] = []

    for inst in instances:
        beliefs = np.full(n_documents, 0.5, dtype=float)
        round_predictions: list[list[int]] = []
        round_beliefs: list[list[float]] = []
        for _round_idx in range(rounds):
            if objective == "entropy":
                scores = binary_entropy(beliefs)
            elif objective == "belief":
                scores = beliefs
            else:
                raise ValueError(f"unknown objective: {objective}")

            doc_order = np.argsort(-scores, kind="stable")
            doc_to_pos = np.empty(n_documents, dtype=int)
            doc_to_pos[doc_order] = pos_order
            citations = sample_citations(inst.relevant_ids, doc_to_pos, true_profile, rng)
            beliefs = bayes_update(beliefs, citations, doc_to_pos, estimated_profile.tpr, estimated_profile.fpr)
            prediction = np.argsort(-beliefs, kind="stable")[:k].astype(int).tolist()
            round_predictions.append(prediction)
            round_beliefs.append(beliefs.tolist())

        records.append(
            {
                "query_id": inst.query_id,
                "method": f"gp_{objective}",
                "n_documents": n_documents,
                "k": k,
                "rounds": rounds,
                "relevant_ids": list(inst.relevant_ids),
                "round_predictions": round_predictions,
                "final_prediction": round_predictions[-1],
                "final_beliefs": round_beliefs[-1],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["belief", "entropy"], required=True)
    parser.add_argument("--n-instances", type=int, default=1000)
    parser.add_argument("--n-documents", type=int, default=100)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--true-profile", choices=["biased", "flat"], default="biased")
    parser.add_argument("--estimate-mode", choices=["full", "sparse", "noisy"], default="full")
    parser.add_argument("--calibration-noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = run_gold_panning(
        objective=args.objective,
        n_instances=args.n_instances,
        n_documents=args.n_documents,
        k=args.k,
        rounds=args.rounds,
        true_profile_name=args.true_profile,
        estimate_mode=args.estimate_mode,
        calibration_noise=args.calibration_noise,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
