#!/usr/bin/env python3
"""Permutation Self-Consistency baseline for the controlled benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.position_profiles import flat_profile, lost_in_middle_profile
from data.simulation import make_instances, sample_citations


def run_psc(
    *,
    n_instances: int,
    n_documents: int,
    k: int,
    rounds: int,
    true_profile_name: str,
    seed: int,
) -> list[dict]:
    profile = flat_profile(n_documents) if true_profile_name == "flat" else lost_in_middle_profile(n_documents)
    rng = np.random.default_rng(seed)
    instances = make_instances(n_instances, n_documents, k, seed + 101)
    records: list[dict] = []

    for inst in instances:
        votes = np.zeros(n_documents, dtype=int)
        round_predictions: list[list[int]] = []
        for _round_idx in range(rounds):
            doc_to_pos = np.empty(n_documents, dtype=int)
            doc_to_pos[rng.permutation(n_documents)] = np.arange(n_documents)
            citations = sample_citations(inst.relevant_ids, doc_to_pos, profile, rng)
            votes += citations.astype(int)
            prediction = np.lexsort((np.arange(n_documents), -votes))[:k].astype(int).tolist()
            round_predictions.append(prediction)

        records.append(
            {
                "query_id": inst.query_id,
                "method": "psc",
                "n_documents": n_documents,
                "k": k,
                "rounds": rounds,
                "relevant_ids": list(inst.relevant_ids),
                "round_predictions": round_predictions,
                "final_prediction": round_predictions[-1],
                "final_votes": votes.tolist(),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-instances", type=int, default=1000)
    parser.add_argument("--n-documents", type=int, default=100)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--true-profile", choices=["biased", "flat"], default="biased")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = run_psc(
        n_instances=args.n_instances,
        n_documents=args.n_documents,
        k=args.k,
        rounds=args.rounds,
        true_profile_name=args.true_profile,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
