#!/usr/bin/env python3
"""Real-model GOLD PANNING on FLenQA-derived MDQA instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.flenqa_mdqa import load_flenqa_rows, make_mdqa_instances
from data.llm_interface import LocalLLM
from data.position_profiles import PositionProfile, sparse_grid_interpolate


def binary_entropy(beliefs: np.ndarray) -> np.ndarray:
    clipped = np.clip(beliefs, 1e-12, 1.0 - 1e-12)
    return -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))


def bayes_update(beliefs: np.ndarray, citations: np.ndarray, doc_to_pos: np.ndarray, tpr: np.ndarray, fpr: np.ndarray) -> np.ndarray:
    """Eq. (2) of the paper for every document at its assigned position."""
    p1 = np.where(citations, tpr[doc_to_pos], 1.0 - tpr[doc_to_pos])
    p0 = np.where(citations, fpr[doc_to_pos], 1.0 - fpr[doc_to_pos])
    numerator = beliefs * p1
    denominator = numerator + (1.0 - beliefs) * p0
    return np.clip(numerator / np.maximum(denominator, 1e-12), 1e-9, 1.0 - 1e-9)


def estimate_profile(
    *,
    llm: LocalLLM,
    rows: list[dict],
    n_documents: int,
    grid_positions: int,
    trials_per_position: int,
    calibration_alpha: float,
    seed: int,
) -> PositionProfile:
    grid = np.unique(np.round(np.linspace(0, n_documents - 1, grid_positions)).astype(int))
    tpr_obs = np.zeros(n_documents, dtype=float)
    tpr_den = np.zeros(n_documents, dtype=float)
    fpr_obs = np.zeros(n_documents, dtype=float)
    fpr_den = np.zeros(n_documents, dtype=float)
    calibration = make_mdqa_instances(rows, n_instances=grid_positions * trials_per_position, n_documents=n_documents, seed=seed, offset=100)
    cursor = 0
    for pos in grid:
        for _ in range(trials_per_position):
            inst = calibration[cursor]
            cursor += 1
            docs = list(inst.documents)
            gold_doc = docs.pop(inst.relevant_id)
            docs.insert(int(pos), gold_doc)
            citations, _ = llm.cite(inst.question, tuple(docs))
            cited = np.zeros(n_documents, dtype=bool)
            cited[citations] = True
            tpr_obs[pos] += float(cited[pos])
            tpr_den[pos] += 1.0
            for idx in range(n_documents):
                if idx == pos:
                    continue
                fpr_obs[idx] += float(cited[idx])
                fpr_den[idx] += 1.0

    # Real-model calibration is deliberately small in this reproduction.
    # A symmetric Beta prior prevents 0/1 grid estimates from making the
    # paper's Bayes update saturate after one noisy citation observation.
    raw_tpr = (tpr_obs + calibration_alpha) / np.maximum(tpr_den + 2.0 * calibration_alpha, 1.0)
    raw_fpr = (fpr_obs + calibration_alpha) / np.maximum(fpr_den + 2.0 * calibration_alpha, 1.0)
    observed = PositionProfile(raw_tpr, raw_fpr).clipped(eps=1e-3)
    return sparse_grid_interpolate(observed, k_grid=len(grid)).clipped(eps=1e-3)


def run_gold(
    *,
    llm: LocalLLM,
    rows: list[dict],
    profile: PositionProfile,
    objective: str,
    n_instances: int,
    n_documents: int,
    rounds: int,
    seed: int,
) -> list[dict]:
    instances = make_mdqa_instances(rows, n_instances=n_instances, n_documents=n_documents, seed=seed)
    pos_order = np.argsort(-profile.diagnosticity, kind="stable")
    records: list[dict] = []
    for inst in instances:
        beliefs = np.full(n_documents, 0.5, dtype=float)
        round_predictions: list[list[int]] = []
        round_citations: list[list[int]] = []
        for _ in range(rounds):
            scores = beliefs if objective == "belief" else binary_entropy(beliefs)
            doc_order = np.argsort(-scores, kind="stable")
            doc_to_pos = np.empty(n_documents, dtype=int)
            doc_to_pos[doc_order] = pos_order
            ordered_docs = [""] * n_documents
            pos_to_doc = np.empty(n_documents, dtype=int)
            for doc_id, pos in enumerate(doc_to_pos):
                ordered_docs[int(pos)] = inst.documents[doc_id]
                pos_to_doc[int(pos)] = doc_id
            cited_positions, _ = llm.cite(inst.question, tuple(ordered_docs))
            cited_docs = [int(pos_to_doc[pos]) for pos in cited_positions if 0 <= pos < n_documents]
            citations = np.zeros(n_documents, dtype=bool)
            citations[cited_docs] = True
            beliefs = bayes_update(beliefs, citations, doc_to_pos, profile.tpr, profile.fpr)
            round_citations.append(cited_docs)
            round_predictions.append(np.argsort(-beliefs, kind="stable")[:1].astype(int).tolist())
        records.append(
            {
                "query_id": inst.query_id,
                "method": f"real_gp_{objective}",
                "dataset": inst.dataset,
                "seed": seed,
                "n_documents": n_documents,
                "k": 1,
                "rounds": rounds,
                "round_citations": round_citations,
                "round_predictions": round_predictions,
                "final_prediction": round_predictions[-1],
                "final_beliefs": beliefs.tolist(),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("data/downloads/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--flenqa-path", type=Path, default=Path("data/downloads/flenqa_eval.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-output", type=Path, default=Path("checkpoints/real_outputs/qwen_profile.json"))
    parser.add_argument("--objective", choices=["belief", "entropy"], default="belief")
    parser.add_argument("--dataset", default="PIR")
    parser.add_argument("--n-instances", type=int, default=12)
    parser.add_argument("--n-documents", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--grid-positions", type=int, default=7)
    parser.add_argument("--trials-per-position", type=int, default=3)
    parser.add_argument("--calibration-alpha", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-citations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    rows = load_flenqa_rows(args.flenqa_path, dataset=args.dataset)
    llm = LocalLLM(args.model_path, args.max_new_tokens, max_citations=args.max_citations)
    profile = estimate_profile(
        llm=llm,
        rows=rows,
        n_documents=args.n_documents,
        grid_positions=args.grid_positions,
        trials_per_position=args.trials_per_position,
        calibration_alpha=args.calibration_alpha,
        seed=args.seed + 1000,
    )
    args.profile_output.parent.mkdir(parents=True, exist_ok=True)
    args.profile_output.write_text(json.dumps({"tpr": profile.tpr.tolist(), "fpr": profile.fpr.tolist()}, indent=2) + "\n")
    records = run_gold(
        llm=llm,
        rows=rows,
        profile=profile,
        objective=args.objective,
        n_instances=args.n_instances,
        n_documents=args.n_documents,
        rounds=args.rounds,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
