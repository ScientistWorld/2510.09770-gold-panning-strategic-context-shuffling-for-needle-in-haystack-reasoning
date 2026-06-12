#!/usr/bin/env python3
"""Real-model Permutation Self-Consistency baseline for FLenQA MDQA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.flenqa_mdqa import load_flenqa_rows, make_mdqa_instances
from data.llm_interface import LocalLLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("data/downloads/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--flenqa-path", type=Path, default=Path("data/downloads/flenqa_eval.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="PIR")
    parser.add_argument("--n-instances", type=int, default=12)
    parser.add_argument("--n-documents", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-citations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    rows = load_flenqa_rows(args.flenqa_path, dataset=args.dataset)
    instances = make_mdqa_instances(rows, n_instances=args.n_instances, n_documents=args.n_documents, seed=args.seed)
    llm = LocalLLM(args.model_path, args.max_new_tokens, max_citations=args.max_citations)
    rng = np.random.default_rng(args.seed + 77)
    records: list[dict] = []
    for inst in instances:
        votes = np.zeros(args.n_documents, dtype=int)
        round_predictions: list[list[int]] = []
        round_citations: list[list[int]] = []
        for _ in range(args.rounds):
            doc_order = rng.permutation(args.n_documents)
            ordered_docs = tuple(inst.documents[int(doc_id)] for doc_id in doc_order)
            cited_positions, _ = llm.cite(inst.question, ordered_docs)
            cited_docs = [int(doc_order[pos]) for pos in cited_positions if 0 <= pos < args.n_documents]
            votes[cited_docs] += 1
            round_citations.append(cited_docs)
            round_predictions.append(np.lexsort((np.arange(args.n_documents), -votes))[:1].astype(int).tolist())
        records.append(
            {
                "query_id": inst.query_id,
                "method": "real_psc",
                "dataset": inst.dataset,
                "seed": args.seed,
                "n_documents": args.n_documents,
                "k": 1,
                "rounds": args.rounds,
                "round_citations": round_citations,
                "round_predictions": round_predictions,
                "final_prediction": round_predictions[-1],
                "final_votes": votes.tolist(),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
