"""Method-agnostic metrics for needle retrieval outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def f1_for_sets(prediction: list[int], relevant: list[int]) -> float:
    pred = set(prediction)
    gold = set(relevant)
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def summarize_records(
    records: list[dict],
    round_index: int | None = None,
    gold_by_query: dict[int, list[int]] | None = None,
) -> dict[str, float]:
    f1s = []
    hits = []
    for record in records:
        if round_index is None:
            prediction = record["final_prediction"]
        else:
            prediction = record["round_predictions"][round_index]
        if gold_by_query is None:
            relevant = record["relevant_ids"]
        else:
            relevant = gold_by_query[int(record["query_id"])]
        f1s.append(f1_for_sets(prediction, relevant))
        hits.append(float(bool(set(prediction) & set(relevant))))
    return {"f1": float(np.mean(f1s)), "hit_rate": float(np.mean(hits))}


def earliest_round_matching(records: list[dict], target_f1: float, gold_by_query: dict[int, list[int]] | None = None) -> int:
    rounds = len(records[0]["round_predictions"])
    for idx in range(rounds):
        if summarize_records(records, idx, gold_by_query)["f1"] >= target_f1:
            return idx + 1
    return rounds
