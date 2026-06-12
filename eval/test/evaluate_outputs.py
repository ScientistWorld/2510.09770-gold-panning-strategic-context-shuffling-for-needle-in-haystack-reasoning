#!/usr/bin/env python3
"""Evaluate the held-out test slice of saved method artifacts.

The test slice uses the same public artifact interface as eval/train but a
disjoint deterministic query partition. When scoring/scores_train.json exists,
this evaluator emits the same experiment and method keys so train/test gaps are
attributable to generalization rather than method enumeration drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data.position_profiles import lost_in_middle_profile, sparse_grid_interpolate
from data.simulation import make_instances
from eval.metrics import earliest_round_matching, load_jsonl, summarize_records


SLICE = "test"
SPLIT_BUCKET = 1
SPLIT_SALT = "gold-panning-eval-split-v1"
REAL_EXPERIMENT = "real_flenqa_pir_qwen_scaled"


def split_bucket(experiment: str, item_id: int) -> int:
    payload = f"{SPLIT_SALT}:{experiment}:{item_id}".encode("utf-8")
    return hashlib.sha256(payload).digest()[0] % 2


def slice_records(records: list[dict], experiment: str) -> list[dict]:
    sliced = [record for record in records if split_bucket(experiment, int(record["query_id"])) == SPLIT_BUCKET]
    if not sliced:
        raise ValueError(f"{SLICE} slice for {experiment} is empty")
    return sliced


def instance_count(records: list[dict]) -> int:
    if not records:
        raise ValueError("cannot infer instance count from an empty artifact")
    return max(len(records), max(int(record["query_id"]) for record in records) + 1)


def gold_labels(records: list[dict], n_documents: int, k: int, run_seed: int) -> dict[int, list[int]]:
    n_instances = instance_count(records)
    return {
        inst.query_id: list(inst.relevant_ids)
        for inst in make_instances(n_instances, n_documents, k, run_seed + 101)
    }


def add_common_metrics(records: list[dict], query_count: int, labels: dict[int, list[int]]) -> dict[str, float]:
    summary = summarize_records(records, gold_by_query=labels)
    return {"f1_at_8": summary["f1"], "hit_rate_at_8": summary["hit_rate"], "query_count": float(query_count)}


def calibration_residual() -> float:
    profile = lost_in_middle_profile(100)
    sparse = sparse_grid_interpolate(profile, k_grid=11)
    residuals = np.abs(profile.diagnosticity - sparse.diagnosticity)
    positions = [idx for idx in range(len(residuals)) if split_bucket("sparse_calibration", idx) == SPLIT_BUCKET]
    if not positions:
        raise ValueError(f"{SLICE} sparse_calibration slice is empty")
    return float(np.mean(residuals[positions]))


def score_methods(path: Path) -> dict[str, set[str]] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    experiments = data.get("experiments", data)
    wanted: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_"):
            continue
        methods = exp_data.get("results", exp_data)
        wanted[exp_name] = {name for name in methods if not name.startswith("_")}
    return wanted


def restrict_to_train_methods(scores: dict, wanted: dict[str, set[str]] | None) -> dict:
    if wanted is None:
        return scores
    experiments = scores["experiments"]
    restricted = {"experiments": {}}
    for exp_name, method_names in wanted.items():
        if exp_name not in experiments:
            raise KeyError(f"{SLICE} scores are missing experiment from train slice: {exp_name}")
        available = experiments[exp_name]["results"]
        missing = sorted(method_names - set(available))
        if missing:
            raise KeyError(f"{SLICE} scores are missing methods from train slice for {exp_name}: {missing}")
        restricted["experiments"][exp_name] = {
            "results": {method: available[method] for method in sorted(method_names)}
        }
    return restricted


def add_real_flenqa_scores(scores: dict, real_dir: Path, flenqa_path: Path, dataset: str, seed: int) -> None:
    gp_path = real_dir / "real_pir_qwen_gp_belief.jsonl"
    psc_path = real_dir / "real_pir_qwen_psc.jsonl"
    if not (gp_path.exists() and psc_path.exists()):
        return

    from data.flenqa_mdqa import labels_for_instances, load_flenqa_rows, make_mdqa_instances

    gp_all = load_jsonl(gp_path)
    psc_all = load_jsonl(psc_path)
    if not gp_all or not psc_all:
        return

    gp_records = slice_records(gp_all, REAL_EXPERIMENT)
    psc_records = slice_records(psc_all, REAL_EXPERIMENT)
    n_documents = int(gp_all[0]["n_documents"])
    rounds = int(gp_all[0]["rounds"])
    rows = load_flenqa_rows(flenqa_path, dataset=dataset)
    labels = labels_for_instances(
        make_mdqa_instances(rows, n_instances=instance_count(gp_all), n_documents=n_documents, seed=seed)
    )

    gp_summary = summarize_records(gp_records, gold_by_query=labels)
    psc_summary = summarize_records(psc_records, gold_by_query=labels)
    gp_match_round = earliest_round_matching(gp_records, psc_summary["f1"], labels)

    scores["experiments"][REAL_EXPERIMENT] = {
        "results": {
            "gp_belief": {
                "f1_at_8": gp_summary["f1"],
                "hit_rate_at_8": gp_summary["hit_rate"],
                "queries_to_match_psc": float(gp_match_round),
                "query_reduction_pct": float((rounds - gp_match_round) / rounds),
            },
            "psc": {
                "f1_at_8": psc_summary["f1"],
                "hit_rate_at_8": psc_summary["hit_rate"],
                "queries_to_match_psc": float(rounds),
                "query_reduction_pct": 0.0,
            },
        }
    }


def build_scores(artifacts_dir: Path) -> dict:
    biased_gp_all = load_jsonl(artifacts_dir / "main_biased_gp_belief.jsonl")
    biased_entropy_all = load_jsonl(artifacts_dir / "main_biased_gp_entropy.jsonl")
    biased_psc_all = load_jsonl(artifacts_dir / "main_biased_psc.jsonl")
    flat_gp_all = load_jsonl(artifacts_dir / "flat_gp_belief.jsonl")
    flat_psc_all = load_jsonl(artifacts_dir / "flat_psc.jsonl")
    noisy_gp_all = load_jsonl(artifacts_dir / "mismatch_gp_belief.jsonl")
    scale_50_gp_all = load_jsonl(artifacts_dir / "scale50_gp_belief.jsonl")
    scale_50_psc_all = load_jsonl(artifacts_dir / "scale50_psc.jsonl")
    scale_200_gp_all = load_jsonl(artifacts_dir / "scale200_gp_belief.jsonl")
    scale_200_psc_all = load_jsonl(artifacts_dir / "scale200_psc.jsonl")

    biased_gp = slice_records(biased_gp_all, "main_biased_profile")
    biased_entropy = slice_records(biased_entropy_all, "main_biased_profile")
    biased_psc = slice_records(biased_psc_all, "main_biased_profile")
    flat_gp = slice_records(flat_gp_all, "flat_profile_control")
    flat_psc = slice_records(flat_psc_all, "flat_profile_control")
    noisy_gp = slice_records(noisy_gp_all, "calibration_mismatch")
    scale_50_gp = slice_records(scale_50_gp_all, "context_scaling_n50")
    scale_50_psc = slice_records(scale_50_psc_all, "context_scaling_n50")
    scale_200_gp = slice_records(scale_200_gp_all, "context_scaling_n200")
    scale_200_psc = slice_records(scale_200_psc_all, "context_scaling_n200")

    labels_main = gold_labels(biased_gp_all, 100, 1, 11)
    labels_flat = gold_labels(flat_gp_all, 100, 1, 13)
    labels_mismatch = gold_labels(noisy_gp_all, 100, 1, 17)
    labels_scale50 = gold_labels(scale_50_gp_all, 50, 1, 19)
    labels_scale200 = gold_labels(scale_200_gp_all, 200, 1, 23)

    psc_final = summarize_records(biased_psc, gold_by_query=labels_main)["f1"]
    gp_match_round = earliest_round_matching(biased_gp, psc_final, labels_main)

    flat_gp_summary = summarize_records(flat_gp, gold_by_query=labels_flat)
    flat_psc_summary = summarize_records(flat_psc, gold_by_query=labels_flat)
    mismatch_summary = summarize_records(noisy_gp, gold_by_query=labels_mismatch)
    biased_psc_summary = summarize_records(biased_psc, gold_by_query=labels_main)
    scale_50_gp_summary = summarize_records(scale_50_gp, gold_by_query=labels_scale50)
    scale_50_psc_summary = summarize_records(scale_50_psc, gold_by_query=labels_scale50)
    scale_200_gp_summary = summarize_records(scale_200_gp, gold_by_query=labels_scale200)
    scale_200_psc_summary = summarize_records(scale_200_psc, gold_by_query=labels_scale200)

    flat_gp_f1 = flat_gp_summary["f1"]
    flat_psc_f1 = flat_psc_summary["f1"]
    scale_50_gap = scale_50_gp_summary["f1"] - scale_50_psc_summary["f1"]
    scale_200_gap = scale_200_gp_summary["f1"] - scale_200_psc_summary["f1"]

    return {
        "experiments": {
            "main_biased_profile": {
                "results": {
                    "gp_belief": add_common_metrics(biased_gp, 8, labels_main),
                    "gp_entropy": add_common_metrics(biased_entropy, 8, labels_main),
                    "psc": add_common_metrics(biased_psc, 8, labels_main),
                }
            },
            "query_efficiency": {
                "results": {
                    "gp_belief": {
                        "f1_at_matched_query": summarize_records(biased_gp, gp_match_round - 1, labels_main)["f1"],
                        "queries_to_match_psc": float(gp_match_round),
                        "query_reduction_pct": float((8 - gp_match_round) / 8.0),
                    },
                    "psc": {
                        "f1_at_matched_query": psc_final,
                        "queries_to_match_psc": 8.0,
                        "query_reduction_pct": 0.0,
                    },
                }
            },
            "flat_profile_control": {
                "results": {
                    "gp_belief": {
                        "f1_at_8": flat_gp_f1,
                        "hit_rate_at_8": flat_gp_summary["hit_rate"],
                        "absolute_advantage_over_psc": abs(flat_gp_f1 - flat_psc_f1),
                    },
                    "psc": {
                        "f1_at_8": flat_psc_f1,
                        "hit_rate_at_8": flat_psc_summary["hit_rate"],
                        "absolute_advantage_over_psc": 0.0,
                    },
                }
            },
            "sparse_calibration": {
                "results": {
                    "sparse_grid_k11": {"calibration_residual_mae": calibration_residual(), "grid_positions": 11.0}
                }
            },
            "calibration_mismatch": {
                "results": {
                    "gp_belief": {
                        "f1_at_8": mismatch_summary["f1"],
                        "hit_rate_at_8": mismatch_summary["hit_rate"],
                        "advantage_over_psc": mismatch_summary["f1"] - psc_final,
                    },
                    "psc": {
                        "f1_at_8": psc_final,
                        "hit_rate_at_8": biased_psc_summary["hit_rate"],
                        "advantage_over_psc": 0.0,
                    },
                }
            },
            "context_scaling": {
                "results": {
                    "gp_belief_n50": {"f1_at_8": scale_50_gp_summary["f1"], "advantage_over_psc": scale_50_gap},
                    "psc_n50": {"f1_at_8": scale_50_psc_summary["f1"], "advantage_over_psc": 0.0},
                    "gp_belief_n200": {"f1_at_8": scale_200_gp_summary["f1"], "advantage_over_psc": scale_200_gap},
                    "psc_n200": {"f1_at_8": scale_200_psc_summary["f1"], "advantage_over_psc": 0.0},
                }
            },
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=Path("checkpoints/sim_outputs"))
    parser.add_argument("--real-artifacts-dir", type=Path, default=Path("checkpoints/real_outputs"))
    parser.add_argument("--flenqa-path", type=Path, default=Path("data/downloads/flenqa_eval.parquet"))
    parser.add_argument("--real-dataset", default="PIR")
    parser.add_argument("--real-seed", type=int, default=101)
    parser.add_argument("--include-real", action="store_true")
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--match-train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    wanted = score_methods(args.match_train_scores)
    scores = build_scores(args.artifacts_dir)
    if args.include_real or (wanted is not None and REAL_EXPERIMENT in wanted):
        add_real_flenqa_scores(scores, args.real_artifacts_dir, args.flenqa_path, args.real_dataset, args.real_seed)
    scores = restrict_to_train_methods(scores, wanted)

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
