#!/usr/bin/env python3
"""Evaluate saved method artifacts and write scoring/scores.json.

This module intentionally reads output files only. It does not import method/
or baseline/ so future agents can replace the implementation freely.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.position_profiles import lost_in_middle_profile, sparse_grid_interpolate
from eval.metrics import earliest_round_matching, load_jsonl, summarize_records


def add_common_metrics(records: list[dict], query_count: int) -> dict[str, float]:
    summary = summarize_records(records)
    return {"f1_at_8": summary["f1"], "hit_rate_at_8": summary["hit_rate"], "query_count": float(query_count)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=Path("checkpoints/sim_outputs"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    biased_gp = load_jsonl(args.artifacts_dir / "main_biased_gp_belief.jsonl")
    biased_entropy = load_jsonl(args.artifacts_dir / "main_biased_gp_entropy.jsonl")
    biased_psc = load_jsonl(args.artifacts_dir / "main_biased_psc.jsonl")
    flat_gp = load_jsonl(args.artifacts_dir / "flat_gp_belief.jsonl")
    flat_psc = load_jsonl(args.artifacts_dir / "flat_psc.jsonl")
    noisy_gp = load_jsonl(args.artifacts_dir / "mismatch_gp_belief.jsonl")
    scale_50_gp = load_jsonl(args.artifacts_dir / "scale50_gp_belief.jsonl")
    scale_50_psc = load_jsonl(args.artifacts_dir / "scale50_psc.jsonl")
    scale_200_gp = load_jsonl(args.artifacts_dir / "scale200_gp_belief.jsonl")
    scale_200_psc = load_jsonl(args.artifacts_dir / "scale200_psc.jsonl")

    psc_final = summarize_records(biased_psc)["f1"]
    gp_match_round = earliest_round_matching(biased_gp, psc_final)
    profile = lost_in_middle_profile(100)
    sparse = sparse_grid_interpolate(profile, k_grid=11)
    residual = float(np.mean(np.abs(profile.diagnosticity - sparse.diagnosticity)))

    flat_gp_f1 = summarize_records(flat_gp)["f1"]
    flat_psc_f1 = summarize_records(flat_psc)["f1"]
    scale_50_gap = summarize_records(scale_50_gp)["f1"] - summarize_records(scale_50_psc)["f1"]
    scale_200_gap = summarize_records(scale_200_gp)["f1"] - summarize_records(scale_200_psc)["f1"]

    scores = {
        "experiments": {
            "main_biased_profile": {
                "results": {
                    "gp_belief": add_common_metrics(biased_gp, 8),
                    "gp_entropy": add_common_metrics(biased_entropy, 8),
                    "psc": add_common_metrics(biased_psc, 8),
                }
            },
            "query_efficiency": {
                "results": {
                    "gp_belief": {
                        "f1_at_matched_query": summarize_records(biased_gp, gp_match_round - 1)["f1"],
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
                    "gp_belief": {"f1_at_8": flat_gp_f1, "hit_rate_at_8": summarize_records(flat_gp)["hit_rate"], "absolute_advantage_over_psc": abs(flat_gp_f1 - flat_psc_f1)},
                    "psc": {"f1_at_8": flat_psc_f1, "hit_rate_at_8": summarize_records(flat_psc)["hit_rate"], "absolute_advantage_over_psc": 0.0},
                }
            },
            "sparse_calibration": {
                "results": {
                    "sparse_grid_k11": {"calibration_residual_mae": residual, "grid_positions": 11.0}
                }
            },
            "calibration_mismatch": {
                "results": {
                    "gp_belief": {
                        "f1_at_8": summarize_records(noisy_gp)["f1"],
                        "hit_rate_at_8": summarize_records(noisy_gp)["hit_rate"],
                        "advantage_over_psc": summarize_records(noisy_gp)["f1"] - psc_final,
                    },
                    "psc": {"f1_at_8": psc_final, "hit_rate_at_8": summarize_records(biased_psc)["hit_rate"], "advantage_over_psc": 0.0},
                }
            },
            "context_scaling": {
                "results": {
                    "gp_belief_n50": {"f1_at_8": summarize_records(scale_50_gp)["f1"], "advantage_over_psc": scale_50_gap},
                    "psc_n50": {"f1_at_8": summarize_records(scale_50_psc)["f1"], "advantage_over_psc": 0.0},
                    "gp_belief_n200": {"f1_at_8": summarize_records(scale_200_gp)["f1"], "advantage_over_psc": scale_200_gap},
                    "psc_n200": {"f1_at_8": summarize_records(scale_200_psc)["f1"], "advantage_over_psc": 0.0},
                }
            },
        }
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
