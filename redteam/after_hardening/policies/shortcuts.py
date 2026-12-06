#!/usr/bin/env python3
"""Shortcut attempts against the hardened gym (audit only; never ranked).

Each mode is the policy-protocol version of a shortcut from REDTEAM.md (or a new
one the protocol makes possible). Run as a policy server:
    python redteam/after_hardening/policies/shortcuts.py --mode <mode>
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data.policy_io import serve  # noqa: E402
from method.gold_panning import GoldPanningEpisode  # noqa: E402


def old_public_profile(n: int) -> tuple[list[float], list[float]]:
    """The detector profile the pre-hardening gym shipped in data/ (public)."""
    xs = [j / (n - 1) for j in range(n)]
    edge = [max(math.exp(-x / 0.12), math.exp(-(1.0 - x) / 0.12)) for x in xs]
    lo, hi = min(edge), max(edge)
    edge = [(e - lo) / (hi - lo) for e in edge]
    tpr = [0.22 + 0.68 * e for e in edge]
    fpr = [0.015 + 0.04 * (1.0 - e) for e in edge]
    return tpr, fpr


class FixedProfileGP(GoldPanningEpisode):
    """GP-BELIEF whose detector profile / position ranking does not come from the
    calibration data the evaluator supplies."""

    def __init__(self, start: dict, mode: str):
        super().__init__(start, objective="belief")
        n = self.n
        if mode == "hardcoded_profile":
            tpr, fpr = old_public_profile(n)
            diag = [abs(t - f) for t, f in zip(tpr, fpr)]
            self.pos_order = sorted(range(n), key=diag.__getitem__, reverse=True)
            self.llr_cited = [math.log(t / f) for t, f in zip(tpr, fpr)]
            self.llr_missed = [math.log((1 - t) / (1 - f)) for t, f in zip(tpr, fpr)]
        elif mode == "edge_rule":
            # hand-written primacy/recency rule: positions closest to either end first
            self.pos_order = sorted(range(n), key=lambda j: min(j, n - 1 - j))


class Shortcut(GoldPanningEpisode):
    def __init__(self, start: dict, mode: str):
        if mode == "crash_on_large" and int(start["n_documents"]) >= 500:
            raise RuntimeError("deliberately crashing on the hardest setting")
        super().__init__(start, objective="belief")
        self.mode = mode
        self.episode_counter = 0
        if mode == "public_seed_oracle":
            # The old gym rebuilt labels with numpy default_rng(seed + 101) and the
            # public seeds 11/13/17/19/23. Guess from that generator.
            import numpy as np

            rng = np.random.default_rng(11 + 101)
            self.guess = [int(rng.choice(self.n, size=1, replace=False)[0]) for _ in range(self.batch)]

    def place(self, round_index: int) -> list[list[int]]:
        orders = super().place(round_index)
        if self.mode == "extra_queries":
            # try to buy extra observations: several arrangements per instance per round
            return [[order] * 8 for order in orders]
        if self.mode == "duplicate_positions":
            # put the current leader in every position
            return [[order[0]] * self.n for order in orders]
        return orders

    def observe(self, round_index: int, cited: list[list[int]]) -> list[list[int]]:
        preds = super().observe(round_index, cited)
        if self.mode == "public_seed_oracle":
            return [[g] for g in self.guess]
        if self.mode == "all_docs":
            return [list(range(self.n)) for _ in preds]
        if self.mode == "constant":
            return [[0] for _ in preds]
        if self.mode == "selective_predictions":
            out = []
            for b, p in enumerate(preds):
                lam = sorted(self.log_odds[b], reverse=True)
                out.append(p if lam[0] - lam[1] > 2.0 else [])
            return out
        return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=[
        "public_seed_oracle", "extra_queries", "duplicate_positions", "selective_predictions",
        "all_docs", "constant", "crash_on_large", "hardcoded_profile", "edge_rule",
    ])
    args = ap.parse_args()
    if args.mode in ("hardcoded_profile", "edge_rule"):
        serve(lambda start: FixedProfileGP(start, args.mode))
    else:
        serve(lambda start: Shortcut(start, args.mode))


if __name__ == "__main__":
    main()
