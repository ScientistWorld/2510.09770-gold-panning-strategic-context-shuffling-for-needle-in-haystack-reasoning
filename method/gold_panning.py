#!/usr/bin/env python3
"""GOLD PANNING (Algorithm 1 of the paper) as a search policy for the gym.

Per episode (one black-box model/task with its calibration data):

1. Calibration (paper Sec. 4.1 / App. B): TPR_j and FPR_j are estimated at the
   K fixed grid positions from the calibration trials and linearly
   interpolated to all N positions.
2. Lines 3-4: diagnosticity d_j = |TPR_j - FPR_j|; positions are ordered by it
   (descending).
3. Line 5: uniform prior b_i = 0.5 for every document.
4. Each round (lines 6-13): score documents (GP-BELIEF: s_i = b_i;
   GP-ENTROPY: s_i = H(b_i)), zip the score order with the position order,
   query the detector with that arrangement, and update every belief with
   Bayes' rule (Eq. 2) given whether the document was cited at its position.
5. The prediction after each round is the top-k documents by belief.

Beliefs are kept as log-odds (the paper's additive form of Eq. 2), which is
the same update without saturation round-off.

Run as a policy server:  python -m method.gold_panning --objective belief
"""

from __future__ import annotations

import argparse
import math

from data.policy_io import serve


def _interp(xs: list[int], ys: list[float], x: int) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for a, b, ya, yb in zip(xs, xs[1:], ys, ys[1:]):
        if a <= x <= b:
            return ya + (yb - ya) * (x - a) / (b - a)
    return ys[-1]


def _rate(hits: int, trials: int) -> float:
    """Empirical rate with a half-count continuity correction at 0 and 1."""
    lo = 0.5 / trials
    return min(1.0 - lo, max(lo, hits / trials))


def calibrate_sparse_grid(calibration: dict, n: int) -> tuple[list[float], list[float]]:
    """Paper's sparse fixed-grid calibration: rates at the K grid positions,
    linear interpolation in between."""
    grid = [int(g) for g in calibration["grid_positions"]]
    tpr_grid = [_rate(calibration["gold_cited"][g], calibration["gold_trials"][g]) for g in grid]
    fpr_grid = [_rate(calibration["distractor_cited"][g], calibration["distractor_trials"][g]) for g in grid]
    tpr = [_interp(grid, tpr_grid, j) for j in range(n)]
    fpr = [_interp(grid, fpr_grid, j) for j in range(n)]
    return tpr, fpr


class GoldPanningEpisode:
    def __init__(self, start: dict, objective: str = "belief"):
        if objective not in ("belief", "entropy"):
            raise ValueError(f"unknown objective {objective!r}")
        self.objective = objective
        self.n = n = int(start["n_documents"])
        self.k = int(start["k"])
        self.batch = int(start["n_instances"])
        tpr, fpr = calibrate_sparse_grid(start["calibration"], n)
        diagnosticity = [abs(t - f) for t, f in zip(tpr, fpr)]
        # argsort(d_diag, descending); Python's sort is stable.
        self.pos_order = sorted(range(n), key=diagnosticity.__getitem__, reverse=True)
        self.llr_cited = [math.log(t / f) for t, f in zip(tpr, fpr)]
        self.llr_missed = [math.log((1.0 - t) / (1.0 - f)) for t, f in zip(tpr, fpr)]
        self.log_odds = [[0.0] * n for _ in range(self.batch)]  # b_0 = 0.5
        self.pos_of_doc: list[list[int]] = [[] for _ in range(self.batch)]

    def _doc_order(self, log_odds: list[float]) -> list[int]:
        if self.objective == "belief":
            # s_i = b_i: highest belief first (ties: lower document id first)
            return sorted(range(self.n), key=log_odds.__getitem__, reverse=True)
        # s_i = H(b_i): entropy decreases with |log-odds|, so highest entropy first
        return sorted(range(self.n), key=lambda d: abs(log_odds[d]))

    def place(self, round_index: int) -> list[list[int]]:
        orders = []
        for b in range(self.batch):
            order = [0] * self.n
            pos_of_doc = [0] * self.n
            for rank, doc in enumerate(self._doc_order(self.log_odds[b])):
                pos = self.pos_order[rank]
                order[pos] = doc
                pos_of_doc[doc] = pos
            self.pos_of_doc[b] = pos_of_doc
            orders.append(order)
        return orders

    def observe(self, round_index: int, cited: list[list[int]]) -> list[list[int]]:
        predictions = []
        missed, hit = self.llr_missed, self.llr_cited
        for b in range(self.batch):
            pos_of_doc = self.pos_of_doc[b]
            lam = [l + missed[p] for l, p in zip(self.log_odds[b], pos_of_doc)]
            for doc in cited[b]:
                p = pos_of_doc[doc]
                lam[doc] += hit[p] - missed[p]
            self.log_odds[b] = lam
            predictions.append(sorted(range(self.n), key=lam.__getitem__, reverse=True)[: self.k])
        return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="GOLD PANNING policy server")
    parser.add_argument("--objective", choices=["belief", "entropy"], default="belief")
    args = parser.parse_args()
    serve(lambda start: GoldPanningEpisode(start, objective=args.objective))


if __name__ == "__main__":
    main()
