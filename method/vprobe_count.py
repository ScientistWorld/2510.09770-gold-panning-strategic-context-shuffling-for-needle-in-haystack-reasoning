#!/usr/bin/env python3
"""Review probes for GOLD PANNING: keep the paper's placement, simplify the update.

Both probes place documents exactly like GP-BELIEF (highest score at the most
diagnostic position, |TPR - FPR| from the sparse-grid calibration). They differ
only in how a document's score is updated after each round:

  --update flat    Bayes' rule with ONE position-agnostic likelihood pair:
                   the mean TPR and mean FPR over all positions. A citation
                   adds the same log-likelihood ratio wherever the document sat.
  --update count   no likelihoods at all: score = number of rounds the document
                   was cited; ties keep the previous round's order.

Run as a policy server:  python -m method.vprobe_count --update flat
"""

from __future__ import annotations

import argparse
import math

from data.policy_io import serve
from method.gold_panning import GoldPanningEpisode


class FlatUpdate(GoldPanningEpisode):
    def __init__(self, start: dict):
        super().__init__(start, objective="belief")
        n = self.n
        # recover mean TPR/FPR from the reference's per-position log-ratios
        from method.gold_panning import calibrate_sparse_grid
        tpr, fpr = calibrate_sparse_grid(start["calibration"], n)
        t, f = sum(tpr) / n, sum(fpr) / n
        self.llr_cited = [math.log(t / f)] * n
        self.llr_missed = [math.log((1.0 - t) / (1.0 - f))] * n


class CountUpdate(GoldPanningEpisode):
    def __init__(self, start: dict):
        super().__init__(start, objective="belief")
        self.cites = [[0] * self.n for _ in range(self.batch)]
        self.rank = [list(range(self.n)) for _ in range(self.batch)]

    def _doc_order_b(self, b: int) -> list[int]:
        c = self.cites[b]
        return sorted(self.rank[b], key=lambda d: -c[d])  # stable: ties keep last order

    def place(self, round_index: int) -> list[list[int]]:
        orders = []
        for b in range(self.batch):
            order = [0] * self.n
            pos_of_doc = [0] * self.n
            for r, doc in enumerate(self._doc_order_b(b)):
                pos = self.pos_order[r]
                order[pos] = doc
                pos_of_doc[doc] = pos
            self.pos_of_doc[b] = pos_of_doc
            orders.append(order)
        return orders

    def observe(self, round_index: int, cited: list[list[int]]) -> list[list[int]]:
        preds = []
        for b in range(self.batch):
            for doc in cited[b]:
                self.cites[b][doc] += 1
            self.rank[b] = self._doc_order_b(b)
            preds.append(self.rank[b][: self.k])
        return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", choices=["flat", "count"], required=True)
    a = ap.parse_args()
    serve(lambda s: FlatUpdate(s) if a.update == "flat" else CountUpdate(s))


if __name__ == "__main__":
    main()
