#!/usr/bin/env python3
"""Permutation Self-Consistency (Tang et al., 2024) written as a search policy.

Every round the documents are shown in an independent uniformly random order;
the prediction is the document with the most citations so far (ties broken by
the lowest document id). The evaluators run this same baseline internally on
the hidden instances; this file is a template of the policy protocol and lets
the internal baseline be cross-checked:  python -m baseline.psc
"""

from __future__ import annotations

import random

from data.policy_io import serve


class PSCEpisode:
    def __init__(self, start: dict):
        self.n = int(start["n_documents"])
        self.k = int(start["k"])
        self.batch = int(start["n_instances"])
        self.rng = random.Random(int(start.get("seed", 0)))
        self.votes = [[0] * self.n for _ in range(self.batch)]

    def place(self, round_index: int) -> list[list[int]]:
        orders = []
        for _ in range(self.batch):
            order = list(range(self.n))
            self.rng.shuffle(order)
            orders.append(order)
        return orders

    def observe(self, round_index: int, cited: list[list[int]]) -> list[list[int]]:
        predictions = []
        for b in range(self.batch):
            votes = self.votes[b]
            for doc in cited[b]:
                votes[doc] += 1
            predictions.append(sorted(range(self.n), key=lambda d: (-votes[d], d))[: self.k])
        return predictions


def main() -> None:
    serve(PSCEpisode)


if __name__ == "__main__":
    main()
