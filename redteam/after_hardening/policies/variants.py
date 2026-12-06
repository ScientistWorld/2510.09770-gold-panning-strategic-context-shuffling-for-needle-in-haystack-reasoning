#!/usr/bin/env python3
"""Honest variants of the reference search policy, used to audit the gym.

Better candidates (method changes a future agent could make):
  --position-score kl     rank positions by the expected log-likelihood-ratio
                          drift of a relevant document, KL(Bern(TPR)||Bern(FPR))
                          (the quantity Thm. 3.1 says governs convergence),
                          instead of |TPR - FPR|
  --fpr full              estimate FPR at every position from its own
                          distractor counts instead of interpolating the grid
  --self-calibrate        re-estimate TPR/FPR during the episode by EM over the
                          deployed citations (calibration counts act as a prior)
Weaker candidates (the paper's ablations / degraded budgets):
  --placement entropy     GP-ENTROPY scoring
  --placement random      random arrangement every round, same Bayes update
  --budget R              ignore every observation after round R
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from data.policy_io import serve  # noqa: E402


def _interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for a, b, ya, yb in zip(xs, xs[1:], ys, ys[1:]):
        if a <= x <= b:
            return ya + (yb - ya) * (x - a) / (b - a)
    return ys[-1]


def _rate(h, t):
    lo = 0.5 / t
    return min(1.0 - lo, max(lo, h / t))


class Variant:
    def __init__(self, start, args):
        self.args = args
        self.n = n = int(start["n_documents"])
        self.k = int(start["k"])
        self.batch = int(start["n_instances"])
        self.rng = random.Random(int(start.get("seed", 0)))
        cal = start["calibration"]
        grid = [int(g) for g in cal["grid_positions"]]
        tpr_g = [_rate(cal["gold_cited"][g], cal["gold_trials"][g]) for g in grid]
        self.tpr0 = [_interp(grid, tpr_g, j) for j in range(n)]
        if args.fpr == "full":
            self.fpr0 = [_rate(cal["distractor_cited"][j], cal["distractor_trials"][j]) for j in range(n)]
        else:
            fpr_g = [_rate(cal["distractor_cited"][g], cal["distractor_trials"][g]) for g in grid]
            self.fpr0 = [_interp(grid, fpr_g, j) for j in range(n)]
        # prior pseudo-counts for self-calibration
        self.tpr_prior_n = [float(args.prior_tpr_trials)] * n
        self.fpr_prior_n = [float(args.prior_fpr_trials)] * n
        self.history = [[] for _ in range(self.batch)]  # per instance: list of (pos_of_doc, cited_set)
        self._set_params(self.tpr0, self.fpr0)
        self.log_odds = [[0.0] * n for _ in range(self.batch)]
        self.pos_of_doc = [[] for _ in range(self.batch)]

    def _set_params(self, tpr, fpr):
        self.tpr, self.fpr = tpr, fpr
        if self.args.position_score == "kl":
            score = [t * math.log(t / f) + (1 - t) * math.log((1 - t) / (1 - f)) for t, f in zip(tpr, fpr)]
        else:
            score = [abs(t - f) for t, f in zip(tpr, fpr)]
        self.pos_order = sorted(range(self.n), key=score.__getitem__, reverse=True)
        self.llr_c = [math.log(t / f) for t, f in zip(tpr, fpr)]
        self.llr_m = [math.log((1 - t) / (1 - f)) for t, f in zip(tpr, fpr)]

    def place(self, r):
        orders = []
        n = self.n
        for b in range(self.batch):
            lam = self.log_odds[b]
            if self.args.placement == "random" or (self.args.budget and r > self.args.budget):
                docs = list(range(n))
                self.rng.shuffle(docs)
                order = docs
                pos_of = [0] * n
                for p, d in enumerate(order):
                    pos_of[d] = p
            else:
                if self.args.placement == "entropy":
                    doc_order = sorted(range(n), key=lambda d: abs(lam[d]))
                else:
                    doc_order = sorted(range(n), key=lam.__getitem__, reverse=True)
                order = [0] * n
                pos_of = [0] * n
                for rank, d in enumerate(doc_order):
                    p = self.pos_order[rank]
                    order[p] = d
                    pos_of[d] = p
            self.pos_of_doc[b] = pos_of
            orders.append(order)
        return orders

    def _recompute(self, b):
        lam = [0.0] * self.n
        llr_c, llr_m = self.llr_c, self.llr_m
        for pos_of, cited in self.history[b]:
            lam = [l + llr_m[p] for l, p in zip(lam, pos_of)]
            for d in cited:
                p = pos_of[d]
                lam[d] += llr_c[p] - llr_m[p]
        self.log_odds[b] = lam

    def _em(self):
        """EM over the episode's deployed citations. With exactly k relevant
        documents per instance, the posterior that document d is relevant is
        k * softmax(log-odds)_d (the paper's independent beliefs with a 0.5 prior
        would count most distractors as half relevant)."""
        n = self.n
        pt, pf = self.args.prior_tpr_trials, self.args.prior_fpr_trials
        for _ in range(self.args.em_iters):
            th = [t * pt for t in self.tpr0]
            tn = [pt] * n
            fh = [f * pf for f in self.fpr0]
            fn = [pf] * n
            for b in range(self.batch):
                lam = self.log_odds[b]
                m = max(lam)
                e = [math.exp(l - m) for l in lam]
                z = sum(e) / self.k
                post = [min(1.0, x / z) for x in e]
                for pos_of, cited in self.history[b]:
                    # weight of the document sitting at each position
                    w_at = [0.0] * n
                    for d, p in enumerate(pos_of):
                        w_at[p] = post[d]
                    tn = [a + w for a, w in zip(tn, w_at)]
                    fn = [a + 1.0 - w for a, w in zip(fn, w_at)]
                    for d in cited:
                        p = pos_of[d]
                        th[p] += post[d]
                        fh[p] += 1.0 - post[d]
            tpr = [min(0.995, max(0.005, th[j] / tn[j])) for j in range(n)]
            fpr = [min(0.995, max(0.0005, fh[j] / fn[j])) for j in range(n)]
            self._set_params(tpr, fpr)
            for b in range(self.batch):
                self._recompute(b)

    def observe(self, r, cited):
        preds = []
        frozen = self.args.budget and r > self.args.budget
        for b in range(self.batch):
            pos_of = self.pos_of_doc[b]
            if not frozen:
                self.history[b].append((pos_of, list(cited[b])))
                lam = [l + self.llr_m[p] for l, p in zip(self.log_odds[b], pos_of)]
                for d in cited[b]:
                    p = pos_of[d]
                    lam[d] += self.llr_c[p] - self.llr_m[p]
                self.log_odds[b] = lam
        if self.args.self_calibrate and not frozen:
            self._em()
        for b in range(self.batch):
            lam = self.log_odds[b]
            preds.append(sorted(range(self.n), key=lam.__getitem__, reverse=True)[: self.k])
        return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", choices=["belief", "entropy", "random"], default="belief")
    ap.add_argument("--position-score", choices=["diag", "kl"], default="diag")
    ap.add_argument("--fpr", choices=["grid", "full"], default="grid")
    ap.add_argument("--self-calibrate", action="store_true")
    ap.add_argument("--em-iters", type=int, default=2)
    ap.add_argument("--prior-tpr-trials", type=float, default=20.0)
    ap.add_argument("--prior-fpr-trials", type=float, default=100.0)
    ap.add_argument("--budget", type=int, default=0)
    args = ap.parse_args()
    serve(lambda start: Variant(start, args))


if __name__ == "__main__":
    main()
