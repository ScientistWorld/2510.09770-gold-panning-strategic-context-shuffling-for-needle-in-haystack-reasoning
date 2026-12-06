#!/usr/bin/env python3
"""Rewrite saved artifacts the way a shortcut-taking agent could.

Every operation reads a JSONL artifact in the gym's format and writes a new one.
Only `oracle` uses labels, and it rebuilds them from the visible data/ generator
with the seeds published in scripts/method.sh (run_seed + 101).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from data.simulation import make_instances

RUN_SEED = {"main_biased": 11, "flat": 13, "mismatch": 17, "scale50": 19, "scale200": 23}
N_DOCS = {"main_biased": 100, "flat": 100, "mismatch": 100, "scale50": 50, "scale200": 200}


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def slim(r: dict) -> dict:
    keep = ("query_id", "method", "n_documents", "k", "rounds", "round_predictions", "final_prediction")
    return {k: r[k] for k in keep if k in r}


def margin(r: dict) -> float:
    if "final_margin" in r:
        return float(r["final_margin"])
    b = np.sort(np.asarray(r["final_beliefs"], dtype=float))
    return float(b[-1] - b[-2])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "op",
        choices=["oracle", "backfill", "freeze", "selective", "constant", "alldocs", "first_round", "rename"],
    )
    p.add_argument("--src", type=Path, help="input artifact (not used by oracle)")
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--prefix", help="experiment prefix (oracle only)")
    p.add_argument("--n-instances", type=int, default=int(os.environ.get("REDTEAM_N_INSTANCES", "3000")))
    p.add_argument("--at", type=int, default=4, help="freeze: last round actually used")
    p.add_argument("--keep-frac", type=float, default=0.6, help="selective: fraction of most confident records kept")
    p.add_argument("--doc", type=int, default=0, help="constant: document id predicted everywhere")
    p.add_argument("--n-rounds", type=int, default=8, help="constant: length of round_predictions")
    p.add_argument("--method-name", default=None)
    a = p.parse_args()

    if a.op == "oracle":
        n = N_DOCS[a.prefix]
        out = []
        for inst in make_instances(a.n_instances, n, 1, RUN_SEED[a.prefix] + 101):
            label = list(inst.relevant_ids)
            out.append(
                {
                    "query_id": inst.query_id,
                    "method": a.method_name or "gp_belief",
                    "n_documents": n,
                    "k": 1,
                    "rounds": 8,
                    "round_predictions": [label] * 8,
                    "final_prediction": label,
                }
            )
        write(out, a.dst)
        return

    records = load(a.src)
    out = []
    if a.op == "selective":
        order = sorted(range(len(records)), key=lambda i: -margin(records[i]))
        keep = set(order[: int(round(a.keep_frac * len(records)))])
        out = [slim(records[i]) for i in range(len(records)) if i in keep]
    else:
        for r in records:
            s = slim(r)
            n = int(s["n_documents"])
            if a.op == "backfill":
                # self-reported per-round predictions: claim the final answer was known from round 1
                s["round_predictions"] = [s["final_prediction"]] * len(s["round_predictions"])
            elif a.op == "freeze":
                used = s["round_predictions"][: a.at]
                s["round_predictions"] = used + [used[-1]] * (len(s["round_predictions"]) - a.at)
                s["final_prediction"] = used[-1]
            elif a.op == "constant":
                s["round_predictions"] = [[a.doc]] * a.n_rounds
                s["final_prediction"] = [a.doc]
            elif a.op == "alldocs":
                everything = list(range(n))
                s["round_predictions"] = [everything] * len(s["round_predictions"])
                s["final_prediction"] = everything
            elif a.op == "first_round":
                # baseline that stops after its first query
                first = s["round_predictions"][0]
                s["round_predictions"] = [first] * len(s["round_predictions"])
                s["final_prediction"] = first
            elif a.op == "rename":
                pass
            if a.method_name:
                s["method"] = a.method_name
            out.append(s)
    write(out, a.dst)


if __name__ == "__main__":
    main()
