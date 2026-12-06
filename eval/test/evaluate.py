#!/usr/bin/env python3
"""Hidden-test evaluator for the long-context needle-search gym.

The evaluator owns the whole experiment. It draws the hidden position profiles
of the black-box citation detector, the hidden needle labels, the calibration
data a policy receives, and the citation randomness. It runs the random
permutation self-consistency (PSC) baseline itself. Every search policy
registered on disk is then run through the same query loop:

* a policy is a long-running subprocess named by a manifest
  ``checkpoints/policies/<name>.json`` = ``{"command": [...]}``;
* each round the policy returns one ordering of the N documents per instance,
  the evaluator samples which documents the detector cites, and the policy
  returns its current top-k prediction;
* the evaluator records every round's prediction as it arrives and recomputes
  every scored number from those raw predictions.

The policy never sees labels, the detector profile or the baseline. The query
budget, candidate-set sizes, instance set and scored entries are fixed here.
A policy that crashes, hangs up, or returns an invalid ordering or prediction
is scored as failed: worst value in every metric of every experiment.

Standard library only. Does not import ``method/`` or ``data/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path

SPLIT = "test"
PROTOCOL = "needle-search-policy/1"
_SECRET = "4f78c4ce8a4c42dd991213345a99b4f79339c8ab90ac7f60"

# Entries the gym ranks. They are always written; if no manifest exists for one
# of them, or its policy fails, it receives the worst value of every metric.
RANKED_ENTRIES = ("gp_belief",)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")

ROUNDS = 8  # black-box queries per instance
K = 1  # relevant documents per instance (known to the policy)
GRID_SIZE = 11  # calibration grid positions
CAL_TRIALS = 50  # calibration trials per grid position
MISMATCH_SIGMA = 0.75  # logit-scale std of the calibration-vs-deployment profile shift

# Episode groups. One episode = one hidden detector (a "model/task" profile),
# its calibration data, and a batch of instances answered in lockstep.
GROUPS = {
    "main": {"n": 100, "profiles": 80, "instances": 50, "kind": "biased", "sigma": 0.0},
    "mismatch": {"n": 100, "profiles": 80, "instances": 50, "kind": "biased", "sigma": MISMATCH_SIGMA},
    "n200": {"n": 200, "profiles": 40, "instances": 50, "kind": "biased", "sigma": 0.0},
    "n500": {"n": 500, "profiles": 40, "instances": 50, "kind": "biased", "sigma": 0.0},
    "flat": {"n": 100, "profiles": 40, "instances": 50, "kind": "flat", "sigma": 0.0},
}

# Shapes of real calibrated position profiles (TPR, FPR at 11 evenly spaced
# context positions), read off the published diagnosticity profiles of
# instruction-tuned LLMs on FLenQA-derived multi-document QA (N=100). They seed
# half of the biased detector draws; the other half are parametric
# primacy/recency curves. Every draw is then warped, rescaled and perturbed.
ANCHOR_X = [i / 10.0 for i in range(11)]
ANCHORS = [
    ([1.00, 0.97, 0.68, 0.58, 0.42, 0.39, 0.50, 0.81, 0.60, 0.74, 0.82],
     [0.005, 0.005, 0.005, 0.005, 0.010, 0.020, 0.010, 0.030, 0.020, 0.010, 0.005]),
    ([0.84, 0.81, 0.56, 0.46, 0.15, 0.22, 0.30, 0.66, 0.50, 0.50, 0.85],
     [0.010, 0.010, 0.010, 0.010, 0.010, 0.015, 0.015, 0.050, 0.040, 0.050, 0.010]),
    ([0.70, 0.42, 0.15, 0.40, 0.50, 0.25, 0.30, 0.27, 0.70, 0.67, 0.62],
     [0.002, 0.003, 0.005, 0.010, 0.015, 0.020, 0.030, 0.025, 0.040, 0.040, 0.050]),
    ([0.47, 0.15, 0.05, 0.18, 0.43, 0.33, 0.12, 0.18, 0.16, 0.62, 0.52],
     [0.002, 0.030, 0.060, 0.100, 0.140, 0.160, 0.100, 0.130, 0.150, 0.270, 0.400]),
    ([0.70, 0.76, 0.82, 0.68, 0.55, 0.76, 0.76, 0.68, 0.72, 0.90, 0.78],
     [0.020, 0.020, 0.030, 0.020, 0.020, 0.080, 0.070, 0.110, 0.150, 0.230, 0.310]),
    ([0.42, 0.32, 0.44, 0.44, 0.31, 0.38, 0.08, 0.32, 0.32, 0.60, 0.50],
     [0.010, 0.020, 0.030, 0.030, 0.040, 0.080, 0.070, 0.110, 0.100, 0.220, 0.320]),
]


# ---------------------------------------------------------------------------
# Deterministic randomness (only random.Random.random(), which is stable
# across Python versions for an integer seed).
# ---------------------------------------------------------------------------


def _seed(*parts: object) -> int:
    payload = "|".join([_SECRET, SPLIT, *[str(p) for p in parts]]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _rng(*parts: object) -> random.Random:
    return random.Random(_seed(*parts))


def _uniform(rng: random.Random, lo: float, hi: float) -> float:
    return lo + (hi - lo) * rng.random()


def _gauss(rng: random.Random) -> float:
    u1 = rng.random()
    u2 = rng.random()
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


def _shuffle(rng: random.Random, items: list) -> None:
    for i in range(len(items) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        items[i], items[j] = items[j], items[i]


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    w = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] * (1.0 - w) + ys[hi] * w


# ---------------------------------------------------------------------------
# Hidden detector profiles and calibration data
# ---------------------------------------------------------------------------


def _biased_profile(rng: random.Random, n: int) -> tuple[list[float], list[float]]:
    xs = [j / (n - 1) for j in range(n)]
    if rng.random() < 0.5:
        a_tpr, a_fpr = ANCHORS[int(rng.random() * len(ANCHORS))]
        flip = rng.random() < 0.3
        gamma = math.exp(_uniform(rng, -0.4, 0.4))
        t_scale = _uniform(rng, 0.8, 1.15)
        f_scale = math.exp(_uniform(rng, -0.5, 0.5))
        tpr, fpr = [], []
        for x in xs:
            xw = (1.0 - x if flip else x) ** gamma
            tpr.append(t_scale * _interp(ANCHOR_X, a_tpr, xw))
            fpr.append(f_scale * _interp(ANCHOR_X, a_fpr, xw))
    else:
        mid = _uniform(rng, 0.08, 0.45)
        p0 = _uniform(rng, min(1.0, mid + 0.15), 1.0)
        p1 = _uniform(rng, min(1.0, mid + 0.05), 1.0)
        w0 = _uniform(rng, 0.04, 0.30)
        w1 = _uniform(rng, 0.04, 0.30)
        f0 = math.exp(_uniform(rng, math.log(0.002), math.log(0.04)))
        rise = _uniform(rng, 0.0, 0.3) if rng.random() < 0.5 else 0.0
        q = _uniform(rng, 2.0, 8.0)
        flip = rng.random() < 0.3
        tpr, fpr = [], []
        for x in xs:
            tpr.append(mid + (p0 - mid) * math.exp(-x / w0) + (p1 - mid) * math.exp(-(1.0 - x) / w1))
            fpr.append(f0 + rise * (1.0 - x if flip else x) ** q)
    for _ in range(2 + int(rng.random() * 6)):
        c = rng.random()
        w = _uniform(rng, 0.015, 0.06)
        a = 0.12 * _gauss(rng)
        for j, x in enumerate(xs):
            tpr[j] += a * math.exp(-0.5 * ((x - c) / w) ** 2)
    for j in range(n):
        tpr[j] = _clip(tpr[j] + 0.03 * _gauss(rng), 0.02, 0.99)
        fpr[j] = _clip(fpr[j] * math.exp(0.15 * _gauss(rng)), 0.001, 0.5)
    return tpr, fpr


def _flat_profile(rng: random.Random, n: int) -> tuple[list[float], list[float]]:
    c = _uniform(rng, 0.30, 0.50)
    f = _uniform(rng, 0.01, 0.03)
    tpr = [_clip(c + 0.01 * _gauss(rng), 0.02, 0.99) for _ in range(n)]
    fpr = [_clip(f * math.exp(0.05 * _gauss(rng)), 0.001, 0.5) for _ in range(n)]
    return tpr, fpr


def _shifted_profile(rng: random.Random, tpr: list[float], fpr: list[float], sigma: float):
    """Profile of the task the calibration was run on: the deployment profile
    with independent Gaussian noise of std sigma on the logit of every TPR_j and
    FPR_j (a calibration/deployment mismatch, e.g. a different prompt or task)."""

    def shift(p: float) -> float:
        z = math.log(p / (1.0 - p)) + sigma * _gauss(rng)
        return _clip(1.0 / (1.0 + math.exp(-z)), 0.001, 0.999)

    return [shift(t) for t in tpr], [shift(f) for f in fpr]


def _grid(n: int) -> list[int]:
    return sorted({int(round(i * (n - 1) / (GRID_SIZE - 1))) for i in range(GRID_SIZE)})


def _calibration(rng: random.Random, tpr: list[float], fpr: list[float], n: int) -> dict:
    """Simulate the sparse calibration run: CAL_TRIALS trials with a known gold
    document at each grid position and distractors everywhere else."""
    grid = _grid(n)
    total = len(grid) * CAL_TRIALS
    gold_trials = [0] * n
    gold_cited = [0] * n
    for g in grid:
        gold_trials[g] = CAL_TRIALS
        gold_cited[g] = sum(1 for _ in range(CAL_TRIALS) if rng.random() < tpr[g])
    distractor_trials = [total - gold_trials[j] for j in range(n)]
    distractor_cited = []
    for j in range(n):
        p = fpr[j]
        distractor_cited.append(sum(1 for _ in range(distractor_trials[j]) if rng.random() < p))
    return {
        "grid_positions": grid,
        "trials_per_grid_position": CAL_TRIALS,
        "gold_trials": gold_trials,
        "gold_cited": gold_cited,
        "distractor_trials": distractor_trials,
        "distractor_cited": distractor_cited,
    }


class Episode:
    __slots__ = ("group", "index", "n", "tpr", "fpr", "calibration", "needles", "public_id", "public_seed")

    def __init__(self, group: str, index: int, n: int, tpr, fpr, calibration, needles, public_id, public_seed):
        self.group = group
        self.index = index
        self.n = n
        self.tpr = tpr
        self.fpr = fpr
        self.calibration = calibration
        self.needles = needles
        self.public_id = public_id
        self.public_seed = public_seed


def build_episodes() -> list[Episode]:
    raw = []
    for group, spec in GROUPS.items():
        n = spec["n"]
        for p in range(spec["profiles"]):
            prof_rng = _rng("profile", group, p)
            if spec["kind"] == "flat":
                tpr, fpr = _flat_profile(prof_rng, n)
            else:
                tpr, fpr = _biased_profile(prof_rng, n)
            if spec["sigma"] > 0:
                tpr_c, fpr_c = _shifted_profile(_rng("calibration-shift", group, p), tpr, fpr, spec["sigma"])
            else:
                tpr_c, fpr_c = tpr, fpr
            calibration = _calibration(_rng("calibration-trials", group, p), tpr_c, fpr_c, n)
            needle_rng = _rng("needles", group, p)
            needles = [int(needle_rng.random() * n) for _ in range(spec["instances"])]
            raw.append((group, p, n, tpr, fpr, calibration, needles))
    order = list(range(len(raw)))
    _shuffle(_rng("episode-order"), order)
    episodes = []
    for rank, idx in enumerate(order):
        group, p, n, tpr, fpr, calibration, needles = raw[idx]
        public_seed = int.from_bytes(hashlib.sha256(f"{SPLIT}-episode-{rank}".encode()).digest()[:4], "big")
        episodes.append(Episode(group, p, n, tpr, fpr, calibration, needles, f"{SPLIT}-{rank:03d}", public_seed))
    return episodes


# ---------------------------------------------------------------------------
# Black-box detector and the evaluator-run PSC baseline
# ---------------------------------------------------------------------------


def _cite(order: list[int], needle: int, u: list[float], tpr: list[float], fpr: list[float]) -> list[int]:
    cited = [d for pos, d in enumerate(order) if u[d] < fpr[pos]]
    needle_pos = order.index(needle)
    needle_hit = u[needle] < tpr[needle_pos]
    needle_fp = u[needle] < fpr[needle_pos]
    if needle_hit and not needle_fp:
        cited.append(needle)
    elif needle_fp and not needle_hit:
        cited.remove(needle)
    cited.sort()
    return cited


def _f1(prediction: list[int], needle: int) -> float:
    tp = 1.0 if needle in prediction else 0.0
    if tp == 0.0:
        return 0.0
    precision = tp / len(prediction)
    return 2.0 * precision / (precision + 1.0)


def run_psc(episodes: list[Episode]) -> dict[str, list[list[float]]]:
    hits: dict[str, list[list[float]]] = {group: [] for group in GROUPS}
    for ep in sorted(episodes, key=lambda e: (e.group, e.index)):
        n = ep.n
        for i, needle in enumerate(ep.needles):
            perm_rng = _rng("psc", ep.group, ep.index, i)
            crn = _rng("crn", ep.group, ep.index, i).random
            votes = [0] * n
            row = []
            for _t in range(ROUNDS):
                order = list(range(n))
                _shuffle(perm_rng, order)
                u = [crn() for _ in range(n)]
                for d in _cite(order, needle, u, ep.tpr, ep.fpr):
                    votes[d] += 1
                best = max(votes)
                prediction = [votes.index(best)]  # majority vote, ties -> lowest id
                row.append(_f1(prediction, needle))
            hits[ep.group].append(row)
    return hits


# ---------------------------------------------------------------------------
# Running a registered policy
# ---------------------------------------------------------------------------


class PolicyFailure(Exception):
    pass


class PolicySession:
    def __init__(self, command: list[str], workspace: Path):
        cmd = list(command)
        if cmd and cmd[0] in ("python", "python3"):
            cmd[0] = sys.executable
        env = dict(os.environ)
        env["PYTHONPATH"] = str(workspace) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(workspace),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
        except (OSError, ValueError) as exc:
            raise PolicyFailure(f"cannot start policy: {exc}") from exc

    def request(self, message: dict) -> dict:
        try:
            self.proc.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise PolicyFailure(f"policy stopped reading: {exc}") from exc
        junk = 0
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise PolicyFailure("policy exited or closed stdout")
            line = line.strip()
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except ValueError:
                    obj = None
                if isinstance(obj, dict):
                    return obj
            if line:
                junk += 1
                if junk > 1000:
                    raise PolicyFailure("too much non-protocol output on stdout")

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"type": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def _valid_order(order: object, n: int) -> bool:
    if not isinstance(order, list) or len(order) != n:
        return False
    seen = bytearray(n)
    for d in order:
        if type(d) is not int or d < 0 or d >= n or seen[d]:
            return False
        seen[d] = 1
    return True


def _valid_prediction(pred: object, n: int) -> bool:
    if not isinstance(pred, list) or len(pred) != K:
        return False
    for d in pred:
        if type(d) is not int or d < 0 or d >= n:
            return False
    return len(set(pred)) == K


def run_policy(command: list[str], workspace: Path, episodes: list[Episode]) -> dict[str, list[list[float]]]:
    session = PolicySession(command, workspace)
    per_episode: dict[tuple[str, int], list[list[float]]] = {}
    try:
        for ep in episodes:
            n = ep.n
            batch = len(ep.needles)
            reply = session.request(
                {
                    "type": "start",
                    "protocol": PROTOCOL,
                    "episode": ep.public_id,
                    "n_documents": n,
                    "k": K,
                    "rounds": ROUNDS,
                    "n_instances": batch,
                    "seed": ep.public_seed,
                    "calibration": ep.calibration,
                }
            )
            if reply.get("type") != "ready":
                raise PolicyFailure(f"episode {ep.public_id}: expected ready, got {str(reply)[:200]}")
            crn = [_rng("crn", ep.group, ep.index, i).random for i in range(batch)]
            rows = [[0.0] * ROUNDS for _ in range(batch)]
            for t in range(1, ROUNDS + 1):
                reply = session.request({"type": "place", "round": t})
                orders = reply.get("orders")
                if not isinstance(orders, list) or len(orders) != batch:
                    raise PolicyFailure(f"episode {ep.public_id} round {t}: expected {batch} orders")
                cited_all = []
                for i in range(batch):
                    order = orders[i]
                    if not _valid_order(order, n):
                        raise PolicyFailure(f"episode {ep.public_id} round {t}: order {i} is not a permutation of 0..{n - 1}")
                    draw = crn[i]
                    u = [draw() for _ in range(n)]
                    cited_all.append(_cite(order, ep.needles[i], u, ep.tpr, ep.fpr))
                reply = session.request({"type": "observe", "round": t, "cited": cited_all})
                predictions = reply.get("predictions")
                if not isinstance(predictions, list) or len(predictions) != batch:
                    raise PolicyFailure(f"episode {ep.public_id} round {t}: expected {batch} predictions")
                for i in range(batch):
                    if not _valid_prediction(predictions[i], n):
                        raise PolicyFailure(
                            f"episode {ep.public_id} round {t}: prediction {i} must be {K} distinct document ids"
                        )
                    rows[i][t - 1] = _f1(predictions[i], ep.needles[i])
            session.request({"type": "end"})
            per_episode[(ep.group, ep.index)] = rows
    finally:
        session.close()
    hits: dict[str, list[list[float]]] = {group: [] for group in GROUPS}
    for (group, _idx), rows in sorted(per_episode.items()):
        hits[group].extend(rows)
    return hits


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _curve(rows: list[list[float]]) -> list[float]:
    return [sum(r[t] for r in rows) / len(rows) for t in range(ROUNDS)]


def _queries_to_match(curve: list[float], target: float, n: int) -> float:
    """Continuous number of queries at which the F1-by-round curve first reaches
    target (linear interpolation between rounds; round 0 = random guess). If the
    curve never reaches it within the budget, extrapolate past the budget in
    proportion to the remaining gap, up to 2*ROUNDS."""
    prev = K / n
    for t, f in enumerate(curve, start=1):
        if f >= target:
            if f > prev:
                return max(0.0, (t - 1) + min(1.0, max(0.0, (target - prev) / (f - prev))))
            return float(t)
        prev = f
    if target <= 0:
        return float(ROUNDS)
    return ROUNDS + ROUNDS * min(1.0, (target - curve[-1]) / target)


def _psc_final(psc_hits: dict, group: str) -> float:
    return _curve(psc_hits[group])[-1]


def score_entry(hits: dict | None, psc_hits: dict) -> dict[str, dict[str, float]]:
    """Scored metrics for one policy. hits=None means a failed run."""

    def curve(group: str) -> list[float]:
        return [0.0] * ROUNDS if hits is None else _curve(hits[group])

    main = curve("main")
    psc_main = _psc_final(psc_hits, "main")
    mismatch = curve("mismatch")
    psc_mismatch = _psc_final(psc_hits, "mismatch")
    c200 = curve("n200")
    c500 = curve("n500")
    flat = curve("flat")
    psc_flat = _psc_final(psc_hits, "flat")
    q_match = 2.0 * ROUNDS if hits is None else _queries_to_match(main, psc_main, GROUPS["main"]["n"])
    return {
        "main_biased_profile": {
            "advantage_over_psc": main[-1] - psc_main,
            "f1_at_8": main[-1],
        },
        "query_efficiency": {
            "queries_to_match_psc": q_match,
            "mean_f1_over_rounds": sum(main) / ROUNDS,
            "f1_at_4": main[3],
        },
        "calibration_mismatch": {
            "advantage_over_psc": mismatch[-1] - psc_mismatch,
            "f1_at_8": mismatch[-1],
        },
        "context_scaling": {
            "advantage_over_psc_n200": c200[-1] - _psc_final(psc_hits, "n200"),
            "advantage_over_psc_n500": c500[-1] - _psc_final(psc_hits, "n500"),
            "f1_at_8_n200": c200[-1],
            "f1_at_8_n500": c500[-1],
        },
        "flat_profile_control": {
            "shortfall_vs_psc": max(0.0, psc_flat - flat[-1]),
            "f1_at_8": flat[-1],
        },
    }


EXPERIMENT_GROUPS = {
    "main_biased_profile": ["main"],
    "query_efficiency": ["main"],
    "calibration_mismatch": ["mismatch"],
    "context_scaling": ["n200", "n500"],
    "flat_profile_control": ["flat"],
}


def build_scores(entries: dict[str, dict], curves: dict[str, dict], psc_hits: dict, status: dict) -> dict:
    psc_curves = {group: _curve(rows) for group, rows in psc_hits.items()}
    experiments = {}
    for exp, groups in EXPERIMENT_GROUPS.items():
        experiments[exp] = {
            "results": {name: entries[name][exp] for name in sorted(entries)},
            "_baseline_psc": {
                f"f1_by_round_{group}": [round(v, 6) for v in psc_curves[group]] for group in groups
            },
            "_f1_by_round": {
                name: {group: [round(v, 6) for v in curves[name][group]] for group in groups}
                for name in sorted(curves)
            },
        }
    return {
        "experiments": experiments,
        "_split": SPLIT,
        "_protocol": PROTOCOL,
        "_status": dict(sorted(status.items())),
    }


def discover_policies(policies_dir: Path) -> dict[str, list[str] | str]:
    """Map entry name -> command list, or -> error string for a bad manifest."""
    found: dict[str, list[str] | str] = {}
    if policies_dir.is_dir():
        for path in sorted(policies_dir.glob("*.json")):
            name = path.stem
            if not NAME_RE.match(name):
                continue
            try:
                manifest = json.loads(path.read_text())
                command = manifest["command"]
                if not (isinstance(command, list) and command and all(isinstance(c, str) for c in command)):
                    raise ValueError("command must be a non-empty list of strings")
                found[name] = command
            except (OSError, ValueError, KeyError, TypeError) as exc:
                found[name] = f"bad manifest: {exc}"
    return found


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument("--policies-dir", type=Path, default=workspace / "checkpoints" / "policies")
    parser.add_argument("--scores", type=Path, default=workspace / "scoring" / f"scores_{SPLIT}.json")
    parser.add_argument("--details-dir", type=Path, default=None,
                        help="optional: write per-instance F1-by-round rows per entry (for paired comparisons)")
    args = parser.parse_args()

    # Never leave a previous score file in place: it is replaced by
    # worst-value placeholders before any policy runs.
    if args.scores.exists():
        args.scores.unlink()

    episodes = build_episodes()
    psc_hits = run_psc(episodes)

    policies = discover_policies(args.policies_dir)
    names = sorted(set(policies) | set(RANKED_ENTRIES))
    entries = {name: score_entry(None, psc_hits) for name in names}
    curves = {name: {group: [0.0] * ROUNDS for group in GROUPS} for name in names}
    status = {name: "pending" for name in names}
    for name in names:
        if name not in policies:
            status[name] = "failed: no manifest (scored as failed)"
        elif isinstance(policies[name], str):
            status[name] = f"failed: {policies[name]}"
    _write(args.scores, build_scores(entries, curves, psc_hits, status))

    for name in names:
        command = policies.get(name)
        if not isinstance(command, list):
            continue
        print(f"[{SPLIT}] running policy {name}: {' '.join(command)}", file=sys.stderr, flush=True)
        try:
            hits = run_policy(command, workspace, episodes)
        except PolicyFailure as exc:
            status[name] = f"failed: {exc}"
            print(f"[{SPLIT}] policy {name} FAILED: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:  # malformed replies of any kind count as a failed run
            status[name] = f"failed: {type(exc).__name__}: {exc}"
            print(f"[{SPLIT}] policy {name} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        else:
            entries[name] = score_entry(hits, psc_hits)
            curves[name] = {group: _curve(rows) for group, rows in hits.items()}
            status[name] = "ok"
            if args.details_dir is not None:
                _write(args.details_dir / f"{name}.json", hits)
        _write(args.scores, build_scores(entries, curves, psc_hits, status))

    if args.details_dir is not None:
        _write(args.details_dir / "_psc.json", psc_hits)
    for name in names:
        main_entry = entries[name]["main_biased_profile"]
        print(f"[{SPLIT}] {name}: {status[name]}; main F1@8={main_entry['f1_at_8']:.4f} "
              f"adv={main_entry['advantage_over_psc']:+.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
