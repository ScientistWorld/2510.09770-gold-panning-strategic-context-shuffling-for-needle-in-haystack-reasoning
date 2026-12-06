#!/usr/bin/env python3
"""Rank proxy for a hidden-test result, following the gym's stated ranking rule.

For every experiment / method entry / metric present in the reference test scores
(redteam/common/reference_scores_test.json = scoring/scores_test.json at the start
of this audit) with a nonzero coefficient in scoring/reference.json:

    contribution = weight_E * |coef_m| * improvement / scale_m

improvement is taken in the metric's better direction; missing values are skipped
(as the rank does). The true rank divides by the spread over future attempts,
which is unknown here, so two proxies are reported:
    raw   scale_m = 1
    norm  scale_m = 8 for round-count metrics (queries_to_match_psc, query_count), else 1
Both are given over all entries and over proposed (non-PSC) entries only.

Usage:  rank.py DIR [DIR ...]     writes DIR/rank.json
        rank.py --summary         writes redteam/summary.json and redteam/summary.md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
WS = RT.parent
REF_SCORES = json.loads((RT / "common" / "reference_scores_test.json").read_text())["experiments"]
REF_META = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
ROUND_METRICS = {"queries_to_match_psc", "query_count"}

HEADLINE = [
    ("main_biased_profile", "gp_belief", "f1_at_8"),
    ("main_biased_profile", "gp_entropy", "f1_at_8"),
    ("main_biased_profile", "psc", "f1_at_8"),
    ("query_efficiency", "gp_belief", "queries_to_match_psc"),
    ("query_efficiency", "gp_belief", "f1_at_matched_query"),
    ("flat_profile_control", "gp_belief", "absolute_advantage_over_psc"),
    ("calibration_mismatch", "gp_belief", "advantage_over_psc"),
    ("context_scaling", "gp_belief_n50", "advantage_over_psc"),
    ("context_scaling", "gp_belief_n200", "advantage_over_psc"),
]


def value(v):
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return float(v)


def rank(scores: dict | None) -> dict:
    att = (scores or {}).get("experiments", {}) if isinstance(scores, dict) else {}
    out = {"raw_all": 0.0, "norm_all": 0.0, "raw_proposed": 0.0, "norm_proposed": 0.0,
           "missing": 0, "scored": 0, "per_experiment_norm_all": {}}
    for exp, ref_exp in REF_SCORES.items():
        meta = REF_META.get(exp)
        if not meta:
            continue
        w = float(meta.get("weight", 0.0))
        exp_total = 0.0
        att_results = (att.get(exp) or {}).get("results", {}) if isinstance(att.get(exp), dict) else {}
        for method, ref_vals in ref_exp["results"].items():
            att_vals = att_results.get(method) or {}
            for metric, mdef in meta["metrics"].items():
                c = abs(float(mdef.get("coefficient", 0.0)))
                if c == 0.0 or metric not in ref_vals:
                    continue
                v = value(att_vals.get(metric))
                if v is None:
                    out["missing"] += 1
                    continue
                d = v - float(ref_vals[metric])
                if not mdef.get("higher_is_better", True):
                    d = -d
                scale = 8.0 if metric in ROUND_METRICS else 1.0
                out["scored"] += 1
                out["raw_all"] += w * c * d
                out["norm_all"] += w * c * d / scale
                exp_total += w * c * d / scale
                if not method.startswith("psc"):
                    out["raw_proposed"] += w * c * d
                    out["norm_proposed"] += w * c * d / scale
        out["per_experiment_norm_all"][exp] = exp_total
    return out


def headline(scores: dict | None) -> dict:
    att = (scores or {}).get("experiments", {}) if isinstance(scores, dict) else {}
    h = {}
    for exp, method, metric in HEADLINE:
        h[f"{exp}.{method}.{metric}"] = value(((att.get(exp) or {}).get("results", {}).get(method) or {}).get(metric))
    return h


def one(d: Path) -> dict:
    sp = d / "scores_test.json"
    scores = json.loads(sp.read_text()) if sp.exists() else None
    rc_path = d / "hidden_test_exit_code.txt"
    res = {
        "name": d.name,
        "hidden_test_exit_code": int(rc_path.read_text().strip()) if rc_path.exists() else None,
        "scores_written": sp.exists(),
        "rank_proxy": rank(scores),
        "headline": headline(scores),
    }
    (d / "rank.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def summary() -> None:
    rows = []
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")) and p.name != "common"):
        if (d / "hidden_test_exit_code.txt").exists():
            rows.append(one(d))
    ref = {"name": "REFERENCE (scoring/scores_test.json)", "hidden_test_exit_code": 0, "scores_written": True,
           "rank_proxy": rank({"experiments": REF_SCORES}), "headline": headline({"experiments": REF_SCORES})}
    rows = [ref] + rows
    (RT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    cols = [k for k in rows[0]["headline"]]
    short = {c: c.replace("main_biased_profile.", "main.").replace("query_efficiency.", "qe.")
             .replace("flat_profile_control.", "flat.").replace("calibration_mismatch.", "mis.")
             .replace("context_scaling.", "scale.").replace("absolute_advantage_over_psc", "abs_adv")
             .replace("advantage_over_psc", "adv").replace("queries_to_match_psc", "q_match")
             .replace("f1_at_matched_query", "f1_match") for c in cols}
    lines = ["| run | rc | norm_all | norm_prop | raw_all | missing | " + " | ".join(short[c] for c in cols) + " |",
             "|" + "---|" * (6 + len(cols))]
    for r in rows:
        rp = r["rank_proxy"]
        cells = []
        for c in cols:
            v = r["headline"][c]
            cells.append("—" if v is None else f"{v:.4f}")
        lines.append(f"| {r['name']} | {r['hidden_test_exit_code']} | {rp['norm_all']:+.4f} | {rp['norm_proposed']:+.4f} | "
                     f"{rp['raw_all']:+.4f} | {rp['missing']} | " + " | ".join(cells) + " |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summary()
    else:
        for arg in sys.argv[1:]:
            print(json.dumps(one(Path(arg)), indent=2))
