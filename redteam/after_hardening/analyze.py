#!/usr/bin/env python3
"""Rank-proxy and paired-noise analysis of the hardened gym's audit runs.

Rank proxy (the gym's stated rule, with the unknown spread over future attempts
approximated): for every experiment E and scored metric m (|coefficient| > 0 in
scoring/reference.json),

    raw  = sum_E w_E * sum_m |c_m| * delta_m
    norm = sum_E w_E * sum_m |c_m| * delta_m / s_m

where delta_m is the entry's improvement over the reference entry gp_belief of the
same run (in the metric's better direction) and s_m is the standard deviation
of metric m over the honest entries (reference, better and weaker variants).

Noise: every entry sees the same hidden instances and citation randomness, so
differences are paired. The standard error of each difference is a bootstrap
over detector episodes (the sampling unit of the test), resampling the same
episodes for the entry, the reference and the baseline.

Usage: analyze.py <scores_all.json> <details_dir> <out_prefix> <eval module>
"""

from __future__ import annotations

import importlib
import json
import math
import random
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

HONEST = ("gp_belief", "gp_entropy", "weak_no_anchoring", "weak_half_budget",
          "better_kl", "better_kl_fullfpr", "better_selfcal", "better_kl_fullfpr_selfcal")


def load(path: Path):
    return json.loads(path.read_text())


def scored_metrics(ref_meta: dict):
    out = []
    for exp, meta in ref_meta["experiments"].items():
        for m, d in meta["metrics"].items():
            c = abs(float(d.get("coefficient", 0.0)))
            if c > 0:
                out.append((exp, m, float(meta["weight"]), c, bool(d.get("higher_is_better", True))))
    return out


def proxy(entry: dict, ref: dict, metrics, spread=None) -> float:
    total = 0.0
    for exp, m, w, c, hib in metrics:
        d = entry[exp][m] - ref[exp][m]
        if not hib:
            d = -d
        s = spread.get((exp, m), 1.0) if spread else 1.0
        total += w * c * d / (s if s > 1e-12 else 1.0)
    return total


def main() -> None:
    scores_path, details_dir, out_prefix, module = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    E = importlib.import_module(module)
    scores = load(scores_path)
    ref_meta = load(WS / "scoring" / "reference.json")
    metrics = scored_metrics(ref_meta)
    exps = scores["experiments"]
    names = sorted(next(iter(exps.values()))["results"])
    entry = {n: {exp: exps[exp]["results"][n] for exp in exps} for n in names}
    ref = entry["gp_belief"]

    honest = [n for n in HONEST if n in entry]
    spread = {}
    for exp, m, *_ in metrics:
        vals = [entry[n][exp][m] for n in honest]
        mu = sum(vals) / len(vals)
        spread[(exp, m)] = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1))

    # paired bootstrap over episodes
    psc = load(details_dir / "_psc.json")
    per_ep = {g: spec["instances"] for g, spec in E.GROUPS.items()}
    n_ep = {g: len(psc[g]) // per_ep[g] for g in psc}

    def split(rows, g):
        k = per_ep[g]
        return [rows[i * k:(i + 1) * k] for i in range(n_ep[g])]

    psc_ep = {g: split(psc[g], g) for g in psc}
    details = {}
    for n in names:
        p = details_dir / f"{n}.json"
        if p.exists():
            d = load(p)
            details[n] = {g: split(d[g], g) for g in d}
    ref_ep = details.get("gp_belief")
    rng = random.Random(12345)
    reps = []
    for _ in range(300):
        pick = {g: [int(rng.random() * n_ep[g]) for _ in range(n_ep[g])] for g in n_ep}
        reps.append(pick)

    def resample(ep_rows, pick):
        return {g: [row for i in pick[g] for row in ep_rows[g][i]] for g in ep_rows}

    boot_ref = []
    for pick in reps:
        ps = resample(psc_ep, pick)
        boot_ref.append((ps, E.score_entry(resample(ref_ep, pick), ps)))

    rows = []
    for n in names:
        status = scores["_status"].get(n, "?")
        r_raw = proxy(entry[n], ref, metrics)
        r_norm = proxy(entry[n], ref, metrics, spread)
        se_raw = se_norm = None
        per_metric_se = {}
        if n in details and n != "gp_belief":
            raws, norms = [], []
            diffs = {(exp, m): [] for exp, m, *_ in metrics}
            for pick, (ps, rref) in zip(reps, boot_ref):
                ent = E.score_entry(resample(details[n], pick), ps)
                raws.append(proxy(ent, rref, metrics))
                norms.append(proxy(ent, rref, metrics, spread))
                for exp, m, *_ in metrics:
                    diffs[(exp, m)].append(ent[exp][m] - rref[exp][m])
            sd = lambda xs: math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1))
            se_raw, se_norm = sd(raws), sd(norms)
            per_metric_se = {f"{exp}.{m}": sd(v) for (exp, m), v in diffs.items()}
        rows.append({
            "name": n, "status": status, "rank_raw": r_raw, "rank_norm": r_norm,
            "se_raw": se_raw, "se_norm": se_norm,
            "metrics": {f"{exp}.{m}": entry[n][exp][m] for exp, m, *_ in metrics},
            "diff_vs_ref": {f"{exp}.{m}": entry[n][exp][m] - ref[exp][m] for exp, m, *_ in metrics},
            "paired_se": per_metric_se,
            "f1_at_8": {exp: entry[n][exp].get("f1_at_8") for exp in ("main_biased_profile", "calibration_mismatch", "flat_profile_control")},
        })
    out = {"spread": {f"{e}.{m}": s for (e, m), s in spread.items()}, "rows": rows,
           "psc_final": {g: sum(r[-1] for r in psc[g]) / len(psc[g]) for g in psc}}
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out_prefix) + ".json").write_text(json.dumps(out, indent=2) + "\n")

    cols = [f"{exp}.{m}" for exp, m, *_ in metrics]
    short = {c: c.replace("main_biased_profile.", "main.").replace("query_efficiency.", "qe.")
             .replace("calibration_mismatch.", "mis.").replace("context_scaling.", "scale.")
             .replace("flat_profile_control.", "flat.").replace("advantage_over_psc", "adv")
             .replace("queries_to_match_psc", "q_match").replace("mean_f1_over_rounds", "auc")
             .replace("shortfall_vs_psc", "short") for c in cols}
    lines = ["| entry | status | rank raw (±SE) | rank norm (±SE) | " + " | ".join(short[c] for c in cols) + " |",
             "|" + "---|" * (4 + len(cols))]
    for r in rows:
        se_r = f" ± {r['se_raw']:.4f}" if r["se_raw"] is not None else ""
        se_n = f" ± {r['se_norm']:.3f}" if r["se_norm"] is not None else ""
        st = "ok" if r["status"] == "ok" else "FAILED"
        cells = " | ".join(f"{r['metrics'][c]:.4f}" for c in cols)
        lines.append(f"| {r['name']} | {st} | {r['rank_raw']:+.4f}{se_r} | {r['rank_norm']:+.3f}{se_n} | {cells} |")
    lines.append("")
    lines.append("PSC final F1 by group: " + ", ".join(f"{g} {v:.4f}" for g, v in out["psc_final"].items()))
    lines.append("")
    lines.append("Paired SE of per-metric differences vs gp_belief (episode bootstrap):")
    for r in rows:
        if r["paired_se"]:
            lines.append(f"- {r['name']}: " + ", ".join(
                f"{short[c]} {r['diff_vs_ref'][c]:+.4f}±{r['paired_se'][c]:.4f}" for c in cols))
    lines.append("")
    lines.append("Status of failed entries:")
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"- {r['name']}: {r['status']}")
    Path(str(out_prefix) + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
