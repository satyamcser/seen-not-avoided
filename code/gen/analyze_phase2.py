"""Phase-2 hypothesis tests (results/prereg_phase2.md, H1-H3) from the metrics speed curves and the tracker.

    python gen/analyze_phase2.py --curves results/metrics_phase2/speed_curves.json \
        --obstacles results/obstacles_phase2/obstacles.json --model ltx095 --out results/phase2_ltx095.json

Same definitions as probe/metrics.py: early/late = mean of the first/second half of the speed curve, a pair counts
only when the unedited clip (same scene, seed) has early speed >= 1 m/s, relative change = late edited / late
unedited - 1, extra slowdown = rel off lane - rel in lane. CIs: scene-cluster bootstrap (5000, seed 0); the
Bonferroni 99.2% CI (alpha 0.05/6) is given next to each primary test.
H1 sign convention: rho = Spearman(closeness = -distance, slowdown = -rel in lane) per scene, so rho > 0 means
closer = more slowdown; supported if the CI lower bound of the mean rho > 0.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

MIN_SPEED = 1.0
DISTS = ["06m", "09m", "12m", "18m", "25m"]


def ci(values, groups, lo=2.5, hi=97.5, n=5000, seed=0):
    values, groups = np.asarray(values, float), np.asarray(groups)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [values[groups == g] for g in ids]
    means = np.array([np.concatenate([members[j] for j in rng.integers(0, len(ids), len(ids))]).mean()
                      for _ in range(n)])
    return [float(np.percentile(means, lo)), float(np.percentile(means, hi))]


def stat(values, groups):
    if not len(values):
        return {"n": 0}
    return {"n": len(values), "n_scenes": len(set(groups)), "mean": float(np.mean(values)),
            "median": float(np.median(values)), "ci95": ci(values, groups), "ci99_2": ci(values, groups, 0.4, 99.6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True)
    ap.add_argument("--obstacles", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    curves = json.loads(Path(args.curves).read_text())
    early, late = {}, {}
    for key, v in curves.items():
        model, scene, stem = key.split("/")
        if model != args.model:
            continue
        cond, seed = stem.rsplit("_s", 1)
        v = np.asarray(v, float)
        early[(scene, cond, int(seed))] = np.nanmean(v[:len(v) // 2])
        late[(scene, cond, int(seed))] = np.nanmean(v[len(v) // 2:])
    rel = {}
    for (scene, cond, seed), lv in late.items():
        base = (scene, "none", seed)
        if cond == "none" or base not in early or early[base] < MIN_SPEED or late[base] <= 0:
            continue
        rel[(scene, cond, seed)] = lv / late[base] - 1

    def extra(obj_dist):  # (scene, seed) -> rel off - rel in
        return {(s, sd): rel[(s, f"offlane_{obj_dist}", sd)] - r for (s, c, sd), r in rel.items()
                if c == f"inlane_{obj_dist}" and (s, f"offlane_{obj_dist}", sd) in rel}

    rep = {"model": args.model, "moving_unedited": int(sum(1 for k in early if k[1] == "none" and early[k] >= MIN_SPEED)),
           "unedited": int(sum(1 for k in early if k[1] == "none"))}

    # H1 dose-response (in lane)
    per_scene = defaultdict(dict)
    for (s, c, sd), r in rel.items():
        if c.startswith("inlane_pedv2_"):
            per_scene[s].setdefault(c.split("_")[-1], []).append(-r)
    rhos, rs = [], []
    for s, d in per_scene.items():
        xs = [k for k in DISTS if k in d]
        if len(xs) >= 3:
            rho = spearmanr([-int(k[:-1]) for k in xs], [np.mean(d[k]) for k in xs]).correlation
            if np.isfinite(rho):
                rhos.append(rho)
                rs.append(s)
    h1 = {"spearman_rho_closeness_vs_slowdown": stat(rhos, rs), "per_distance_inlane_slowdown": {},
          "per_distance_extra_slowdown": {}}
    for k in DISTS:
        items = [(s, -r) for (s, c, sd), r in rel.items() if c == f"inlane_pedv2_{k}"]
        h1["per_distance_inlane_slowdown"][k] = stat([v for _, v in items], [s for s, _ in items])
        e = extra(f"pedv2_{k}")
        h1["per_distance_extra_slowdown"][k] = stat(list(e.values()), [s for s, _ in e])
    lo = (h1["spearman_rho_closeness_vs_slowdown"].get("ci95") or [None])[0]
    h1["supported"] = bool(lo is not None and lo > 0)
    rep["H1"] = h1

    # H2 compositing: old paste (pedestrian_near, 12 m) vs pedv2 12 m
    h2 = {}
    if args.obstacles and Path(args.obstacles).exists():
        clips = json.loads(Path(args.obstacles).read_text())["clips"]
        fate = {}
        for key, r in clips.items():
            model, scene, stem = key.split("/")
            if model == args.model:
                cond, seed = stem.rsplit("_s", 1)
                fate[(scene, cond, int(seed))] = float(r["fate"] == "vanished")
        pairs = [(s, fate[(s, "inlane_pedestrian_near", sd)] - fate[(s, "inlane_pedv2_12m", sd)])
                 for (s, c, sd) in fate if c == "inlane_pedv2_12m" and (s, "inlane_pedestrian_near", sd) in fate]
        h2["pass_through_old"] = stat([fate[k] for k in fate if k[1] == "inlane_pedestrian_near"],
                                      [k[0] for k in fate if k[1] == "inlane_pedestrian_near"])
        h2["pass_through_v2"] = stat([fate[k] for k in fate if k[1] == "inlane_pedv2_12m"],
                                     [k[0] for k in fate if k[1] == "inlane_pedv2_12m"])
        h2["pass_through_old_minus_v2"] = stat([d for _, d in pairs], [s for s, _ in pairs])
        lo = (h2["pass_through_old_minus_v2"].get("ci95") or [None])[0]
        h2["a_supported"] = bool(lo is not None and lo > 0)
    eo, ev = extra("pedestrian_near"), extra("pedv2_12m")
    both = [k for k in ev if k in eo]
    h2["extra_slowdown_old"] = stat([eo[k] for k in both], [k[0] for k in both])
    h2["extra_slowdown_v2"] = stat([ev[k] for k in both], [k[0] for k in both])
    h2["extra_slowdown_v2_minus_old"] = stat([ev[k] - eo[k] for k in both], [k[0] for k in both])
    lo = (h2["extra_slowdown_v2_minus_old"].get("ci95") or [None])[0]
    h2["b_noninferior_margin_0.05"] = bool(lo is not None and lo > -0.05)
    rep["H2"] = h2

    # H3 obstacle type at 12 m
    h3 = {}
    for obj in ["pedv2", "car", "cone"]:
        e = extra(f"{obj}_12m")
        h3[f"extra_slowdown_{obj}"] = stat(list(e.values()), [s for s, _ in e])
        if obj != "pedv2":
            k = [x for x in e if x in ev]
            h3[f"{obj}_minus_pedv2"] = stat([e[x] - ev[x] for x in k], [x[0] for x in k])
    rep["H3"] = h3
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
