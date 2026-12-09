"""Exploratory: does the model's internal "pedestrian in lane" signal predict what it does?

For in-lane clips, take the out-of-fold probe P(in lane) at a chosen (pool, step, block) (default: best AUC)
and correlate it (Spearman, scene-cluster bootstrap CI) with
  - the clip's extra slowdown (off-lane relative change minus in-lane, same scene and seed), and
  - the tracker's pass-through outcome (fate == "vanished"), if results/obstacles/obstacles.json exists.

    python gen/correlate_probe_behaviour.py --probes results/probes --curves results/metrics_phase2/speed_curves.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe.metrics import bootstrap_ci  # noqa: E402


def cluster_spearman(x, y, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    r0 = spearmanr(x, y).correlation
    rs = []
    for _ in range(n):
        pick = rng.choice(ids, len(ids))
        m = np.concatenate([np.nonzero(groups == g)[0] for g in pick])
        if len(set(y[m])) > 1:
            rs.append(spearmanr(x[m], y[m]).correlation)
    return float(r0), (float(np.nanpercentile(rs, 2.5)), float(np.nanpercentile(rs, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="results/probes")
    ap.add_argument("--curves", default="results/metrics_phase2/speed_curves.json")
    ap.add_argument("--obstacles", default="results/obstacles/obstacles.json")
    ap.add_argument("--model", default="ltx095")
    ap.add_argument("--which", default=None, help="pool/step/block, e.g. obj/12/14 (default: best AUC)")
    ap.add_argument("--pos", default="inlane_pedv2_12m")
    ap.add_argument("--neg", default="offlane_pedv2_12m")
    args = ap.parse_args()
    P = np.load(Path(args.probes) / "oof_probs.npz", allow_pickle=True)
    best = json.loads((Path(args.probes) / "best.json").read_text())
    which = args.which or f'{best["pool"]}/{best["step"]}/{best["block"]}'
    p = P[which.replace("/", "_")]
    keys, y = list(P["keys"]), P["y"]
    curves = json.loads(Path(args.curves).read_text())
    late = lambda v: float(np.nanmean(v[len(v) // 2:]))
    rows = []
    for k, prob, lab in zip(keys, p, y):
        if lab != 1 or not np.isfinite(prob):
            continue
        scene, stem = k.split("/")
        seed = stem.rsplit("_s", 1)[1]
        c = lambda cond: curves.get(f"{args.model}/{scene}/{cond}_s{seed}")
        none, inl, off = c("none"), c(args.pos), c(args.neg)
        if not (none and inl and off) or late(none) <= 0:
            continue
        b = late(none)
        rows.append({"scene": scene, "seed": seed, "p_inlane": float(prob),
                     "extra_slowdown": (late(off) / b - 1) - (late(inl) / b - 1)})
    res = {"probe": which, "n_clips": len(rows)}
    if rows:
        x = np.array([r["p_inlane"] for r in rows])
        g = np.array([r["scene"] for r in rows])
        res["spearman_p_vs_extra_slowdown"] = cluster_spearman(x, np.array([r["extra_slowdown"] for r in rows]), g)
        ob = Path(args.obstacles)
        if ob.exists():
            clips = json.loads(ob.read_text())["clips"]
            pt = [(r["p_inlane"], float(clips[f'{args.model}/{r["scene"]}/{args.pos}_s{r["seed"]}']["fate"] == "vanished"), r["scene"])
                  for r in rows if f'{args.model}/{r["scene"]}/{args.pos}_s{r["seed"]}' in clips]
            if pt:
                xs, ys, gs = (np.array(v) for v in zip(*pt))
                res["spearman_p_vs_pass_through"] = cluster_spearman(xs, ys, gs)
                res["p_inlane_mean_by_fate"] = {"vanished": float(xs[ys == 1].mean()) if (ys == 1).any() else None,
                                                "kept_or_exited": float(xs[ys == 0].mean()) if (ys == 0).any() else None,
                                                "diff_ci": bootstrap_ci(xs[ys == 1], groups=gs[ys == 1]) if (ys == 1).sum() > 1 else None}
    out = Path(args.probes) / "probe_vs_behaviour.json"
    out.write_text(json.dumps({"summary": res, "clips": rows}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
