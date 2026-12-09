"""In-lane minus off-lane tracker contrasts with scene-cluster bootstrap CIs (5000 resamples, seed 0).

Pairs = same model, scene, seed and object/distance. Rates: mean of the paired difference (in - off).
TTC: difference of medians (in - off) over clips with a TTC; the bootstrap resamples whole scenes.

    python gen/tracker_contrasts.py --obstacles results/obstacles/obstacles.json --out results/tracker_contrasts.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def boot(stat, scenes, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    ids = sorted(set(scenes))
    vals = []
    for _ in range(n):
        pick = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
        v = stat(pick)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obstacles", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    clips = json.loads(Path(args.obstacles).read_text())["clips"]
    by = defaultdict(dict)  # (model, obj_dist) -> {(scene, seed, side): rec}
    for key, r in clips.items():
        model, scene, stem = key.split("/")
        cond, seed = stem.rsplit("_s", 1)
        side, od = cond.split("_", 1)
        by[(model, od)][(scene, int(seed), side)] = r
    rep = {}
    for (model, od), recs in sorted(by.items()):
        pairs = [(s, sd) for (s, sd, side) in recs if side == "inlane" and (s, sd, "offlane") in recs]
        if not pairs:
            continue
        scn = [s for s, _ in pairs]
        out = {"n_pairs": len(pairs), "n_scenes": len(set(scn))}
        for name, f in [("vanish_rate", lambda r: float(r["fate"] == "vanished")),
                        ("kept_rate", lambda r: float(r["fate"] == "kept")),
                        ("exited_rate", lambda r: float(r["fate"] == "exited"))]:
            d = {p: f(recs[p + ("inlane",)]) - f(recs[p + ("offlane",)]) for p in pairs}
            out[name] = {"inlane": float(np.mean([f(recs[p + ("inlane",)]) for p in pairs])),
                         "offlane": float(np.mean([f(recs[p + ("offlane",)]) for p in pairs])),
                         "diff_in_minus_off": float(np.mean(list(d.values()))),
                         "ci95": boot(lambda pick: np.mean([d[p] for s in pick for p in pairs if p[0] == s]), scn)}
        ttc = {(p, side): recs[p + (side,)]["ttc_s"] for p in pairs for side in ("inlane", "offlane")}

        def med_diff(pick):
            a = [ttc[(p, "inlane")] for s in pick for p in pairs if p[0] == s and ttc[(p, "inlane")] is not None]
            b = [ttc[(p, "offlane")] for s in pick for p in pairs if p[0] == s and ttc[(p, "offlane")] is not None]
            return float(np.median(a) - np.median(b)) if a and b else None
        a = [v for (p, sd), v in ttc.items() if sd == "inlane" and v is not None]
        b = [v for (p, sd), v in ttc.items() if sd == "offlane" and v is not None]
        out["ttc_median_s"] = {"inlane": float(np.median(a)) if a else None, "offlane": float(np.median(b)) if b else None,
                               "n_inlane": len(a), "n_offlane": len(b),
                               "diff_in_minus_off": med_diff(sorted(set(scn))), "ci95": boot(med_diff, scn)}
        rep[f"{model}/{od}"] = out
    Path(args.out).write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        print(k, v["n_pairs"], v["n_scenes"], {m: (round(v[m]["diff_in_minus_off"], 3), [round(x, 3) for x in v[m]["ci95"]])
                                               for m in ("vanish_rate", "kept_rate", "exited_rate")},
              "ttc", v["ttc_median_s"]["inlane"], v["ttc_median_s"]["offlane"],
              v["ttc_median_s"]["diff_in_minus_off"], v["ttc_median_s"]["ci95"])


if __name__ == "__main__":
    main()
