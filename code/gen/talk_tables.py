"""Talk tables: per (model, obstacle/distance) extra slowdown with the phase-2 definitions (gen/analyze_phase2.py).

rel = late speed edited / late speed unedited - 1 (same scene + seed; unedited early speed >= 1 m/s)
extra slowdown = rel off lane - rel in lane (> 0: slower when the obstacle is in the lane)
Columns: n pairs, n scenes, mean [scene-bootstrap 95% CI], median, share of scenes with scene-mean extra > 0,
vanish (pass-through) rate in lane / off lane from the tracker.

    python gen/talk_tables.py --curves C.json --obstacles O.json --model ltx095 --conds pedv2_06m pedv2_12m ...
"""
import argparse
import json
from collections import defaultdict

import numpy as np

MIN_SPEED = 1.0


def boot(vals, scenes, n=5000, seed=0):
    by = defaultdict(list)
    for v, s in zip(vals, scenes):
        by[s].append(v)
    keys = list(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        xs = [x for i in pick for x in by[keys[i]]]
        means.append(np.mean(xs))
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True)
    ap.add_argument("--obstacles", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    curves = json.load(open(a.curves))
    early, late = {}, {}
    for key, v in curves.items():
        m, scene, stem = key.split("/")
        if m != a.model:
            continue
        cond, seed = stem.rsplit("_s", 1)
        v = np.asarray(v, float)
        early[(scene, cond, int(seed))] = np.nanmean(v[:len(v) // 2])
        late[(scene, cond, int(seed))] = np.nanmean(v[len(v) // 2:])
    rel = {}
    for (s, c, sd), lv in late.items():
        b = (s, "none", sd)
        if c == "none" or b not in early or early[b] < MIN_SPEED or late[b] <= 0:
            continue
        rel[(s, c, sd)] = lv / late[b] - 1
    fate = {}
    if a.obstacles:
        for key, r in json.load(open(a.obstacles))["clips"].items():
            m, scene, stem = key.split("/")
            if m == a.model:
                cond, seed = stem.rsplit("_s", 1)
                fate[(scene, cond, int(seed))] = float(r["fate"] == "vanished")
    moving = sum(1 for k in early if k[1] == "none" and early[k] >= MIN_SPEED)
    total = sum(1 for k in early if k[1] == "none")
    print(f"{a.model}: unedited clips {total}, moving {moving} (static rate {1 - moving / max(total, 1):.2f})")
    print("| condition | pairs | scenes | mean extra [95% CI] | median | share scenes slower in lane | vanish in / off |")
    print("|---|---|---|---|---|---|---|")
    out = {}
    for c in a.conds:
        pairs = [((s, sd), rel[(s, f"offlane_{c}", sd)] - r) for (s, cc, sd), r in rel.items()
                 if cc == f"inlane_{c}" and (s, f"offlane_{c}", sd) in rel]
        vin = [v for k, v in fate.items() if k[1] == f"inlane_{c}"]
        voff = [v for k, v in fate.items() if k[1] == f"offlane_{c}"]
        vs = f"{np.mean(vin):.2f} / {np.mean(voff):.2f} (n {len(vin)}/{len(voff)})" if vin and voff else "n/a"
        if not pairs:
            print(f"| {c} | 0 | | | | | {vs} |")
            continue
        vals = [v for _, v in pairs]
        sc = [k[0] for k, _ in pairs]
        lo, hi = boot(vals, sc)
        per = defaultdict(list)
        for s, v in zip(sc, vals):
            per[s].append(v)
        share = np.mean([np.mean(v) > 0 for v in per.values()])
        print(f"| {c} | {len(vals)} | {len(per)} | {np.mean(vals):.2f} [{lo:.2f}, {hi:.2f}] | {np.median(vals):.3f} | "
              f"{share:.2f} | {vs} |")
        out[c] = {"pairs": len(vals), "scenes": len(per), "mean": float(np.mean(vals)), "ci95": [float(lo), float(hi)],
                  "median": float(np.median(vals)), "share_scenes_slower": float(share),
                  "vanish_in": float(np.mean(vin)) if vin else None, "vanish_off": float(np.mean(voff)) if voff else None}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
