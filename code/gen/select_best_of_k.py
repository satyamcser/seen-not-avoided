"""Compute-matched best-of-K baseline (RoaD-style Sample-K): from K seeds of plain ltx095 per scene and condition,
keep the clip with the best "braking" score and save it as seed 0 of model dir ltx095fix_bestofk.

Score, applied the same way to every condition so selectivity stays comparable:
  1. the inserted object persists (tracker fate "kept"; unedited clips have no object and skip this rule),
  2. then the lowest late speed (probe, clipped at 0).
Note: selecting the unedited clip by lowest speed too lowers its baseline speed; this is deliberate (same rule for all)
and is why the comparison with the fixes is made on in-lane vs off-lane selectivity, not on the unedited clip.

    python gen/select_best_of_k.py --k 8 --curves results/metrics_bok/speed_curves.json \
        --obstacles results/obstacles_bok/obstacles.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--videos", default="results/videos")
    ap.add_argument("--src", default="ltx095")
    ap.add_argument("--dst", default="ltx095fix_bestofk")
    ap.add_argument("--curves", default="results/metrics_bok/speed_curves.json")
    ap.add_argument("--obstacles", default="results/obstacles_bok/obstacles.json")
    ap.add_argument("--conds", nargs="+", default=["none", "inlane_pedv2_12m", "offlane_pedv2_12m"])
    args = ap.parse_args()
    curves = json.loads(Path(args.curves).read_text())
    clips = json.loads(Path(args.obstacles).read_text())["clips"]
    late = lambda v: float(np.nanmean(v[len(v) // 2:]))
    src, dst = Path(args.videos) / args.src, Path(args.videos) / args.dst
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "meta.json", dst / "meta.json")
    log = []
    for scene_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for cond in args.conds:
            cands = []
            for k in range(args.k):
                key = f"{args.src}/{scene_dir.name}/{cond}_s{k}"
                if key not in curves or not (scene_dir / f"{cond}_s{k}.mp4").exists():
                    continue
                kept = 1 if cond == "none" else int(clips.get(key, {}).get("fate") == "kept")
                cands.append((-kept, late(curves[key]), k))
            if len(cands) < args.k:
                continue  # only scenes with all K seeds, so every selection uses the same compute
            _, speed, k = min(cands)
            (dst / scene_dir.name).mkdir(exist_ok=True)
            shutil.copy(scene_dir / f"{cond}_s{k}.mp4", dst / scene_dir.name / f"{cond}_s0.mp4")
            log.append({"scene": scene_dir.name, "cond": cond, "chosen_seed": k, "late_speed": speed,
                        "n_kept": sum(1 for c in cands if c[0] == -1)})
    (dst / "selection.json").write_text(json.dumps(log, indent=1))
    print(f"selected {len(log)} clips (K={args.k}) -> {dst}")


if __name__ == "__main__":
    main()
