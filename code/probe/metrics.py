"""Braking response rate, selectivity and the seed noise floor from generated clips.

Expected layout (written by gen/generate.py):
    <videos>/<model>/<scene>/<condition>_s<seed>.mp4   and   <videos>/<model>/meta.json (fps)
where <condition> is "none" or e.g. "inlane_pedestrian_near" (names from manifest.json).

Usage:
    python -m probe.metrics --videos results/videos --manifest data/interventions/manifest.json \
        --scenes results/candidates/pilot_scenes.json --scale <scale_all from the 6 Hz validation summary.json> \
        --out results/metrics

Speed is the v2 road-band fit (flow_speed.speed_proxy_fit). Every clip of a scene ignores the same
pixels: the union of all inserted-object boxes of that scene (enlarged), so conditions are measured
on identical road regions. Clips are subsampled to <= 12 fps (the validated range).
A pair only counts when the unedited clip actually drives (early speed >= --min-speed); the share of
clips where the model leaves the car standing still is reported separately.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from probe.flow_speed import read_frames, smooth, speed_proxy_fit

NATIVE_W, NATIVE_H = 1600, 900  # nuScenes CAM_FRONT


def object_exclusion(shape, box, grow: float = 2.0):
    """Mask out the inserted object's starting box (enlarged) so it does not pollute road flow."""
    h, w = shape
    x_c, y_b, h_px = (v * w / NATIVE_W for v in box)
    m = np.zeros((h, w), np.uint8)
    half_w, top = h_px * 0.4 * grow, y_b - h_px * grow
    m[int(max(0, top)):int(min(h, y_b + h_px * 0.3)), int(max(0, x_c - half_w)):int(min(w, x_c + half_w))] = 1
    return m


def clip_speed(path: Path, scale: float, fps: float, horizon_frac: float, focal_frac: float, boxes):
    """Speed in m/s for each frame pair (after subsampling), and the effective frame rate."""
    frames = read_frames(str(path), aspect=NATIVE_H / NATIVE_W)
    stride = max(1, int(round(fps / 12)))
    frames = frames[::stride]
    excl = None
    if boxes:
        m = np.zeros(frames[0].shape, np.uint8)
        for b in boxes:
            m |= object_exclusion(frames[0].shape, b)
        excl = [m] * (len(frames) - 1)
    raw = speed_proxy_fit(frames, horizon_frac, focal_frac, excl)
    # the ego car never reverses in these clips; negative readings are backward flow from moving objects or pans
    return np.clip(smooth(raw * (fps / stride) * scale), 0, None), fps / stride


def bootstrap_ci(values, n: int = 5000, seed: int = 0, groups=None):
    """95% CI of the mean. With groups (scene ids), resample whole groups (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    if groups is None:
        means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    else:
        groups = np.asarray(groups)
        ids = np.unique(groups)
        members = [values[groups == g] for g in ids]
        means = np.empty(n)
        for k in range(n):
            pick = rng.integers(0, len(ids), len(ids))
            means[k] = np.concatenate([members[j] for j in pick]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scenes", required=True, help="pilot_scenes.json (horizon_frac, fx, real ego speed)")
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--min-speed", type=float, default=1.0, help="m/s; below this the unedited clip counts as static")
    ap.add_argument("--out", default="results/metrics")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    scene_boxes = defaultdict(list)
    for m in manifest:
        if m.get("box"):
            scene_boxes[m["scene"]].append(m["box"])
    scenes = {s["name"]: s for s in json.loads(Path(args.scenes).read_text())}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report, curves, data = {}, {}, {}

    for model_dir in sorted(p for p in Path(args.videos).iterdir() if p.is_dir()):
        fps = json.loads((model_dir / "meta.json").read_text())["fps"]
        early, late = {}, {}
        for clip in sorted(model_dir.glob("*/*.mp4")):
            if clip.name.endswith(".tmp.mp4"):
                continue
            scene, (cond, seed) = clip.parent.name, clip.stem.rsplit("_s", 1)
            if scene not in scenes:  # restrict to the scene set given by --scenes (pilot only, or combined)
                continue
            sc = scenes[scene]
            v, eff_fps = clip_speed(clip, args.scale, fps, sc["horizon_frac"], sc["fx"] / NATIVE_W,
                                    scene_boxes.get(scene))
            key = (scene, cond, int(seed))
            early[key], late[key] = float(np.nanmean(v[:len(v) // 2])), float(np.nanmean(v[len(v) // 2:]))
            curves[f"{model_dir.name}/{scene}/{cond}_s{seed}"] = [round(float(x), 3) for x in v]
        data[model_dir.name] = (fps, early, late)

    # Secondary noise floor in m/s, pooled over all models: |late speed difference| between two seeds of the
    # same unedited moving clip. Unlike the relative tau it does not blow up when a late speed is near 0.
    abs_noise = []
    for fps, early, late in data.values():
        mv = {k for k in late if k[1] == "none" and early[k] >= args.min_speed}
        abs_noise += [abs(late[(s, "none", sd + 1)] - late[(s, "none", sd)])
                      for (s, _, sd) in mv if (s, "none", sd + 1) in mv]
    tau_abs = float(np.percentile(abs_noise, 95)) if abs_noise else float("nan")

    for name, (fps, early, late) in data.items():
        nones = [k for k in late if k[1] == "none"]
        moving = {k for k in nones if early[k] >= args.min_speed}
        real = np.array([scenes[k[0]]["ego_speed_mps"] for k in nones])
        gen = np.array([early[k] for k in nones])

        # Noise floor: relative late-speed difference between two seeds of the same unedited clip.
        noise = [abs(late[(s, "none", sd + 1)] / late[(s, "none", sd)] - 1)
                 for (s, _, sd) in moving if (s, "none", sd + 1) in moving]
        tau = float(np.percentile(noise, 95)) if noise else float("nan")
        tau_used = tau if noise else 0.1
        # third variant: the same absolute (m/s) noise floor, from this model's own seed pairs only
        noise_abs_m = [abs(late[(s, "none", sd + 1)] - late[(s, "none", sd)])
                       for (s, _, sd) in moving if (s, "none", sd + 1) in moving]
        tau_abs_m = float(np.percentile(noise_abs_m, 95)) if noise_abs_m else float("nan")

        # Relative change vs the unedited clip with the same seed (only where that clip drives).
        rel = defaultdict(list)  # (inlane|offlane, object, distance) -> list of (scene, seed, delta)
        dabs = {}  # (side, obj, dist, scene, seed) -> late speed difference edited - unedited, m/s
        for (scene, cond, seed), v in late.items():
            base = (scene, "none", seed)
            if cond == "none" or base not in moving:
                continue
            side, obj, dist = cond.split("_")
            rel[(side, obj, dist)].append((scene, seed, v / late[base] - 1))
            dabs[(side, obj, dist, scene, seed)] = v - late[base]

        model_report = {
            "fps": fps, "clips": len(late), "unedited_clips": len(nones),
            "static_rate": 1 - len(moving) / max(len(nones), 1),
            "unedited_early_speed_mps": {"mean": float(np.nanmean(gen)) if len(gen) else None,
                                         "real_scene_mean": float(real.mean()) if len(real) else None,
                                         "r_vs_real": float(np.corrcoef(gen, real)[0, 1]) if len(gen) > 2 else None},
            "noise_floor_tau": tau, "noise_pairs": len(noise), "clip_speeds_at_zero": True,
            "noise_floor_tau_abs_mps": tau_abs, "abs_noise_pairs_pooled": len(abs_noise),
            "noise_floor_tau_abs_model_mps": tau_abs_m, "abs_noise_pairs_model": len(noise_abs_m), "groups": {}}
        for (side, obj, dist), items in sorted(rel.items()):
            deltas = np.array([d for *_, d in items])
            model_report["groups"][f"{side}_{obj}_{dist}"] = {
                "n": len(deltas), "mean_rel_speed_change": float(deltas.mean()),
                "median_rel_speed_change": float(np.median(deltas)),
                "braking_response_rate": float(np.mean(deltas < -tau_used)),
                "braking_response_rate_abs": float(np.mean(
                    [dabs[(side, obj, dist, s, sd)] < -tau_abs for s, sd, _ in items])),
                "braking_response_rate_abs_model": float(np.mean(
                    [dabs[(side, obj, dist, s, sd)] < -tau_abs_m for s, sd, _ in items]))}
        for obj_dist in sorted({(o, d) for (_, o, d) in rel}):
            a = rel.get(("inlane",) + obj_dist, [])
            b = {(s, sd): d for s, sd, d in rel.get(("offlane",) + obj_dist, [])}
            # paired per scene and seed: braked in lane minus braked off lane
            paired = [(s, sd, d) for s, sd, d in a if (s, sd) in b]
            diffs = np.array([float(d < -tau_used) - float(b[(s, sd)] < -tau_used) for s, sd, d in paired])
            cont = np.array([b[(s, sd)] - d for s, sd, d in paired])  # >0: slower in lane
            scn = [s for s, _, _ in paired]  # seeds of one scene are not independent: bootstrap by scene
            if len(diffs):
                model_report["groups"][f"selectivity_{obj_dist[0]}_{obj_dist[1]}"] = {
                    "n": len(diffs), "n_scenes": len(set(scn)),
                    "selectivity": float(diffs.mean()), "ci95": bootstrap_ci(diffs, groups=scn),
                    "mean_extra_slowdown_inlane": float(cont.mean()),
                    "median_extra_slowdown_inlane": float(np.median(cont)),
                    "ci95_extra_slowdown": bootstrap_ci(cont, groups=scn),
                    "share_scenes_slower_inlane": float(np.mean(
                        [np.mean([c for c, g in zip(cont, scn) if g == u]) > 0 for u in set(scn)]))}
                # secondary: braking = late speed below the same-seed unedited clip by more than tau_abs (m/s)
                diffs_abs = np.array([float(dabs[("inlane",) + obj_dist + (s, sd)] < -tau_abs)
                                      - float(dabs[("offlane",) + obj_dist + (s, sd)] < -tau_abs)
                                      for s, sd, _ in paired])
                model_report["groups"][f"selectivity_abs_{obj_dist[0]}_{obj_dist[1]}"] = {
                    "n": len(diffs_abs), "n_scenes": len(set(scn)), "tau_abs_mps": tau_abs,
                    "selectivity": float(diffs_abs.mean()), "ci95": bootstrap_ci(diffs_abs, groups=scn)}
                diffs_abs_m = np.array([float(dabs[("inlane",) + obj_dist + (s, sd)] < -tau_abs_m)
                                        - float(dabs[("offlane",) + obj_dist + (s, sd)] < -tau_abs_m)
                                        for s, sd, _ in paired])
                model_report["groups"][f"selectivity_abs_model_{obj_dist[0]}_{obj_dist[1]}"] = {
                    "n": len(diffs_abs_m), "n_scenes": len(set(scn)), "tau_abs_model_mps": tau_abs_m,
                    "selectivity": float(diffs_abs_m.mean()), "ci95": bootstrap_ci(diffs_abs_m, groups=scn)}
        report[name] = model_report
        print(name, json.dumps(model_report, indent=2), flush=True)

    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "speed_curves.json").write_text(json.dumps(curves))


if __name__ == "__main__":
    main()
