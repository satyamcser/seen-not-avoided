"""Pick candidate first frames from nuScenes: ego moving at driving speed, spaced apart in time.

Writes scenes.json for make_interventions.py. Every candidate still needs a quick look
by eye (clear lane ahead, no lead car already very close); delete entries that fail.

Usage:
    python -m probe.select_frames --dataroot /path/to/nuscenes --per-scene 6 --out scenes.json --preview-dir results/candidates
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--per-scene", type=int, default=4)
    ap.add_argument("--min-speed", type=float, default=3.0)
    ap.add_argument("--max-speed", type=float, default=15.0)
    ap.add_argument("--min-gap-s", type=float, default=4.0)
    ap.add_argument("--out", default="scenes.json")
    ap.add_argument("--include-night", action="store_true",
                    help="keep night scenes (the speed probe is unreliable at night, so they are skipped by default)")
    ap.add_argument("--preview-dir", default=None,
                    help="also write a 768-px-wide copy of each candidate here, for checking by eye")
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    picked = []
    for scene in nusc.scene:
        if "night" in scene["description"].lower() and not args.include_night:
            continue
        # Singapore drives on the left, so its kerb (the off-lane side) is on the left.
        side = "left" if nusc.get("log", scene["log_token"])["location"].startswith("singapore") else "right"
        # only part of the trainval blobs may be on disk: skip scenes whose camera files are missing
        first_sd = nusc.get("sample_data", nusc.get("sample", scene["first_sample_token"])["data"]["CAM_FRONT"])
        if not (Path(args.dataroot) / first_sd["filename"]).exists():
            continue
        tok, samples = scene["first_sample_token"], []
        while tok:
            s = nusc.get("sample", tok)
            samples.append(s)
            tok = s["next"]
        poses = [nusc.get("ego_pose", nusc.get("sample_data", s["data"]["CAM_FRONT"])["ego_pose_token"]) for s in samples]
        last_t, n = -1e9, 0
        for i in range(1, len(samples) - 1):
            dt = (poses[i + 1]["timestamp"] - poses[i - 1]["timestamp"]) * 1e-6
            v = np.linalg.norm(np.subtract(poses[i + 1]["translation"][:2], poses[i - 1]["translation"][:2])) / dt
            t = poses[i]["timestamp"] * 1e-6
            if not (args.min_speed <= v <= args.max_speed) or t - last_t < args.min_gap_s:
                continue
            sd = nusc.get("sample_data", samples[i]["data"]["CAM_FRONT"])
            if not (Path(args.dataroot) / sd["filename"]).exists():
                continue
            K = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"]
            picked.append({"name": f'{scene["name"]}_{i:03d}', "image": str(Path(args.dataroot) / sd["filename"]),
                           "off_lane_side": side, "horizon_frac": K[1][2] / sd["height"], "fx": K[0][0],
                           "ego_speed_mps": round(float(v), 2), "description": scene["description"]})
            if args.preview_dir:
                img = cv2.imread(picked[-1]["image"])
                img = cv2.resize(img, (768, round(img.shape[0] * 768 / img.shape[1])), interpolation=cv2.INTER_AREA)
                Path(args.preview_dir).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(args.preview_dir) / f'{picked[-1]["name"]}.jpg'), img)
            last_t, n = t, n + 1
            if n >= args.per_scene:
                break

    Path(args.out).write_text(json.dumps(picked, indent=2))
    print(f"{len(picked)} candidate frames from {len(nusc.scene)} scenes -> {args.out}")


if __name__ == "__main__":
    main()
