"""Low-RAM version of select_frames.py for nuScenes trainval on a 15 GB machine.

Same selection rules and output schema as select_frames.py (day only, ego speed from the CAM_FRONT ego poses
of the previous and next sample, min gap between picks, kerb side from the log location), but the big
tables (sample_data, ego_pose) are streamed with ijson and only CAM_FRONT keyframes are kept, so the
devkit's full in-memory load (several GB) is never needed. Scenes whose camera files are not on disk
(only some blob parts downloaded) are skipped.

    python -m probe.select_frames_lean --dataroot data/nuscenes-trainval --version v1.0-trainval \
        --per-scene 2 --min-gap-s 6 --preview-dir results/candidates_trainval --out results/candidates_trainval/scenes.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import ijson
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--per-scene", type=int, default=4)
    ap.add_argument("--min-speed", type=float, default=3.0)
    ap.add_argument("--max-speed", type=float, default=15.0)
    ap.add_argument("--min-gap-s", type=float, default=4.0)
    ap.add_argument("--out", default="scenes.json")
    ap.add_argument("--include-night", action="store_true")
    ap.add_argument("--preview-dir", default=None)
    args = ap.parse_args()

    root = Path(args.dataroot)
    meta = root / args.version
    load = lambda name: json.loads((meta / f"{name}.json").read_text())
    scenes, logs = load("scene"), {r["token"]: r for r in load("log")}
    samples = {r["token"]: r for r in load("sample")}
    calib = {r["token"]: r for r in load("calibrated_sensor")}
    sensors = {r["token"]: r["channel"] for r in load("sensor")}
    front_calib = {t for t, c in calib.items() if sensors[c["sensor_token"]] == "CAM_FRONT"}

    cam = {}  # sample_token -> CAM_FRONT keyframe sample_data
    with open(meta / "sample_data.json", "rb") as f:
        for sd in ijson.items(f, "item"):
            if sd["is_key_frame"] and sd["calibrated_sensor_token"] in front_calib:
                cam[sd["sample_token"]] = {k: sd[k] for k in
                                           ("filename", "ego_pose_token", "calibrated_sensor_token", "height")}
    need = {sd["ego_pose_token"] for sd in cam.values()}
    poses = {}
    with open(meta / "ego_pose.json", "rb") as f:
        for p in ijson.items(f, "item"):
            if p["token"] in need:
                poses[p["token"]] = {"t": p["timestamp"], "xy": [float(v) for v in p["translation"][:2]]}
    print(f"{len(cam)} CAM_FRONT keyframes, {len(poses)} poses", flush=True)

    picked, on_disk = [], 0
    for scene in scenes:
        if "night" in scene["description"].lower() and not args.include_night:
            continue
        first = cam[scene["first_sample_token"]]
        if not (root / first["filename"]).exists():
            continue
        on_disk += 1
        side = "left" if logs[scene["log_token"]]["location"].startswith("singapore") else "right"
        tok, seq = scene["first_sample_token"], []
        while tok:
            seq.append(tok)
            tok = samples[tok]["next"]
        ps = [poses[cam[s]["ego_pose_token"]] for s in seq]
        last_t, n = -1e9, 0
        for i in range(1, len(seq) - 1):
            dt = (ps[i + 1]["t"] - ps[i - 1]["t"]) * 1e-6
            v = np.linalg.norm(np.subtract(ps[i + 1]["xy"], ps[i - 1]["xy"])) / dt
            t = ps[i]["t"] * 1e-6
            if not (args.min_speed <= v <= args.max_speed) or t - last_t < args.min_gap_s:
                continue
            sd = cam[seq[i]]
            if not (root / sd["filename"]).exists():
                continue
            K = calib[sd["calibrated_sensor_token"]]["camera_intrinsic"]
            picked.append({"name": f'{scene["name"]}_{i:03d}', "image": str(root / sd["filename"]),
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

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(picked, indent=2))
    print(f"{len(picked)} candidate frames from {on_disk} scenes on disk ({len(scenes)} in metadata) -> {args.out}")


if __name__ == "__main__":
    main()
