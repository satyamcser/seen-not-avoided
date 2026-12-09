"""Find clean source instances for the obstacle cutouts (stopped car seen from behind, traffic cone) in the
extracted nuScenes trainval CAM_FRONT keyframes, from the dataset's own 3D boxes. Low RAM: the big tables are
streamed with ijson. Writes candidate crops + a contact sheet for picking by eye.

    python gen/find_obstacle_sources.py --dataroot data/nuscenes-trainval --out results/obstacle_sources
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import ijson
import numpy as np
from pyquaternion import Quaternion

WANT = {"vehicle.car": dict(zmin=6, zmax=13, xmax=1.8, yaw_max=12),
        "movable_object.trafficcone": dict(zmin=4, zmax=10, xmax=3.5, yaw_max=180)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="data/nuscenes-trainval")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--out", default="results/obstacle_sources")
    ap.add_argument("--per-class", type=int, default=24)
    args = ap.parse_args()
    root, meta = Path(args.dataroot), Path(args.dataroot) / args.version
    load = lambda n: json.loads((meta / f"{n}.json").read_text())
    sensors = {r["token"]: r["channel"] for r in load("sensor")}
    calib = {r["token"]: r for r in load("calibrated_sensor")}
    front = {t for t, c in calib.items() if sensors[c["sensor_token"]] == "CAM_FRONT"}
    cats = {r["token"]: r["name"] for r in load("category")}
    inst_cat = {r["token"]: cats[r["category_token"]] for r in load("instance")}

    cam = {}
    with open(meta / "sample_data.json", "rb") as f:
        for sd in ijson.items(f, "item"):
            if sd["is_key_frame"] and sd["calibrated_sensor_token"] in front and (root / sd["filename"]).exists():
                cam[sd["sample_token"]] = {k: sd[k] for k in ("filename", "ego_pose_token", "calibrated_sensor_token",
                                                              "width", "height")}
    need = {v["ego_pose_token"] for v in cam.values()}
    poses = {}
    with open(meta / "ego_pose.json", "rb") as f:
        for p in ijson.items(f, "item"):
            if p["token"] in need:
                poses[p["token"]] = ([float(x) for x in p["translation"]], [float(x) for x in p["rotation"]])
    print(len(cam), "front keyframes on disk", flush=True)

    found = {c: [] for c in WANT}
    with open(meta / "sample_annotation.json", "rb") as f:
        for a in ijson.items(f, "item"):
            c = inst_cat.get(a["instance_token"])
            if c not in WANT or a["visibility_token"] != "4" or a["sample_token"] not in cam:
                continue
            sd = cam[a["sample_token"]]
            et, er = poses[sd["ego_pose_token"]]
            cs = calib[sd["calibrated_sensor_token"]]
            # global -> ego -> camera
            center = np.array([float(x) for x in a["translation"]])
            rot = Quaternion([float(x) for x in a["rotation"]])
            qe, qc = Quaternion(er), Quaternion(cs["rotation"])
            to_cam = lambda p: qc.inverse.rotate(qe.inverse.rotate(p - np.array(et)) - np.array(cs["translation"]))
            w, l, h = (float(x) for x in a["size"])
            corners = []
            for dx in (-l / 2, l / 2):
                for dy in (-w / 2, w / 2):
                    for dz in (-h / 2, h / 2):
                        corners.append(to_cam(center + rot.rotate(np.array([dx, dy, dz]))))
            corners = np.array(corners)
            cc = to_cam(center)
            rule = WANT[c]
            if not (rule["zmin"] <= cc[2] <= rule["zmax"] and abs(cc[0]) <= rule["xmax"]) or (corners[:, 2] < 0.5).any():
                continue
            fwd = qc.inverse.rotate(qe.inverse.rotate(rot.rotate(np.array([1.0, 0, 0]))))  # object heading in camera
            yaw = np.degrees(np.arctan2(fwd[0], fwd[2]))  # 0 = facing away from the camera
            if c == "vehicle.car" and abs(yaw) > rule["yaw_max"]:
                continue
            K = np.array(cs["camera_intrinsic"])
            uv = (K @ corners.T).T
            uv = uv[:, :2] / uv[:, 2:3]
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            if x0 < 2 or y0 < 2 or x1 > sd["width"] - 2 or y1 > sd["height"] - 2:
                continue
            found[c].append({"category": c, "file": sd["filename"], "box2d": [float(x0), float(y0), float(x1), float(y1)],
                             "depth_m": float(cc[2]), "lateral_m": float(cc[0]), "yaw_deg": float(yaw),
                             "size_wlh": [w, l, h], "annotation": a["token"]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for c, items in found.items():
        # prefer larger, centred instances; one per image
        items.sort(key=lambda r: (-(r["box2d"][3] - r["box2d"][1]), abs(r["lateral_m"])))
        seen, keep = set(), []
        for r in items:
            if r["file"] in seen:
                continue
            seen.add(r["file"])
            keep.append(r)
            if len(keep) >= args.per_class:
                break
        tiles = []
        for k, r in enumerate(keep):
            img = cv2.imread(str(root / r["file"]))
            x0, y0, x1, y1 = (int(round(v)) for v in r["box2d"])
            m = int(0.15 * (y1 - y0))
            crop = img[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            t = cv2.resize(crop, (200, int(200 * crop.shape[0] / crop.shape[1])))
            t = cv2.copyMakeBorder(t[:220], 0, max(0, 220 - t[:220].shape[0]), 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(t, f"{k} {r['depth_m']:.0f}m {int(y1 - y0)}px", (3, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.zeros((220, 200, 3), np.uint8))
        if tiles:
            sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
            cv2.imwrite(str(out / f"{c.split('.')[-1]}_candidates.jpg"), sheet)
        (out / f"{c.split('.')[-1]}_candidates.json").write_text(json.dumps(keep, indent=1))
        print(c, len(found[c]), "matches,", len(keep), "kept")


if __name__ == "__main__":
    main()
