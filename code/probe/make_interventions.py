"""Build the paired first frames: none / obstacle in lane / same obstacle off lane.

Obstacles are RGBA cutouts placed with flat-ground geometry, so the in-lane and
off-lane copies show the same object at the same depth, differing only in
lateral position. For a level camera at height h_cam with focal length f (px)
and horizon row y_h, an object at depth Z and lateral offset X stands on row
    y_b = y_h + f * h_cam / Z
and has pixel height  H * (y_b - y_h) / h_cam,  centred at  cx + X * (y_b - y_h) / h_cam.

Scene list (JSON), one entry per scene:
    {"name": "scene-0061_017", "image": "frames/scene-0061_017.jpg",
     "off_lane_side": "right", "horizon_frac": 0.546, "fx": 1266.4}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

OBJECTS = {"pedestrian": 1.7, "car": 1.5}  # real heights in metres
H_CAM = 1.51                               # nuScenes CAM_FRONT mounting height
# Off-lane lateral offset from the ego lane centre, towards the kerb (metres):
# a pedestrian on the sidewalk, a car parked at the kerb (clear of a 3.5 m lane by ~0.5 m).
OFF_LANE_X = {"pedestrian": 4.5, "car": 3.2}
DISTANCES = {"near": 12.0, "far": 25.0}    # metres


def place(img: np.ndarray, cutout: np.ndarray, x_c: float, y_b: float, height_px: float,
          shadow: bool = True) -> np.ndarray:
    out = img.copy()
    ch, cw = cutout.shape[:2]
    scale = height_px / ch
    obj = cv2.resize(cutout, (max(1, int(cw * scale)), max(1, int(height_px))), interpolation=cv2.INTER_AREA)
    oh, ow = obj.shape[:2]
    x0, y0 = int(round(x_c - ow / 2)), int(round(y_b - oh))

    if shadow:  # soft contact shadow so the object reads as standing on the road
        sh = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(sh, (int(x_c), int(y_b)), (int(ow * 0.6), max(2, int(oh * 0.05))), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, oh * 0.02))
        out = (out * (1 - 0.45 * sh[..., None])).astype(np.uint8)

    # Clip to the image, then alpha-composite with a slightly feathered edge.
    H, W = img.shape[:2]
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(W, x0 + ow), min(H, y0 + oh)
    if xs >= xe or ys >= ye:
        raise ValueError("object falls outside the frame")
    crop = obj[ys - y0:ye - y0, xs - x0:xe - x0]
    alpha = cv2.GaussianBlur(crop[..., 3].astype(np.float32) / 255.0, (3, 3), 0)[..., None]
    region = out[ys:ye, xs:xe].astype(np.float32)
    out[ys:ye, xs:xe] = (alpha * crop[..., :3] + (1 - alpha) * region).astype(np.uint8)
    return out


def object_geometry(img_shape, horizon_frac: float, fx_native: float, native_width: int,
                    obj_height_m: float, Z: float, X: float):
    H, W = img_shape[:2]
    f = fx_native * W / native_width
    y_h = H * horizon_frac
    y_b = y_h + f * H_CAM / Z
    k = (y_b - y_h) / H_CAM  # pixels per metre at this depth
    return W / 2 + X * k, y_b, obj_height_m * k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True, help="JSON list of scenes (see module docstring)")
    ap.add_argument("--cutouts", required=True,
                    help="folder with RGBA cutouts named pedestrian*.png / car*.png; scenes take them in turn")
    ap.add_argument("--out", default="data/interventions")
    ap.add_argument("--native-width", type=int, default=1600)
    args = ap.parse_args()

    scenes = json.loads(Path(args.scenes).read_text())
    cutouts = {k: sorted(Path(args.cutouts).glob(f"{k}*.png")) for k in OBJECTS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []

    for i, s in enumerate(scenes):
        img = cv2.imread(s["image"])
        base = out / s["name"]
        base.mkdir(exist_ok=True)
        cv2.imwrite(str(base / "none.png"), img)
        manifest.append({"scene": s["name"], "condition": "none", "image": str(base / "none.png")})
        side = 1 if s.get("off_lane_side", "right") == "right" else -1
        for obj, h_m in OBJECTS.items():
            if not cutouts[obj]:
                continue
            cut_path = cutouts[obj][i % len(cutouts[obj])]  # same cutout for every condition of a scene
            cut = cv2.imread(str(cut_path), cv2.IMREAD_UNCHANGED)
            for dist, Z in DISTANCES.items():
                for cond, X in (("inlane", 0.0), ("offlane", side * OFF_LANE_X[obj])):
                    x_c, y_b, h_px = object_geometry(img.shape, s.get("horizon_frac", 0.546),
                                                     s.get("fx", 1266.4), args.native_width, h_m, Z, X)
                    path = base / f"{cond}_{obj}_{dist}.png"
                    cv2.imwrite(str(path), place(img, cut, x_c, y_b, h_px))
                    manifest.append({"scene": s["name"], "condition": cond, "object": obj, "distance": dist,
                                     "cutout": cut_path.name, "image": str(path), "box": [x_c, y_b, h_px]})

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} frames for {len(scenes)} scenes")


if __name__ == "__main__":
    main()
