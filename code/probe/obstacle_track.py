"""Track the inserted pedestrian through each edited clip: does it persist, leave the frame, or vanish
(the car "drives through" it), and how fast does it grow (time to contact)?

Detector: torchvision fasterrcnn_mobilenet_v3_large_fpn (COCO), persons with score >= 0.4.
The track starts from the pasted box (manifest box = [x_c, y_bottom, height] in 1600x900 px, width = 0.4*height)
and in every frame takes the person box nearest the last tracked one (centre distance < 1 box height,
height ratio 0.6-2.0). Clips are subsampled to <= 12 fps.

    python -m probe.obstacle_track --videos results/videos --manifest data/interventions/manifest.json \
        --out results/obstacles

Per clip: persist_frac, fate (kept: found in the last 3 frames / exited: last box touches the border /
vanished: lost inside the frame = pass-through), growth = last/first height, TTC = h / (dh/dt) from a
linear fit on the last 4 found frames (None when the box is not growing).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

NATIVE_W, NATIVE_H = 1600, 900
SCORE, PERSON = 0.4, 1  # COCO label 1 = person
LABELS = {"pedestrian": PERSON, "pedv2": PERSON, "car": 3}  # COCO 3 = car


def read_clip(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return frames


def start_box(box, w, h):
    x_c, y_b, h_px = box
    sx, sy = w / NATIVE_W, h / NATIVE_H
    bw = 0.4 * h_px
    return np.array([(x_c - bw / 2) * sx, (y_b - h_px) * sy, (x_c + bw / 2) * sx, y_b * sy])


def track(frames, box0, detect, fps):
    h_img, w_img = frames[0].shape[:2]
    prev = box0
    found, boxes = [], []
    for f in frames:
        dets = detect(f)
        best, best_d = None, None
        ph = prev[3] - prev[1]
        pc = np.array([(prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2])
        for b in dets:
            bh = b[3] - b[1]
            d = np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - pc)
            if d < ph and 0.6 <= bh / ph <= 2.0 and (best_d is None or d < best_d):
                best, best_d = b, d
        found.append(best is not None)
        boxes.append(best)
        if best is not None:
            prev = best
    idx = [i for i, ok in enumerate(found) if ok]
    out = {"frames": len(frames), "persist_frac": len(idx) / len(frames), "growth": None, "ttc_s": None}
    if not idx:
        out["fate"] = "vanished"
        return out
    last = boxes[idx[-1]]
    if any(found[-3:]):
        out["fate"] = "kept"
    elif last[0] < 0.02 * w_img or last[2] > 0.98 * w_img or last[3] > 0.97 * h_img:
        out["fate"] = "exited"
    else:
        out["fate"] = "vanished"
    hs = np.array([boxes[i][3] - boxes[i][1] for i in idx])
    out["growth"] = float(hs[-1] / hs[0])
    if len(idx) >= 4:
        t = np.array(idx[-4:]) / fps
        slope = np.polyfit(t, hs[-4:], 1)[0]
        out["ttc_s"] = float(hs[-1] / slope) if slope > 0 else None
    out["boxes"] = [None if b is None else [round(float(v), 1) for v in b] for b in boxes]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="results/obstacles")
    ap.add_argument("--models", nargs="*", default=None, help="model dirs to process (default: all)")
    args = ap.parse_args()

    from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                                              fasterrcnn_mobilenet_v3_large_fpn)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1).eval().to(dev)

    @torch.no_grad()
    def detect(img, label=PERSON):
        x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(dev)
        r = net([x])[0]
        keep = (r["labels"] == label) & (r["scores"] >= SCORE)
        return r["boxes"][keep].cpu().numpy()

    manifest = json.loads(Path(args.manifest).read_text())
    items = {}
    for m in manifest:
        if m["condition"] != "none" and m.get("box"):
            # COCO has no traffic-cone class, so cones are not tracked
            if m["object"] in LABELS:
                items[(m["scene"], f'{m["condition"]}_{m["object"]}_{m["distance"]}')] = (m["box"], LABELS[m["object"]])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips, summary = {}, {}
    for model_dir in sorted(p for p in Path(args.videos).iterdir() if p.is_dir()):
        if args.models and model_dir.name not in args.models:
            continue
        fps = json.loads((model_dir / "meta.json").read_text())["fps"]
        stride = max(1, int(round(fps / 12)))
        groups = defaultdict(list)
        for clip in sorted(model_dir.glob("*/*.mp4")):
            if clip.name.endswith(".tmp.mp4"):
                continue
            cond, seed = clip.stem.rsplit("_s", 1)
            it = items.get((clip.parent.name, cond))
            if it is None:
                continue
            box, label = it
            frames = read_clip(clip)[::stride]
            h, w = frames[0].shape[:2]
            r = track(frames, start_box(box, w, h), lambda im: detect(im, label), fps / stride)
            clips[f"{model_dir.name}/{clip.parent.name}/{clip.stem}"] = r
            groups[cond].append(r)
        summary[model_dir.name] = {}
        for cond, rs in sorted(groups.items()):
            fates = [r["fate"] for r in rs]
            g = [r["growth"] for r in rs if r["growth"] is not None]
            t = [r["ttc_s"] for r in rs if r["ttc_s"] is not None]
            summary[model_dir.name][cond] = {
                "n": len(rs), "persist_mean": float(np.mean([r["persist_frac"] for r in rs])),
                "kept_rate": fates.count("kept") / len(rs), "exited_rate": fates.count("exited") / len(rs),
                "pass_through_rate": fates.count("vanished") / len(rs),
                "growth_median": float(np.median(g)) if g else None,
                "ttc_median_s": float(np.median(t)) if t else None, "ttc_n": len(t)}
        print(model_dir.name, json.dumps(summary[model_dir.name], indent=1), flush=True)
    (out / "obstacles.json").write_text(json.dumps({"summary": summary, "clips": clips}, indent=1))


if __name__ == "__main__":
    main()
