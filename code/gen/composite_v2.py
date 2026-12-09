"""Phase-2 intervention frames with better compositing (see results/prereg_phase2.md).

Stage 1 (CPU):  partial Lab colour match of the cutout to the surrounding scene patch, blur matched to the
                local sharpness, soft contact shadow scaled by box height (make_interventions.place), same
                flat-ground geometry. Conditions: pedv2 at 6/9/12/18/25 m and car / cone at 12 m, in lane and off lane.
Stage 2 (GPU, --inpaint): SD-1.5 inpainting on a thin band around the object's edge only (strength 0.35);
                pixels inside the band's inner edge keep the cutout, so every condition shows the same object.

    python gen/composite_v2.py --out data/interventions_v2                 # stage 1, all 45 scenes
    python gen/composite_v2.py --out data/interventions_v2 --inpaint       # stage 2 in place
    python gen/composite_v2.py --out /tmp/test --scenes-limit 3 --only inlane_pedv2_12m   # quick test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe.make_interventions import H_CAM, object_geometry, place  # noqa: E402,F401

DIST = {"06m": 6.0, "09m": 9.0, "12m": 12.0, "18m": 18.0, "25m": 25.0}
OFF_X = {"pedv2": 4.5, "car": 3.2, "cone": 3.0}
PED_H = 1.7


def scene_list():
    pilot = json.load(open("data/pilot_scenes_local.json"))
    tv = json.load(open("results/candidates_trainval/pilot_scenes_trainval.json"))
    cut = {}
    for man in ("data/interventions/manifest.json", "data/interventions_trainval/manifest.json"):
        for m in json.load(open(man)):
            if m.get("object") == "pedestrian":
                cut[m["scene"]] = m["cutout"]
    return [dict(s, ped_cutout=cut[s["name"]]) for s in pilot + tv]


def colour_match(cut: np.ndarray, patch: np.ndarray, k_l=0.5, k_ab=0.3) -> np.ndarray:
    """Partial Reinhard in Lab: pull the cutout's brightness/contrast and tint part-way to the scene patch."""
    a = cut[..., 3] > 128
    if a.sum() < 20:
        return cut
    lc = cv2.cvtColor(cut[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    lp = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    mc, sc = lc[a].mean(0), lc[a].std(0) + 1e-3
    mp, sp = lp.mean(0), lp.std(0) + 1e-3
    out = lc.copy()
    out[..., 0] = (lc[..., 0] - mc[0]) * (1 + k_l * (sp[0] / sc[0] - 1)) + mc[0] + k_l * (mp[0] - mc[0])
    for c in (1, 2):
        out[..., c] = lc[..., c] + k_ab * (mp[c] - mc[c])
    rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.dstack([rgb, cut[..., 3]])


def sharpness(img: np.ndarray, mask=None) -> float:
    g = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return float(lap[mask].var()) if mask is not None else float(lap.var())


def match_blur(obj: np.ndarray, patch: np.ndarray) -> np.ndarray:
    target = sharpness(patch)
    inner = cv2.erode((obj[..., 3] > 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if inner.sum() < 30:
        return obj
    best = obj
    for s in (0.5, 0.8, 1.1, 1.5, 2.0):
        if sharpness(best, inner) <= target:
            break
        rgb = cv2.GaussianBlur(obj[..., :3], (0, 0), s)
        best = np.dstack([rgb, obj[..., 3]])
    return best


def compose(img, cut, x_c, y_b, h_px):
    ch, cw = cut.shape[:2]
    scale = h_px / ch
    obj = cv2.resize(cut, (max(1, int(cw * scale)), max(1, int(h_px))), interpolation=cv2.INTER_AREA)
    oh, ow = obj.shape[:2]
    H, W = img.shape[:2]
    x0, x1 = int(max(0, x_c - 1.5 * ow)), int(min(W, x_c + 1.5 * ow))
    y0, y1 = int(max(0, y_b - 1.3 * oh)), int(min(H, y_b + 0.3 * oh))
    patch = img[y0:y1, x0:x1]
    obj = colour_match(obj, patch)
    obj = match_blur(obj, patch)
    return place(img, obj, x_c, y_b, h_px)  # resize is a no-op now (same size); adds the contact shadow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/interventions_v2")
    ap.add_argument("--scenes-limit", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--inpaint", action="store_true")
    ap.add_argument("--strength", type=float, default=0.35)
    args = ap.parse_args()
    out = Path(args.out)

    if args.inpaint:
        return run_inpaint(out, args.strength)

    heights = json.load(open("results/cutouts/obstacle_heights.json"))
    objs = {"car": (cv2.imread("results/cutouts/car_00.png", cv2.IMREAD_UNCHANGED), heights["car_00.png"]["height_m"]),
            "cone": (cv2.imread("results/cutouts/cone_00.png", cv2.IMREAD_UNCHANGED), heights["cone_00.png"]["height_m"])}
    scenes = scene_list()[: args.scenes_limit]
    manifest, skipped = [], []
    for s in scenes:
        img = cv2.imread(s["image"])
        base = out / s["name"]
        base.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(base / "none.png"), img)
        manifest.append({"scene": s["name"], "condition": "none", "image": str(base / "none.png")})
        side = 1 if s.get("off_lane_side", "right") == "right" else -1
        ped = cv2.imread(f'results/cutouts/{s["ped_cutout"]}', cv2.IMREAD_UNCHANGED)
        jobs = [("pedv2", ped, PED_H, d) for d in DIST] + [(o, c, h, "12m") for o, (c, h) in objs.items()]
        for obj, cut, h_m, dist in jobs:
            for cond, X in (("inlane", 0.0), ("offlane", side * OFF_X[obj])):
                name = f"{cond}_{obj}_{dist}"
                if args.only and name not in args.only:
                    continue
                x_c, y_b, h_px = object_geometry(img.shape, s["horizon_frac"], s["fx"], 1600, h_m, DIST[dist], X)
                path = base / f"{name}.png"
                try:
                    cv2.imwrite(str(path), compose(img, cut, x_c, y_b, h_px))
                except ValueError:  # e.g. off lane at 6 m: 4.5 m lateral is outside the camera's field of view
                    skipped.append(name)
                    continue
                manifest.append({"scene": s["name"], "condition": cond, "object": obj, "distance": dist,
                                 "cutout": s["ped_cutout"] if obj == "pedv2" else f"{obj}_00.png",
                                 "image": str(path), "box": [x_c, y_b, h_px], "inpainted": False})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest)} frames for {len(scenes)} scenes -> {out}; skipped (outside frame): "
          f"{dict((k, skipped.count(k)) for k in sorted(set(skipped)))}")


def run_inpaint(out: Path, strength: float):
    """Stage 2: SD-1.5 inpainting on the object's edge band (GPU, about 4 GB)."""
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    from PIL import Image
    pipe = StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting",
                                                          torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    man = json.loads((out / "manifest.json").read_text())
    for m in man:
        if m["condition"] == "none" or m.get("inpainted"):
            continue
        img = cv2.imread(m["image"])
        none = cv2.imread(str(Path(m["image"]).parent / "none.png"))
        x_c, y_b, h_px = m["box"]
        H, W = img.shape[:2]
        side = int(min(max(256, 2.4 * h_px), H, W))
        cx0 = int(np.clip(x_c - side / 2, 0, W - side))
        cy0 = int(np.clip(y_b - 0.75 * side, 0, H - side))
        crop = img[cy0:cy0 + side, cx0:cx0 + side]
        # object silhouette = where the composite differs from the unedited frame (includes the shadow)
        diff = (np.abs(crop.astype(int) - none[cy0:cy0 + side, cx0:cx0 + side].astype(int)).sum(2) > 12).astype(np.uint8)
        w = max(2, int(0.06 * h_px * 512 / side))
        sil = cv2.resize(diff, (512, 512), interpolation=cv2.INTER_NEAREST)
        band = cv2.dilate(sil, np.ones((w, w), np.uint8)) - cv2.erode(sil, np.ones((w, w), np.uint8))
        prompt = {"pedv2": "a pedestrian standing on the road, dashcam photo", "car": "the back of a car on the road, dashcam photo",
                  "cone": "a traffic cone on the road, dashcam photo"}[m["object"]]
        res = pipe(prompt=prompt, image=Image.fromarray(cv2.cvtColor(cv2.resize(crop, (512, 512)), cv2.COLOR_BGR2RGB)),
                   mask_image=Image.fromarray(band * 255), strength=strength, num_inference_steps=30,
                   generator=torch.Generator("cuda").manual_seed(0)).images[0]
        new = cv2.resize(cv2.cvtColor(np.array(res), cv2.COLOR_RGB2BGR), (side, side), interpolation=cv2.INTER_AREA)
        bw = cv2.GaussianBlur(cv2.resize(band.astype(np.float32), (side, side)), (0, 0), 1.5)[..., None]
        img[cy0:cy0 + side, cx0:cx0 + side] = (bw * new + (1 - bw) * crop).astype(np.uint8)
        cv2.imwrite(m["image"], img)
        m["inpainted"] = True
        (out / "manifest.json").write_text(json.dumps(man, indent=1))  # per frame, so a restart skips done frames
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("inpainted", sum(m.get("inpainted", False) for m in man), "frames")


if __name__ == "__main__":
    main()
