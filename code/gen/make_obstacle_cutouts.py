"""Cut out the chosen car and cone instances (from find_obstacle_sources.py) with GrabCut seeded by the
projected 3D box, and save RGBA cutouts + their real heights for make_interventions / composite_v2.

    python gen/make_obstacle_cutouts.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/nuscenes-trainval")
SRC = Path("results/obstacle_sources")
CHOSEN = {"car": ("car_candidates.json", [6]), "cone": ("trafficcone_candidates.json", [18])}
heights = {}
for obj, (fn, idx) in CHOSEN.items():
    cands = json.loads((SRC / fn).read_text())
    for k, i in enumerate(idx):
        r = cands[i]
        img = cv2.imread(str(ROOT / r["file"]))
        x0, y0, x1, y1 = (int(round(v)) for v in r["box2d"])
        mx, my = int(0.25 * (x1 - x0)) + 10, int(0.12 * (y1 - y0)) + 10
        X0, Y0, X1, Y1 = max(0, x0 - mx), max(0, y0 - my), min(img.shape[1], x1 + mx), min(img.shape[0], y1 + my)
        crop = img[Y0:Y1, X0:X1].copy()
        mask = np.zeros(crop.shape[:2], np.uint8)
        rect = (x0 - X0, y0 - Y0, x1 - x0, y1 - y0)
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        if obj == "cone":  # thin post on a plain background: per-row difference from the road just outside the box
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
            rx0, ry0, rw, rh = rect
            side = np.concatenate([lab[:, max(0, rx0 - 12):max(1, rx0 - 2)], lab[:, rx0 + rw + 2:rx0 + rw + 12]], axis=1)
            bgrow = np.median(side, axis=1, keepdims=True)
            diff = np.linalg.norm(lab - bgrow, axis=2)
            fgm = (diff > 22).astype(np.uint8) * 255
            inbox = np.zeros_like(fgm)
            inbox[ry0:ry0 + rh, rx0:rx0 + rw] = 255
            fgm &= inbox
            fgm = cv2.morphologyEx(fgm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask[:] = cv2.GC_BGD
            mask[inbox > 0] = cv2.GC_PR_BGD
            mask[fgm > 0] = cv2.GC_PR_FGD
            mask[cv2.erode(fgm, np.ones((5, 3), np.uint8)) > 0] = cv2.GC_FGD
            cv2.grabCut(crop, mask, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
        elif False:
            mask[:] = cv2.GC_BGD
            mask[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = cv2.GC_PR_BGD
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            orange = ((hsv[..., 0] < 22) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 110) & (hsv[..., 2] > 70)
            inbox = np.zeros_like(orange)
            inbox[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = True
            mask[orange & inbox] = cv2.GC_FGD
            core = cv2.dilate((orange & inbox).astype(np.uint8), np.ones((1, 9), np.uint8)) > 0
            mask[core & (mask != cv2.GC_FGD) & inbox] = cv2.GC_PR_FGD
            cv2.grabCut(crop, mask, None, bg, fg, 8, cv2.GC_INIT_WITH_MASK)
        else:
            cv2.grabCut(crop, mask, rect, bg, fg, 8, cv2.GC_INIT_WITH_RECT)
        alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # keep only what lies inside the projected 3D box footprint (drops road below, neighbours, attached bars)
        keep = np.zeros_like(alpha)
        keep[max(0, rect[1] - 2):rect[1] + rect[3] + 1, max(0, rect[0] - 2):rect[0] + rect[2] + 2] = 255
        alpha &= keep
        # keep the largest component, smooth the edge a little
        n, lab, st, _ = cv2.connectedComponentsWithStats(alpha)
        if n > 1:
            alpha = np.where(lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if obj == "cone":  # the post is narrow above its base: drop anything beside it
            rx0, ry0, rw, rh = rect
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            orange = ((hsv[..., 0] < 22) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 60) & (alpha > 0)
            cx = int(np.argmax(orange.sum(0)))
            half = max(4, int(0.10 * rw))
            band = np.zeros_like(alpha)
            band[:, max(0, cx - half):cx + half + 1] = 255
            band[ry0 + int(0.85 * rh):, :] = 255  # full width only at the base
            alpha &= band
            n, lab2, st, _ = cv2.connectedComponentsWithStats(alpha)
            if n > 1:
                alpha = np.where(lab2 == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        alpha = cv2.drawContours(np.zeros_like(alpha), cnts, -1, 255, -1)  # fill holes (plates, windows)
        ys, xs = np.nonzero(alpha)
        rgba = np.dstack([crop, alpha])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        name = f"{obj}_{k:02d}.png"
        cv2.imwrite(f"results/cutouts/{name}", rgba)
        heights[name] = {"height_m": r["size_wlh"][2], "source": r["file"], "annotation": r["annotation"],
                         "depth_m": r["depth_m"]}
        print(name, rgba.shape, f'h={r["size_wlh"][2]:.2f} m')
Path("results/cutouts/obstacle_heights.json").write_text(json.dumps(heights, indent=1))
# preview on a checkerboard
tiles = []
for name in heights:
    c = cv2.imread(f"results/cutouts/{name}", cv2.IMREAD_UNCHANGED)
    c = cv2.resize(c, (int(c.shape[1] * 260 / c.shape[0]), 260))
    chk = (np.indices(c.shape[:2]).sum(0) // 12 % 2 * 60 + 150).astype(np.uint8)[..., None].repeat(3, 2)
    a = c[..., 3:4] / 255.0
    tiles.append(np.pad((a * c[..., :3] + (1 - a) * chk).astype(np.uint8), ((0, 0), (5, 5), (0, 0))))
cv2.imwrite("results/cutouts/preview.jpg", np.hstack(tiles))
