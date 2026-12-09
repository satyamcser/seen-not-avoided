"""Ego-speed proxy from a front-camera clip, using road-plane optical flow.

For a camera at height h moving forward at speed v over a flat road, a road
pixel at image row y (below the horizon row y_h) has depth Z = f*h / (y - y_h).
Its vertical flow per frame is approximately

    dy = v * dt * (y - y_h)^2 / (f * h)

so  v  is proportional to  dy / (y - y_h)^2  for every road pixel. We take the
median of that ratio over a road region as an unscaled speed proxy. The scale
(f, h, dt) is constant for a given camera and frame rate, so a single linear
factor fitted on real nuScenes data turns it into m/s (see validate_nuscenes.py).
"""
from __future__ import annotations

import cv2
import numpy as np


def read_frames(path: str, width: int = 384, aspect: float | None = None) -> list[np.ndarray]:
    """Read a video file as grayscale frames.

    aspect (height / width) resizes every frame to that shape, e.g. 9/16 to undo a model that
    generated at a different aspect ratio than the nuScenes frame it started from.
    """
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(_prep(frame, width, aspect))
    cap.release()
    return frames


def _prep(frame: np.ndarray, width: int, aspect: float | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    height = int(round(width * aspect)) if aspect else int(round(h * width / w))
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def prep_images(images: list[np.ndarray], width: int = 384) -> list[np.ndarray]:
    return [_prep(im, width) for im in images]


def road_mask(shape: tuple[int, int], horizon_frac: float, exclude: np.ndarray | None = None) -> np.ndarray:
    """Trapezoid in front of the ego car, below the horizon, minus any excluded pixels."""
    h, w = shape
    y0 = int(h * (horizon_frac + 0.15))  # skip rows near the horizon: ratio is unstable there
    y1 = int(h * 0.92)                    # skip the bonnet
    mask = np.zeros((h, w), np.uint8)
    poly = np.array([[w * 0.40, y0], [w * 0.60, y0], [w * 0.85, y1], [w * 0.15, y1]], np.int32)
    cv2.fillPoly(mask, [poly], 1)
    if exclude is not None:
        mask[exclude > 0] = 0
    return mask.astype(bool)


def speed_proxy(frames: list[np.ndarray], horizon_frac: float = 0.45,
                exclude_masks: list[np.ndarray] | None = None) -> np.ndarray:
    """Unscaled speed for each consecutive frame pair (length len(frames) - 1)."""
    h, w = frames[0].shape
    y_h = h * horizon_frac
    rows = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
    out = []
    for i in range(len(frames) - 1):
        flow = cv2.calcOpticalFlowFarneback(frames[i], frames[i + 1], None,
                                            pyr_scale=0.5, levels=4, winsize=21,
                                            iterations=3, poly_n=7, poly_sigma=1.5, flags=0)
        excl = exclude_masks[i] if exclude_masks is not None else None
        m = road_mask((h, w), horizon_frac, excl)
        ratio = flow[..., 1][m] / np.square(rows[m] - y_h)
        out.append(float(np.median(ratio)) if ratio.size else np.nan)
    return np.asarray(out) * h  # rescale so values are O(1) at typical resolutions


def speed_proxy_fit(frames: list[np.ndarray], horizon_frac: float = 0.45, focal_frac: float = 0.79,
                    exclude_masks: list[np.ndarray] | None = None, trim: float = 0.5,
                    band: tuple[float, float] = (0.10, 0.28), iters: int = 2) -> np.ndarray:
    """Like speed_proxy, but fits forward motion and yaw jointly on both flow components.

    Road-plane flow for forward translation (k = v*dt/(f*h)) plus a small yaw rate w:
        u = k * (x - cx) * (y - y_h)  -  w * f * (1 + ((x - cx) / f)^2)
        v = k * (y - y_h)^2           -  w * (x - cx) * (y - y_h) / f
    Solved by least squares, then refit on the pixels with the smallest residuals
    (drops moving cars and bad flow). focal_frac = f / image width (nuScenes CAM_FRONT: 1266/1600).

    Two fixes for fast driving and low frame rates (v2):
    - band: road rows from horizon + band[0] to horizon + band[1] (fractions of image height).
      Rows nearer the bumper move too far per frame for flow to track, and rows near the
      horizon are dominated by horizon error.
    - guided flow: the next frame is first warped by the current motion estimate (starting
      from the previous pair's), so flow only has to measure a small residual.
    """
    h, w = frames[0].shape
    y_h, cx, f = h * horizon_frac, w / 2, focal_frac * w
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = xs - cx, ys - y_h
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    base = road_band_mask((h, w), horizon_frac, band)
    out, sol = [], np.zeros(2)
    for i in range(len(frames) - 1):
        m = base if exclude_masks is None else base & (exclude_masks[i] == 0)
        if m.sum() < 20:
            out.append(np.nan)
            continue
        A = np.concatenate([np.stack([X[m] * Y[m], -f * (1 + (X[m] / f) ** 2)], 1),
                            np.stack([Y[m] * Y[m], -X[m] * Y[m] / f], 1)])
        cur = sol
        for _ in range(iters):
            mu = cur[0] * X * Y - cur[1] * f * (1 + (X / f) ** 2)
            mv = cur[0] * Y * Y - cur[1] * X * Y / f
            warped = cv2.remap(frames[i + 1], (xs + mu).astype(np.float32), (ys + mv).astype(np.float32),
                               cv2.INTER_LINEAR)
            flow = dis.calc(frames[i], warped, None)
            b = np.concatenate([(mu + flow[..., 0])[m], (mv + flow[..., 1])[m]])
            cur = np.linalg.lstsq(A, b, rcond=None)[0]
            res = np.abs(A @ cur - b)
            keep = res <= np.quantile(res, trim)
            cur = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
        sol = cur
        out.append(float(sol[0]))
    return np.asarray(out) * h  # same units as speed_proxy


def road_band_mask(shape: tuple[int, int], horizon_frac: float, band: tuple[float, float] = (0.10, 0.28),
                   top_half: float = 0.10, bottom_half: float = 0.35) -> np.ndarray:
    """Trapezoid over the ego road between horizon + band[0] and horizon + band[1]."""
    h, w = shape
    y0, y1 = int(h * (horizon_frac + band[0])), int(h * min(horizon_frac + band[1], 0.92))
    mask = np.zeros((h, w), np.uint8)
    poly = np.array([[w * (0.5 - top_half), y0], [w * (0.5 + top_half), y0],
                     [w * (0.5 + bottom_half), y1], [w * (0.5 - bottom_half), y1]], np.int32)
    cv2.fillPoly(mask, [poly], 1)
    return mask.astype(bool)


def smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")
