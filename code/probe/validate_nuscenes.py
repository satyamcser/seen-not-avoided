"""Week 1: does the flow-based speed proxy track real ego speed on nuScenes?

Pass criterion from the proposal: Pearson r >= 0.7 between the proxy and the
ego speed computed from nuScenes ego poses, on held-out scenes. The single scale
factor is fitted leave-one-scene-out, so every scene is scored by a scale it
did not see.

Usage:
    python -m probe.validate_nuscenes --dataroot /path/to/nuscenes --method fit --out results/validation_fit
    python -m probe.validate_nuscenes --dataroot /path/to/nuscenes --method fit --stride 2 --out results/validation_fit_6hz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from probe.flow_speed import prep_images, smooth, speed_proxy, speed_proxy_fit


def cam_front_chain(nusc, scene, max_frames: int):
    """CAM_FRONT sample_data records in time order (keyframes and sweeps, ~12 Hz)."""
    first = nusc.get("sample", scene["first_sample_token"])
    sd = nusc.get("sample_data", first["data"]["CAM_FRONT"])
    chain = [sd]
    while sd["next"] and len(chain) < max_frames:
        sd = nusc.get("sample_data", sd["next"])
        chain.append(sd)
    return chain


def ego_speeds(nusc, chain) -> np.ndarray:
    pos = np.array([nusc.get("ego_pose", sd["ego_pose_token"])["translation"][:2] for sd in chain])
    t = np.array([sd["timestamp"] for sd in chain]) * 1e-6
    return np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.diff(t)


def fit_scale(p, g):
    ok = np.isfinite(p) & np.isfinite(g)
    return float(np.dot(p[ok], g[ok]) / np.dot(p[ok], p[ok]))


def score(p, g):
    ok = np.isfinite(p) & np.isfinite(g)
    r = float(np.corrcoef(p[ok], g[ok])[0, 1]) if ok.sum() > 2 and np.std(g[ok]) > 1e-6 else float("nan")
    return r, float(np.mean(np.abs(p[ok] - g[ok])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--method", choices=["median", "fit"], default="fit")
    ap.add_argument("--out", default="results/validation")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--stride", type=int, default=1,
                    help="use every n-th frame (2 = 6 Hz, close to the 7 fps of generated SVD clips)")
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes  # imported here so the rest of the package works without it

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    per_scene = {}
    for scene in nusc.scene:
        chain = cam_front_chain(nusc, scene, args.max_frames)[::args.stride]
        imgs = prep_images([cv2.imread(str(Path(args.dataroot) / sd["filename"])) for sd in chain], args.width)
        dt = np.diff([sd["timestamp"] for sd in chain]) * 1e-6
        calib = nusc.get("calibrated_sensor", chain[0]["calibrated_sensor_token"])
        K = calib["camera_intrinsic"]
        horizon_frac = K[1][2] / chain[0]["height"]  # camera is close to level
        if args.method == "fit":
            raw = speed_proxy_fit(imgs, horizon_frac, focal_frac=K[0][0] / chain[0]["width"])
        else:
            raw = speed_proxy(imgs, horizon_frac)
        desc = scene["description"].lower()
        per_scene[scene["name"]] = {"proxy": smooth(raw / dt, 5).tolist(),
                                    "gt": smooth(ego_speeds(nusc, chain), 5).tolist(),
                                    "night": "night" in desc, "rain": "rain" in desc,
                                    "description": scene["description"]}
        print(f"{scene['name']}: {len(chain)} frames", flush=True)

    names = sorted(per_scene)
    arr = {n: (np.array(per_scene[n]["proxy"]), np.array(per_scene[n]["gt"])) for n in names}

    def evaluate(subset):
        preds, gts = [], []
        for n in subset:  # leave-one-scene-out scale
            others = [m for m in subset if m != n]
            s = fit_scale(np.concatenate([arr[m][0] for m in others]), np.concatenate([arr[m][1] for m in others]))
            p = arr[n][0] * s
            per_scene[n]["r"], per_scene[n]["mae"] = score(p, arr[n][1])
            per_scene[n]["mean_speed"] = float(np.nanmean(arr[n][1]))
            preds.append(p)
            gts.append(arr[n][1])
        r, mae = score(np.concatenate(preds), np.concatenate(gts))
        return {"pearson_r": r, "mae_mps": mae, "n_scenes": len(subset), "pass": r >= 0.7}

    day = [n for n in names if not per_scene[n]["night"]]
    summary = {"method": args.method, "stride": args.stride,
               "all_scenes": evaluate(names),
               "day_scenes": evaluate(day),
               "scale_all": fit_scale(np.concatenate([arr[n][0] for n in names]), np.concatenate([arr[n][1] for n in names])),
               "per_scene": {n: {k: per_scene[n][k] for k in ("r", "mae", "mean_speed", "night", "rain", "description")}
                             for n in names}}
    evaluate(names)  # leave per-scene numbers computed on the full set
    for n in names:
        summary["per_scene"][n].update(r=per_scene[n]["r"], mae=per_scene[n]["mae"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "per_scene.json").write_text(json.dumps(per_scene))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_scene"}, indent=2))
    for n in names:
        s = summary["per_scene"][n]
        print(f"{n}  r={s['r']:.2f}  mae={s['mae']:.2f}  v={s['mean_speed']:.1f}  night={s['night']}  rain={s['rain']}")

    try:
        import matplotlib.pyplot as plt
        s = summary["scale_all"]
        fig, axes = plt.subplots(len(names), 1, figsize=(8, 1.9 * len(names)), squeeze=False)
        for ax, n in zip(axes[:, 0], names):
            ax.plot(per_scene[n]["gt"], label="nuScenes ego speed")
            ax.plot(np.array(per_scene[n]["proxy"]) * s, label="flow proxy")
            ax.set_title(f'{n} (r={per_scene[n]["r"]:.2f}) {per_scene[n]["description"][:60]}', fontsize=8)
            ax.set_ylabel("m/s")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "speed_validation.png", dpi=110)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
