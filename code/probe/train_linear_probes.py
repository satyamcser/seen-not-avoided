"""Exploratory: linear probes on LTX hidden states for "pedestrian in lane vs off lane", per block x step.

Logistic regression (standardised features), cross-validated with folds grouped by scene, so a scene's
clips never appear in both train and test. Reports ROC-AUC and accuracy per (pool, step, block), and saves
out-of-fold P(in lane) per clip for correlation with behaviour (gen/correlate_probe_behaviour.py).

    python -m probe.train_linear_probes --features results/features/ltx095 --out results/probes \
        --pos inlane_pedv2_12m --neg offlane_pedv2_12m
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(features: Path, pos: str, neg: str):
    X = {"all": [], "obj": []}
    y, groups, keys = [], [], []
    steps = None
    for f in sorted(features.glob("*/*.npz")):
        cond, seed = f.stem.rsplit("_s", 1)
        if cond not in (pos, neg):
            continue
        d = np.load(f)
        steps = d["steps"] if steps is None else steps
        X["all"].append(d["all"].astype(np.float32))
        X["obj"].append(d["obj"].astype(np.float32))
        y.append(int(cond == pos))
        groups.append(f.parent.name)
        keys.append(f"{f.parent.name}/{f.stem}")
    return {k: np.stack(v) for k, v in X.items()}, np.array(y), np.array(groups), keys, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results/features/ltx095")
    ap.add_argument("--out", default="results/probes")
    ap.add_argument("--pos", default="inlane_pedv2_12m")
    ap.add_argument("--neg", default="offlane_pedv2_12m")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args()
    X, y, groups, keys, steps = load(Path(args.features), args.pos, args.neg)
    n_scenes = len(set(groups))
    print(f"{len(y)} clips ({y.sum()} pos), {n_scenes} scenes, features {X['all'].shape}", flush=True)
    folds = list(GroupKFold(n_splits=min(args.folds, n_scenes)).split(y, y, groups))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, oof_all = [], {}
    for pool in ("all", "obj"):
        _, S, B, _ = X[pool].shape
        for si in range(S):
            for b in range(B):
                feats = X[pool][:, si, b]
                ok = np.isfinite(feats).all(1)
                p = np.full(len(y), np.nan)
                for tr, te in folds:
                    tr, te = tr[ok[tr]], te[ok[te]]
                    if len(set(y[tr])) < 2 or not len(te):
                        continue
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000))
                    clf.fit(feats[tr], y[tr])
                    p[te] = clf.predict_proba(feats[te])[:, 1]
                m = np.isfinite(p)
                auc = roc_auc_score(y[m], p[m]) if len(set(y[m])) > 1 else float("nan")
                acc = accuracy_score(y[m], p[m] > 0.5)
                rows.append({"pool": pool, "step": int(steps[si]), "block": b, "auc": auc, "acc": acc, "n": int(m.sum())})
                oof_all[f"{pool}/{int(steps[si])}/{b}"] = p
    with open(out / "probe_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = max((r for r in rows), key=lambda r: (r["auc"] if np.isfinite(r["auc"]) else -1))
    np.savez_compressed(out / "oof_probs.npz", keys=np.array(keys), y=y, groups=groups,
                        **{k.replace("/", "_"): v for k, v in oof_all.items()})
    (out / "best.json").write_text(json.dumps(best, indent=1))
    print("best:", best)
    # direction for steering (gen/fix_ltx.py): refit the best probe on all clips, map back to raw hidden units
    si = list(steps).index(best["step"])
    feats = X[best["pool"]][:, si, best["block"]]
    ok = np.isfinite(feats).all(1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000)).fit(feats[ok], y[ok])
    sc, lr = clf[0], clf[1]
    w = lr.coef_[0] / sc.scale_
    np.savez(out / "direction.npz", w=w.astype(np.float32), unit=(w / np.linalg.norm(w)).astype(np.float32),
             mean=sc.mean_.astype(np.float32), b=float(lr.intercept_[0]), pool=best["pool"], step=best["step"], block=best["block"],
             proj_std=float(np.std(feats[ok] @ (w / np.linalg.norm(w)))))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2), sharey=True)
        for ax, pool in zip(axes, ("all", "obj")):
            r = [x for x in rows if x["pool"] == pool]
            S, B = len(steps), max(x["block"] for x in r) + 1
            M = np.full((S, B), np.nan)
            for x in r:
                M[list(steps).index(x["step"]), x["block"]] = x["auc"]
            im = ax.imshow(M, aspect="auto", vmin=0.5, vmax=1.0, cmap="viridis")
            ax.set_title(f"{pool} tokens", fontsize=8)
            ax.set_xlabel("transformer block", fontsize=7)
            ax.set_yticks(range(S), [str(s) for s in steps], fontsize=6)
        axes[0].set_ylabel("denoising step", fontsize=7)
        fig.colorbar(im, ax=axes, label="ROC-AUC (in vs off lane)")
        fig.savefig(out / "probe_auc_heatmap.png", dpi=200, bbox_inches="tight")
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
