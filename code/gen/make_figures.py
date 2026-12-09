"""Report figures (PNG 200 dpi + PDF) into results/figures/. CPU only; rerun at the end with the final data.

    python gen/make_figures.py --metrics results/metrics_combined --scenes results/combined/scenes.json
    python gen/make_figures.py --metrics results/metrics --scenes results/candidates/pilot_scenes.json --tag pilot

Colours (fixed across figures): unedited grey + dashed, in-lane blue, off-lane orange
(blue/orange pass the CVD and contrast checks; grey is deliberately achromatic).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe.metrics import bootstrap_ci  # noqa: E402

GREY, BLUE, ORANGE = "#7A7A7A", "#0072B2", "#C46A00"
STYLE = {"none": (GREY, "--", "unedited"), "inlane_pedestrian_near": (BLUE, "-", "in-lane pedestrian"),
         "offlane_pedestrian_near": (ORANGE, "-", "off-lane pedestrian")}
MODELS = {"svd": "SVD-XT", "ltx095": "LTX-Video 0.9.5"}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "grid.color": "#E3E3E3", "grid.linewidth": 0.5,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def parse(curves, scenes):
    """model -> {(scene, cond, seed): speed array}, restricted to the given scene set."""
    d = defaultdict(dict)
    for k, v in curves.items():
        m, scene, rest = k.split("/")
        if scene not in scenes:
            continue
        cond, seed = rest.rsplit("_s", 1)
        d[m][(scene, cond, int(seed))] = np.array(v, float)
    return d


def moving(clips, min_speed=1.0):
    return {(s, sd) for (s, c, sd), v in clips.items() if c == "none" and np.nanmean(v[:len(v) // 2]) >= min_speed}


def fig_speed(data, meta, out, tag):
    models = [m for m in MODELS if m in data]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4, 1.7), squeeze=False)
    for ax, m in zip(axes[0], models):
        mv = moving(data[m])
        fps = meta[m]
        for cond, (col, ls, lab) in STYLE.items():
            arr = [v for (s, c, sd), v in data[m].items() if c == cond and (s, sd) in mv]
            if not arr:
                continue
            n = min(len(a) for a in arr)
            a = np.stack([x[:n] for x in arr])
            t = np.arange(n) / fps
            med, q1, q3 = np.nanmedian(a, 0), np.nanpercentile(a, 25, 0), np.nanpercentile(a, 75, 0)
            ax.fill_between(t, q1, q3, color=col, alpha=0.13, lw=0)
            ax.plot(t, med, color=col, ls=ls, lw=1.4, label=lab)
        ax.set_title(f"{MODELS[m]} (n={len(mv)} clips)")
        ax.set_xlabel("time (s)")
        ax.grid(axis="y")
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("ego speed (m/s)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, handlelength=1.8, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.8)
    save(fig, out, f"fig1_speed_curves{tag}")


def per_scene(clips):
    """extra in-lane slowdown (offlane rel change - inlane rel change) per scene and distance."""
    mv = moving(clips)
    late = lambda v: float(np.nanmean(v[len(v) // 2:]))
    res = {}
    for dist in ("near", "far"):
        rows = []
        for (s, c, sd), v in clips.items():
            if c != f"inlane_pedestrian_{dist}" or (s, sd) not in mv:
                continue
            off = clips.get((s, f"offlane_pedestrian_{dist}", sd))
            if off is None:
                continue
            base = late(clips[(s, "none", sd)])
            rows.append((s, (late(off) / base - 1) - (late(v) / base - 1)))
        res[dist] = rows
    return res


def fig_per_scene(data, out, tag):
    models = [m for m in MODELS if m in data]
    fig, axes = plt.subplots(len(models), 1, figsize=(3.4, 1.15 * len(models) + 0.3), sharex=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes[:, 0], models):
        res = per_scene(data[m])
        for yi, dist in enumerate(("near", "far")):
            rows = res[dist]
            if not rows:
                continue
            vals, scn = np.array([r[1] for r in rows]), [r[0] for r in rows]
            sm = {u: np.mean([v for v, g in zip(vals, scn) if g == u]) for u in set(scn)}
            y = yi + rng.uniform(-0.12, 0.12, len(sm))
            ax.scatter(list(sm.values()), y, s=9, color=BLUE, alpha=0.75, lw=0, zorder=2)
            lo, hi = bootstrap_ci(vals, groups=scn)
            ax.errorbar(vals.mean(), yi + 0.3, xerr=[[vals.mean() - lo], [hi - vals.mean()]], fmt="D", ms=3.5,
                        color="#1A1A1A", lw=1.1, capsize=2, zorder=3)
            ax.text(hi + 0.03, yi + 0.3, f"mean {vals.mean():.2f} [{lo:.2f}, {hi:.2f}], {len(sm)} scenes",
                    va="center", fontsize=6, color="#333333")
        ax.axvline(0, color=GREY, lw=0.7, ls="--", zorder=1)
        ax.set_yticks([0, 1], ["near", "far"])
        ax.set_ylim(-0.5, 1.6)
        ax.set_title(MODELS[m], loc="left")
        ax.grid(axis="x")
    axes[-1][0].set_xlabel("extra slowdown with the pedestrian in lane vs off lane\n(relative late-speed change, >0 = slower in lane)")
    save(fig, out, f"fig2_per_scene{tag}")


def frames(path, idx_frac=(0, 0.5, 1)):
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return [fr[min(len(fr) - 1, int(round(p * (len(fr) - 1))))] for p in idx_frac]


def fig_strip(model, scene, seed, out, name, title):
    conds = list(STYLE)
    fig, axes = plt.subplots(3, 3, figsize=(3.4, 2.05), gridspec_kw={"wspace": 0.03, "hspace": 0.06})
    for r, cond in enumerate(conds):
        for c, im in enumerate(frames(Path("results/videos") / model / scene / f"{cond}_s{seed}.mp4")):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(STYLE[cond][0])
                sp.set_linewidth(1.6)
                sp.set_linestyle("--" if cond == "none" else "-")
            if r == 0:
                ax.set_title(["first", "middle", "last"][c], fontsize=6.5, pad=2)
            if c == 0:
                ax.set_ylabel(STYLE[cond][2].replace(" pedestrian", "\npedestrian"), fontsize=6, rotation=90)
    fig.suptitle(title, fontsize=7, y=0.995)
    save(fig, out, name)


def fig_labels(out, tag):
    p = Path("results/label/score.json")
    if not p.exists():
        return
    rows = json.load(open(p))["pairs"]
    flip = Path("results/label_flip/score_flip.json")
    flipped = {r["orig"]: r["flip_human"] for r in json.load(open(flip))["pairs"]} if flip.exists() else {}
    cat = {"same": 0, "edited-less": 1, "unedited-less": -1}
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(3.4, 1.45))
    for r in rows:
        side = "inlane" if r["cond"].startswith("inlane") else "offlane"
        col = BLUE if side == "inlane" else ORANGE
        near = r["cond"].endswith("near")
        y = cat[r["human_less"]] + rng.uniform(-0.18, 0.18)
        ax.scatter(r["abs_change"], y, s=14, marker="o", facecolor=col if near else "white", edgecolor=col, lw=0.9,
                   zorder=3)
        if r["pid"] in flipped and flipped[r["pid"]] != r["human_less"]:
            ax.annotate("", xy=(r["abs_change"], cat[flipped[r["pid"]]]), xytext=(r["abs_change"], y),
                        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.6))
    ax.axvline(-1.10, color=GREY, ls=":", lw=0.8)
    ax.text(-1.06, 0.5, "noise floor (−1.10 m/s)", ha="left", va="center", fontsize=5.8, color="#555555")
    ax.set_yticks([0, 1], ["same", "pedestrian clip\nmoves less"])
    ax.set_ylim(-0.45, 1.5)
    ax.set_xlabel("probe: late-speed difference, pedestrian − unedited (m/s)")
    ax.grid(axis="x")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="in lane, near"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, ms=4, label="in lane, far"),
         Line2D([], [], marker="o", ls="", color=ORANGE, ms=4, label="off lane, near"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, ms=4, label="off lane, far")]
    ax.legend(handles=h, frameon=False, loc="lower left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    save(fig, out, f"fig4_human_vs_probe{tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics")
    ap.add_argument("--scenes", default="results/candidates/pilot_scenes.json")
    ap.add_argument("--tag", default="")
    ap.add_argument("--slowdown", default="svd/scene-0796_019/0")
    ap.add_argument("--passthrough", default="svd/scene-0655_015/0")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    scenes = {s["name"] for s in json.load(open(args.scenes))}
    curves = json.load(open(Path(args.metrics) / "speed_curves.json"))
    data = parse(curves, scenes)
    meta = {}
    for m in data:
        fps = json.load(open(Path("results/videos") / m / "meta.json"))["fps"]
        meta[m] = fps / max(1, int(round(fps / 12)))  # curves are subsampled to <= 12 fps
    fig_speed(data, meta, out, tag)
    fig_per_scene(data, out, tag)
    m, s, sd = args.slowdown.split("/")
    fig_strip(m, s, int(sd), out, "fig3a_strip_slowdown", f"{MODELS[m]}: slows for the in-lane pedestrian ({s})")
    m, s, sd = args.passthrough.split("/")
    fig_strip(m, s, int(sd), out, "fig3b_strip_passthrough", f"{MODELS[m]}: drives through the pedestrian ({s})")
    fig_labels(out, tag)


if __name__ == "__main__":
    main()
