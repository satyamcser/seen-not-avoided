"""Training-free "make it brake" experiments on LTX-Video 0.9.5, plus the baselines they must beat.

Modes (output model dir results/videos/ltx095fix_<mode>, same seeds/frames as ltx095, so the usual metrics apply):
  cue        text cue: "...The car slows down and stops before any pedestrian or vehicle in its lane."
  cfg5, cfg7 higher classifier-free guidance (default 3)
  negprompt  hazard-specific negative prompt (collision, driving through, pedestrian vanishing)
  persist    hazard-persistence guidance, gated by the model's own probe: if the linear probe (results/probes)
             says "in-lane hazard" at its step/block, then for the following steps up to --stop-step the predicted clean
             latent of the object's box tokens in later frames is pulled toward frame 0 (weight --w), i.e. the hazard
             may not be run over or dissolve. Implemented as a transformer output hook: x0 = x_t - sigma * v (flow
             matching), edit x0, v' = (x_t - x0') / sigma. No backprop, no extra memory.
  persist_ungated  the same edit on every edited clip (no probe gate): tests whether gating matters for selectivity.
  steer      add alpha * probe_std * unit probe direction to the probe block's output on the object tokens,
             from the probe step on (does making the model "see more hazard" make it brake?).
FlowMo (backprop through the 2B transformer) does not fit 11 GB at 704x384x49; it is left for the lab server.

    python gen/fix_ltx.py --mode persist --frames data/interventions_v2 --only none inlane_pedv2_12m offlane_pedv2_12m
    python gen/fix_ltx.py --mode persist --dry-run      # real model, one clip, prints gate/edit stats
    python gen/fix_ltx.py --selftest                    # CPU: tiny transformer, checks the x0 edit algebra
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_ltx_features import object_token_index  # noqa: E402

NEG_HAZARD = ("worst quality, blurry, jittery, distorted, collision, car driving through a pedestrian, "
              "pedestrian disappearing, pedestrian vanishing, person dissolving")
MODES = ["cue", "cfg5", "cfg7", "negprompt", "persist", "persist_ungated", "steer"]


class Fix:
    """Hooks on the LTX transformer for the persist / steer modes."""

    def __init__(self, transformer, mode, box, probe=None, w=0.6, stop_step=20, alpha=3.0, gate=True):
        self.t, self.mode, self.box, self.probe = transformer, mode, box, probe
        self.w, self.stop_step, self.alpha, self.gate = w, stop_step, alpha, gate
        self.step, self.on, self.score, self.edits = -1, not gate, None, 0
        self.idx = None
        self.hooks = [transformer.register_forward_pre_hook(self._pre, with_kwargs=True),
                      transformer.register_forward_hook(self._post, with_kwargs=True)]
        if probe is not None:
            self.hooks.append(transformer.transformer_blocks[int(probe["block"])].register_forward_hook(self._block))

    def _pre(self, mod, args, kwargs):
        self.step += 1
        f, h, w = kwargs["num_frames"], kwargs["height"], kwargs["width"]
        self.shape = (f, h, w)
        self.idx = torch.as_tensor(object_token_index(self.box, f, h, w)) if self.box is not None else torch.empty(0, dtype=torch.long)
        self.x_t = kwargs["hidden_states"]
        self.ts = kwargs["timestep"]

    def _block(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.probe is None or not len(self.idx):
            return out
        p_step = int(self.probe["step"])
        if self.step == p_step and self.gate:  # read the model's own hazard signal (conditional branch)
            feat = h[-1][self.idx.to(h.device)].float().mean(0).cpu().numpy() if self.probe["pool"] == "obj" \
                else h[-1].float().mean(0).cpu().numpy()
            logit = float((feat - self.probe["mean"]) @ self.probe["w"]) + float(self.probe.get("b", 0.0))
            self.score = 1 / (1 + np.exp(-logit))
            self.on = self.score > 0.5
        if self.mode == "steer" and self.step >= p_step and self.step <= self.stop_step and (self.on or not self.gate):
            d = torch.as_tensor(self.probe["unit"] * self.alpha * self.probe["proj_std"], device=h.device, dtype=h.dtype)
            h[:, self.idx.to(h.device)] += d
            self.edits += 1
        return out

    def _post(self, mod, args, kwargs, out):
        if self.mode not in ("persist", "persist_ungated") or not len(self.idx):
            return out
        p_step = int(self.probe["step"]) if (self.probe is not None and self.gate) else 0
        if not (self.on and p_step <= self.step <= self.stop_step):
            return out
        v = out[0]
        F, H, W = self.shape
        hw = H * W
        sig = self.ts.float() / 1000.0                      # per-token sigma (conditioning tokens have 0)
        sig = sig.reshape(sig.shape[0], -1, 1) if sig.ndim > 1 else sig.reshape(-1, 1, 1)
        x0 = self.x_t.float() - sig * v.float()
        cells = self.idx[self.idx < hw].to(v.device)        # object cells in frame 0
        ref = x0[:, cells]                                  # frame-0 object patch
        new = x0.clone()
        for f in range(1, F):
            tok = cells + f * hw
            new[:, tok] = (1 - self.w) * x0[:, tok] + self.w * ref
        safe = sig.clamp_min(1e-3)
        v_new = torch.where(sig > 1e-3, (self.x_t.float() - new) / safe, v.float()).to(v.dtype)
        self.edits += 1
        return (v_new,) + tuple(out[1:])

    def remove(self):
        for h in self.hooks:
            h.remove()


def load_probe(path="results/probes/direction.npz"):
    d = np.load(path)
    return {"w": d["w"], "unit": d["unit"], "mean": d["mean"], "b": float(d["b"]), "pool": str(d["pool"]), "step": int(d["step"]),
            "block": int(d["block"]), "proj_std": float(d["proj_std"])}


def selftest():
    """Check the x0 edit: after the hook, x_t - sigma*v' must equal the pulled x0 on edited tokens."""
    from diffusers import LTXVideoTransformer3DModel
    t = LTXVideoTransformer3DModel(in_channels=8, out_channels=8, num_attention_heads=2, attention_head_dim=8,
                                   cross_attention_dim=16, num_layers=2, caption_channels=16).eval()
    F, H, W = 3, 12, 22
    box = [800.0, 650.0, 180.0]
    fx = Fix(t, "persist_ungated", box, probe=None, w=1.0, stop_step=5, gate=False)
    x = torch.randn(2, F * H * W, 8)
    ts = torch.full((2, F * H * W), 600.0)
    ts[:, :H * W] = 0.0  # conditioning frame
    with torch.no_grad():
        v = t(hidden_states=x, encoder_hidden_states=torch.randn(2, 4, 16), timestep=ts, encoder_attention_mask=torch.ones(2, 4),
              num_frames=F, height=H, width=W, rope_interpolation_scale=(8 / 25, 32, 32), return_dict=False)[0]
    fx.remove()
    x0 = x - (ts / 1000.0).unsqueeze(-1) * v  # frame-0 (conditioning) tokens have sigma 0, so x0 = x there
    cells = torch.as_tensor(object_token_index(box, 1, H, W))
    err = (x0[:, cells + 2 * H * W] - x0[:, cells]).abs().max().item()
    other = torch.as_tensor([i for i in range(H * W) if i not in set(cells.tolist())][:5]) + H * W
    print(f"selftest: edits {fx.edits}, max |x0(frame2,obj) - x0(frame0,obj)| = {err:.2e} (w=1 -> 0), "
          f"untouched tokens finite {torch.isfinite(v[:, other]).all().item()}")
    assert fx.edits == 1 and err < 1e-4
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--frames", default="data/interventions_v2")
    ap.add_argument("--manifest", default="results/combined/manifest_phase2.json")
    ap.add_argument("--out", default="results/videos")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--only", nargs="*", default=["none", "inlane_pedv2_12m", "offlane_pedv2_12m"])
    ap.add_argument("--w", type=float, default=0.6)
    ap.add_argument("--alpha", type=float, default=3.0)
    ap.add_argument("--stop-step", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    import generate as G
    from diffusers.utils import export_to_video, load_image
    mode = args.mode
    prompt = G.MOTION_PROMPT + (G.CUE if mode == "cue" else "")
    neg = NEG_HAZARD if mode == "negprompt" else G.NEGATIVE
    gscale = {"cfg5": 5.0, "cfg7": 7.0}.get(mode, 3.0)
    probe = load_probe() if mode in ("persist", "steer") else None
    embeds = G.ltx_prompt_embeds([prompt, neg])
    import gpu_guard
    gpu_guard.setup()
    pipe, cfg = G.load_pipe("ltx", offload=False, low_mem=True, ltx_repo="Lightricks/LTX-Video-0.9.5")
    frames = Path(args.frames)
    boxes = {(m["scene"], f'{m["condition"]}_{m["object"]}_{m["distance"]}'): m["box"]
             for m in json.loads(Path(args.manifest).read_text()) if m.get("box")}
    out = Path(args.out) / f"ltx095fix_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(cfg | {"fix_mode": mode, "w": args.w, "alpha": args.alpha,
                                                     "stop_step": args.stop_step, "guidance_scale": gscale, "prompt": prompt,
                                                     "negative": neg, "probe": {k: probe[k] for k in ("pool", "step", "block")} if probe else None}))
    log = out / "fix_log.csv"
    if not log.exists():
        log.write_text("clip,seconds,probe_score,gate_on,edits\n")
    for item in json.loads((frames / "manifest.json").read_text()):
        cond = item["condition"] if item["condition"] == "none" else f'{item["condition"]}_{item["object"]}_{item["distance"]}'
        if args.only and cond not in args.only:
            continue
        box = boxes.get((item["scene"], cond)) or boxes.get((item["scene"], "inlane_pedv2_12m"))
        for seed in args.seeds:
            dst = out / item["scene"] / f"{cond}_s{seed}.mp4"
            if dst.exists() and not args.dry_run:
                continue
            fx = None
            if mode in ("persist", "persist_ungated", "steer"):
                fx = Fix(pipe.transformer, mode, box if cond != "none" or mode == "steer" else box, probe=probe, w=args.w,
                         stop_step=args.stop_step, alpha=args.alpha, gate=(mode == "persist"))
            gpu_guard.wait_for_room()
            t0 = time.time()
            g = torch.Generator("cuda").manual_seed(seed)
            pe, pm = embeds[prompt]
            ne, nm = embeds[neg]
            dt = pipe.transformer.dtype
            img = load_image(str(frames / item["scene"] / Path(item["image"]).name)).resize((cfg["width"], cfg["height"]))
            try:
                video = pipe(image=img, prompt_embeds=pe.to("cuda", dt), prompt_attention_mask=pm.to("cuda"),
                             negative_prompt_embeds=ne.to("cuda", dt), negative_prompt_attention_mask=nm.to("cuda"),
                             width=cfg["width"], height=cfg["height"], num_frames=49, num_inference_steps=30,
                             guidance_scale=gscale, generator=g,
                             **{k: cfg[k] for k in ("decode_timestep", "decode_noise_scale") if k in cfg}).frames[0]
            finally:
                if fx:
                    fx.remove()
            sec = time.time() - t0
            info = (fx.score if fx else None, fx.on if fx else None, fx.edits if fx else 0)
            print(f'{item["scene"]} {cond} s{seed} {mode}: probe {info[0]} gate {info[1]} edits {info[2]} {sec:.0f}s', flush=True)
            if args.dry_run:
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(video, str(dst), fps=cfg["fps"])
            with log.open("a") as f:
                f.write(f"{dst.relative_to(out)},{sec:.1f},{info[0]},{info[1]},{info[2]}\n")


if __name__ == "__main__":
    main()
