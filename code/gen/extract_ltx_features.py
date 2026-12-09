"""Exploratory ("seen but not avoided"): LTX-Video 0.9.5 hidden states while it generates a clip.

Forward hooks on every transformer block record, at ~6 evenly spaced denoising steps, the conditional
branch's hidden states mean-pooled (a) over all video tokens and (b) over the tokens whose spatial patch
overlaps the inserted object's box (the same box the speed probe masks), all latent frames.
One float16 .npz per clip, plus the generated video (same settings and seed as the ltx095 runs), so the
features pair with the probe speeds.

    python gen/extract_ltx_features.py --frames data/interventions_v2 --manifest results/combined/manifest_phase2.json \
        --out results/features/ltx095 --only none inlane_pedv2_12m offlane_pedv2_12m
    python gen/extract_ltx_features.py ... --dry-run        # real model, stops after one denoising step
    python gen/extract_ltx_features.py --selftest           # tiny random transformer on CPU, checks hooks + token map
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
NATIVE_W, NATIVE_H = 1600, 900
STEPS = 30
CAPTURE = [0, 6, 12, 18, 24, 29]  # ~6 evenly spaced denoising steps


class Stop(Exception):
    pass


def object_token_index(box, lat_f, lat_h, lat_w):
    """Token indices (all latent frames) whose spatial patch overlaps the object's box.
    Tokens are packed in (frame, height, width) order (LTXImageToVideoPipeline._pack_latents)."""
    x_c, y_b, h = box
    x0, x1, y0, y1 = x_c - 0.2 * h, x_c + 0.2 * h, y_b - h, y_b
    cw, chh = NATIVE_W / lat_w, NATIVE_H / lat_h
    cols = [c for c in range(lat_w) if (c + 1) * cw > x0 and c * cw < x1]
    rows = [r for r in range(lat_h) if (r + 1) * chh > y0 and r * chh < y1]
    return np.array([f * lat_h * lat_w + r * lat_w + c for f in range(lat_f) for r in rows for c in cols], dtype=np.int64)


class Recorder:
    """Hooks: count transformer calls (one per denoising step, CFG batched) and pool every block's output."""

    def __init__(self, transformer, obj_idx_fn, capture=CAPTURE, stop_after=None):
        self.t, self.capture, self.stop_after = transformer, set(capture), stop_after
        self.obj_idx_fn, self.step, self.feats = obj_idx_fn, -1, {}
        self.hooks = [transformer.register_forward_pre_hook(self._pre, with_kwargs=True)]
        self.hooks += [b.register_forward_hook(self._make(i)) for i, b in enumerate(transformer.transformer_blocks)]
        self.hooks.append(transformer.register_forward_hook(self._post))
        self.obj_idx = None

    def _pre(self, mod, args, kwargs):
        self.step += 1
        self.obj_idx = torch.as_tensor(self.obj_idx_fn(kwargs["num_frames"], kwargs["height"], kwargs["width"]))

    def _make(self, i):
        def hook(mod, inp, out):
            if self.step not in self.capture:
                return
            h = out[0] if isinstance(out, tuple) else out
            h = h[-1]  # conditional branch (CFG batch is [uncond, cond])
            allp = h.float().mean(0)
            objp = h[self.obj_idx.to(h.device)].float().mean(0) if len(self.obj_idx) else torch.full_like(allp, float("nan"))
            self.feats.setdefault(self.step, {})[i] = (allp.cpu().numpy().astype(np.float16), objp.cpu().numpy().astype(np.float16))
        return hook

    def _post(self, mod, inp, out):
        if self.stop_after is not None and self.step + 1 >= self.stop_after:
            raise Stop()

    def arrays(self):
        steps = sorted(self.feats)
        nb = len(self.t.transformer_blocks)
        a = np.stack([np.stack([self.feats[s][b][0] for b in range(nb)]) for s in steps])
        o = np.stack([np.stack([self.feats[s][b][1] for b in range(nb)]) for s in steps])
        return np.array(steps), a, o

    def remove(self):
        for h in self.hooks:
            h.remove()


def selftest():
    """Tiny random LTX transformer on CPU: hook shapes, step counting, object-token mapping."""
    from diffusers import LTXVideoTransformer3DModel
    t = LTXVideoTransformer3DModel(in_channels=8, out_channels=8, num_attention_heads=2, attention_head_dim=8,
                                   cross_attention_dim=16, num_layers=3, caption_channels=16).eval()
    F, H, W = 7, 12, 22
    box = [800.0, 650.0, 180.0]
    rec = Recorder(t, lambda f, h, w: object_token_index(box, f, h, w), capture=[0, 1])
    x = torch.randn(2, F * H * W, 8)
    enc, mask = torch.randn(2, 4, 16), torch.ones(2, 4)
    with torch.no_grad():
        for _ in range(3):
            t(hidden_states=x, encoder_hidden_states=enc, timestep=torch.tensor([500.0, 500.0]), encoder_attention_mask=mask,
              num_frames=F, height=H, width=W, rope_interpolation_scale=(8 / 25, 32, 32), return_dict=False)
    steps, a, o = rec.arrays()
    idx = object_token_index(box, F, H, W)
    rows = sorted({(i % (H * W)) // W for i in idx})
    cols = sorted({i % W for i in idx})
    print(f"selftest: steps {steps.tolist()}, all {a.shape}, obj {o.shape}, obj tokens {len(idx)} "
          f"(rows {rows}, cols {cols}, per frame {len(idx) // F}), finite {np.isfinite(a).all() and np.isfinite(o).all()}")
    assert a.shape == (2, 3, 16) and o.shape == (2, 3, 16) and steps.tolist() == [0, 1]
    assert rows == list(range(min(rows), max(rows) + 1)) and 10 <= cols[0] <= 11
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/interventions_v2")
    ap.add_argument("--manifest", default="results/combined/manifest_phase2.json")
    ap.add_argument("--out", default="results/features/ltx095")
    ap.add_argument("--video-out", default="results/videos_feat")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    import generate as G
    from diffusers.utils import export_to_video, load_image
    frames, out = Path(args.frames), Path(args.out)
    manifest = json.loads(Path(args.manifest).read_text())
    boxes = {(m["scene"], f'{m["condition"]}_{m["object"]}_{m["distance"]}'): m["box"] for m in manifest if m.get("box")}
    items = [m for m in json.loads((frames / "manifest.json").read_text())]
    embeds = G.ltx_prompt_embeds([G.MOTION_PROMPT, G.NEGATIVE])
    pipe, cfg = G.load_pipe("ltx", offload=False, low_mem=True, ltx_repo="Lightricks/LTX-Video-0.9.5")
    done = 0
    for item in items:
        cond = item["condition"] if item["condition"] == "none" else f'{item["condition"]}_{item["object"]}_{item["distance"]}'
        if args.only and cond not in args.only:
            continue
        # unedited clips have no object; pool them over the in-lane 12 m box of the same scene for comparability
        box = boxes.get((item["scene"], cond)) or boxes.get((item["scene"], "inlane_pedv2_12m"))
        for seed in args.seeds:
            dst = out / item["scene"] / f"{cond}_s{seed}.npz"
            if dst.exists() and not args.dry_run:
                continue
            rec = Recorder(pipe.transformer, lambda f, h, w: object_token_index(box, f, h, w),
                           stop_after=1 if args.dry_run else None, capture=[0] if args.dry_run else CAPTURE)
            t0 = time.time()
            try:
                video = G.generate(pipe, "ltx", cfg, load_image(str(frames / item["scene"] / Path(item["image"]).name)),
                                   seed, False, embeds, G.MOTION_PROMPT)
            except Stop:
                video = None
            finally:
                rec.remove()
            steps, a, o = rec.arrays()
            print(f'{item["scene"]} {cond} s{seed}: steps {steps.tolist()} all {a.shape} obj {o.shape} '
                  f'obj-tokens {len(rec.obj_idx)} finite {bool(np.isfinite(a).all())} '
                  f'peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB {time.time() - t0:.0f}s', flush=True)
            if args.dry_run:
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, steps=steps, all=a, obj=o, box=np.array(box), n_obj_tokens=len(rec.obj_idx))
            vdst = Path(args.video_out) / "ltx095" / item["scene"] / f"{cond}_s{seed}.mp4"
            vdst.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(video, str(vdst), fps=cfg["fps"])
            done += 1
            if args.limit and done >= args.limit:
                return


if __name__ == "__main__":
    main()
