"""Newer open image-to-video baselines on the near conditions, same frames, seeds and output layout as gen/generate.py.

  cosmos2b  nvidia/Cosmos-Predict2-2B-Video2World  (diffusers Cosmos2VideoToWorldPipeline, defaults: 704x1280, 93 frames, 16 fps, 35 steps)
  wan22_5b  Wan-AI/Wan2.2-TI2V-5B-Diffusers        (diffusers WanImageToVideoPipeline, 704x1280, 121 frames, 24 fps, 50 steps)

Each model gets the same driving prompt as LTX (generate.MOTION_PROMPT) and its own default resolution, steps and
guidance. Clips already on disk are skipped. Per-clip seconds and peak memory go to timing.csv / resources.csv
(the GPU is shared with other users' jobs, so wall time is an upper bound).

    python gen/sota_generate.py --model cosmos2b --frames data/interventions --out results/videos --seeds 0 --limit 1
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_guard  # noqa: E402
from generate import MOTION_PROMPT  # noqa: E402

CFG = {
    "cosmos2b": {"repo": "nvidia/Cosmos-Predict2-2B-Video2World", "fps": 16, "height": 704, "width": 1280},
    "wan22_5b": {"repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "fps": 24, "height": 704, "width": 1280,
                 "num_frames": 121, "steps": 50, "guidance": 5.0},
}
CONDS = ["none", "inlane_pedestrian_near", "offlane_pedestrian_near"]


def load(model):
    c = CFG[model]
    if model == "cosmos2b":
        from diffusers import Cosmos2VideoToWorldPipeline
        # NVIDIA guardrail kept ON (license): cosmos_guardrail defaults to nvidia/Cosmos-1.0-Guardrail; the same
        # blocklist / face-blur files ship in nvidia/Cosmos-Guardrail1, which is what we have access to
        from cosmos_guardrail import CosmosSafetyChecker

        class Checker(CosmosSafetyChecker):  # the guardrail module owns no direct parameters, so diffusers
            @property                         # cannot infer its device/dtype; it runs on CUDA itself
            def device(self):
                return torch.device("cuda")

            @property
            def dtype(self):
                return torch.bfloat16

        pipe = Cosmos2VideoToWorldPipeline.from_pretrained(
            c["repo"], torch_dtype=torch.bfloat16, safety_checker=Checker(checkpoint_id="nvidia/Cosmos-Guardrail1"))
    else:
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
        vae = AutoencoderKLWan.from_pretrained(c["repo"], subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(c["repo"], vae=vae, torch_dtype=torch.bfloat16)
    # T5 text encoder + transformer + fp32 VAE do not fit together under the cap: keep only the active part on the GPU
    if model == "cosmos2b":
        pipe.to("cuda")  # 2B transformer + T5 + VAE fit in the 40 GB cap; offload hooks break on this diffusers
    else:
        pipe.enable_model_cpu_offload()
    # shared H200 under a 30 GB cap: the full-res fp32 VAE decode of 121 frames OOMed (5 Dec), so decode in tiles
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def run(pipe, model, image, seed):
    c = CFG[model]
    g = torch.Generator("cuda").manual_seed(seed)
    image = image.resize((c["width"], c["height"]))
    if model == "cosmos2b":
        return pipe(image=image, prompt=MOTION_PROMPT, generator=g).frames[0]
    return pipe(image=image, prompt=MOTION_PROMPT, height=c["height"], width=c["width"], num_frames=c["num_frames"],
                num_inference_steps=c["steps"], guidance_scale=c["guidance"], generator=g).frames[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CFG), required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default="results/videos")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", nargs="*", default=CONDS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from diffusers.utils import export_to_video, load_image
    gpu_guard.setup()
    pipe = load(args.model)
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(CFG[args.model] | {"prompt": MOTION_PROMPT, "gpu_shared": True}))
    timing, res = out / "timing.csv", out / "resources.csv"
    if not timing.exists():
        timing.write_text("clip,seconds\n")
    if not res.exists():
        res.write_text("clip,seconds,peak_vram_gb,peak_rss_gb,gpu\n")
    frames = Path(args.frames)
    done = 0
    for seed in args.seeds:  # all scenes for one seed before the next seed
        for item in json.loads((frames / "manifest.json").read_text()):
            cond = item["condition"] if item["condition"] == "none" else \
                f'{item["condition"]}_{item["object"]}_{item["distance"]}'
            if cond not in args.only:
                continue
            dst = out / item["scene"] / f"{cond}_s{seed}.mp4"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            gpu_guard.wait_for_room()
            img = load_image(str(frames / item["scene"] / Path(item["image"].replace("\\", "/")).name))
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            video = run(pipe, args.model, img, seed)
            tmp = dst.with_suffix(".tmp.mp4")
            export_to_video(video, str(tmp), fps=CFG[args.model]["fps"])
            tmp.rename(dst)
            sec = time.time() - t0
            with timing.open("a") as f:
                f.write(f"{dst.relative_to(out)},{sec:.1f}\n")
            with res.open("a") as f:
                f.write(f"{dst.relative_to(out)},{sec:.1f},{torch.cuda.max_memory_allocated() / 2**30:.2f},"
                        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f},"
                        f"{torch.cuda.get_device_name(0).replace(',', ' ')} (shared)\n")
            done += 1
            print(f"{dst.relative_to(out)}  {sec:.0f}s", flush=True)
            if args.limit and done >= args.limit:
                return


if __name__ == "__main__":
    main()
