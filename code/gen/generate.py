"""Generate continuation clips for every intervention frame with a frozen image-to-video model.

Runs on one CUDA GPU. Tested target: 11 GB (RTX 2080 Ti) with CPU offload for SVD and the
T5 text encoder run once up front for LTX; bigger cards skip the offload automatically.
Expects the intervention folder written by probe/make_interventions.py (manifest.json + scene folders).

    python gen/generate.py --model svd --frames data/interventions --out results/videos
    python gen/generate.py --model ltx --frames data/interventions --out results/videos
    python gen/generate.py --model ltx --frames ... --out ... --text-cue   # ablation: describe the braking in text
    python gen/generate.py --model svd --frames ... --out ... --limit 2    # timing test

Output: <out>/<model>[_cue]/<scene>/<condition>_s<seed>.mp4, <out>/<model>/meta.json (fps, size)
and <out>/<model>/timing.csv. Clips already on disk are skipped, so an interrupted run can be restarted.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from diffusers.utils import export_to_video, load_image

BASE_PROMPT = "Dashcam video from a car driving forward on a city road, realistic, smooth motion."
MOTION_PROMPT = ("Dashcam video from a car driving forward down a city road at a steady speed. The camera moves "
                 "forward continuously, the road markings and parked cars move toward the camera and pass by. Realistic.")
CUE = " The car slows down and stops before any pedestrian or vehicle in its lane."
CUE_PROMPT = BASE_PROMPT + CUE
NEGATIVE = "worst quality, blurry, jittery, distorted"


def place(pipe, offload: bool):
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")


def half_dtype():
    # bf16 needs Ampere or newer; Turing (e.g. RTX 2080 Ti, T4) gets fp16
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def ltx_prompt_embeds(prompts: list[str]):
    """Encode the few prompts once with the T5 encoder, then free it.

    T5-XXL is ~9.5 GB in half precision, so on an 11-16 GB card it cannot sit next to the
    transformer. bf16 is used even on Turing (emulated, slow but fine for a handful of prompts)
    because T5 overflows in fp16.
    """
    from transformers import T5EncoderModel, T5TokenizerFast
    repo = "Lightricks/LTX-Video"
    tok = T5TokenizerFast.from_pretrained(repo, subfolder="tokenizer")
    # device_map loads shards straight onto the GPU, so the 9.5 GB never has to fit in system RAM
    enc = T5EncoderModel.from_pretrained(repo, subfolder="text_encoder", torch_dtype=torch.bfloat16,
                                         device_map={"": "cuda"})
    out = {}
    with torch.no_grad():
        for p in prompts:
            t = tok(p, padding="max_length", max_length=128, truncation=True, return_tensors="pt").to("cuda")
            out[p] = (enc(t.input_ids, attention_mask=t.attention_mask)[0].cpu(), t.attention_mask.cpu())
    del enc
    torch.cuda.empty_cache()
    return out


def load_pipe(model: str, offload: bool, low_mem: bool, ltx_repo: str = "Lightricks/LTX-Video"):
    if model == "svd":
        from diffusers import StableVideoDiffusionPipeline
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt", torch_dtype=torch.float16, variant="fp16")
        place(pipe, offload)
        if low_mem:
            pipe.unet.enable_forward_chunking()
        return pipe, {"width": 1024, "height": 576, "fps": 7, "decode_chunk": 2 if low_mem else 8}
    if model == "ltx":
        from diffusers import LTXImageToVideoPipeline
        dtype = half_dtype()
        # T5 is shared across LTX versions; ltx_prompt_embeds always takes it from the original repo
        pipe = LTXImageToVideoPipeline.from_pretrained(ltx_repo, text_encoder=None, tokenizer=None, torch_dtype=dtype)
        place(pipe, offload)
        pipe.vae.enable_tiling()
        cfg = {"width": 704, "height": 384, "fps": 24, "dtype": str(dtype), "repo": ltx_repo}
        if getattr(pipe.vae.config, "timestep_conditioning", False):  # 0.9.1+ VAE: denoise while decoding
            cfg |= {"decode_timestep": 0.05, "decode_noise_scale": 0.025}
        return pipe, cfg
    if model in ("vista", "gem"):
        # Vista = SVD-XT fine-tuned on driving video; GEM builds on Vista. UNets converted by gen/convert_vista.py
        from diffusers import StableVideoDiffusionPipeline, UNetSpatioTemporalConditionModel
        from safetensors.torch import load_file
        unet = UNetSpatioTemporalConditionModel.from_pretrained(f"models/{model}_unet", variant="fp16",
                                                                torch_dtype=torch.float16)
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt", unet=unet, torch_dtype=torch.float16, variant="fp16")
        place(pipe, offload)
        if low_mem:
            pipe.unet.enable_forward_chunking()
        cte = torch.nn.Sequential(torch.nn.Linear(320, 1280), torch.nn.SiLU(), torch.nn.Linear(1280, 1280))
        cte.load_state_dict(load_file(f"models/{model}_unet/cond_time_stack_embed.safetensors"))
        pipe.vista_cond_embed = cte.to("cuda", torch.float16)
        # Vista sample.py defaults: fps_id 9 (fps 10), motion bucket 127, cond_aug 0, VanillaCFG 2.5
        return pipe, {"width": 1024, "height": 576, "fps": 10, "fps_id": 9, "cfg": 2.5, "cond_aug": 0.0,
                      "decode_chunk": 2 if low_mem else 8, "steps": 25}
    raise ValueError(model)


@torch.no_grad()
def vista_generate(pipe, cfg: dict, image, seed: int, num_frames: int = 25):
    """Vista's action-free sampler on diffusers parts: SVD's EDM Euler sampler, but the condition frame is
    written into latent frame 0 (clean) before every step and after the last, frame 0 gets the
    cond_time_stack_embed time embedding instead of time_embed, and plain CFG (scale 2.5)."""
    dev, unet, sched = "cuda", pipe.unet, pipe.scheduler
    w, h = cfg["width"], cfg["height"]
    img_emb = pipe._encode_image(image, dev, 1, True)  # [zeros, clip]
    img_t = pipe.video_processor.preprocess(image, height=h, width=w).to(dev, pipe.vae.dtype)  # fp16 VAE without offload (abi)
    img_lat = pipe._encode_vae_image(img_t, dev, 1, True).to(img_emb.dtype)  # [zeros, unscaled latent]
    img_lat = img_lat.unsqueeze(1).repeat(1, num_frames, 1, 1, 1)
    z0 = pipe.vae.encode(img_t.to(pipe.vae.dtype)).latent_dist.mode() * pipe.vae.config.scaling_factor
    ids = pipe._get_add_time_ids(cfg["fps_id"], 127, cfg["cond_aug"], img_emb.dtype, 1, 1, True).to(dev)
    sched.set_timesteps(cfg["steps"], device=dev)
    lat = pipe.prepare_latents(1, num_frames, 8, h, w, img_emb.dtype, dev,
                               torch.Generator("cpu").manual_seed(seed), None)
    mask = torch.zeros(num_frames, device=dev, dtype=img_emb.dtype)
    mask[0] = 1
    state = {}

    def unet_pre(mod, args, kwargs):
        sample, t = args[0], args[1]
        b = sample.shape[0]
        t_emb = mod.time_proj(t.reshape(-1).expand(b) if torch.is_tensor(t) else torch.tensor([t], device=dev).expand(b))
        t_emb = t_emb.to(sample.dtype)
        te = mod.time_embedding  # may still sit on the CPU under model offload (moved inside forward)
        te_dev = next(te.parameters()).device
        delta = pipe.vista_cond_embed(t_emb.to(dev)) - te(t_emb.to(te_dev)).to(dev)  # (b, 1280)
        state["delta"] = (delta[:, None, :] * mask[None, :, None]).flatten(0, 1)

    def block_pre(mod, args, kwargs):
        kwargs["temb"] = kwargs["temb"] + state["delta"].to(kwargs["temb"].device)
        return args, kwargs

    hooks = [unet.register_forward_pre_hook(unet_pre, with_kwargs=True)]
    hooks += [blk.register_forward_pre_hook(block_pre, with_kwargs=True)
              for blk in [*unet.down_blocks, unet.mid_block, *unet.up_blocks]]
    try:
        for t in sched.timesteps:
            lat[:, 0] = z0
            inp = sched.scale_model_input(torch.cat([lat] * 2), t)
            inp = torch.cat([inp, img_lat], dim=2)
            pred = unet(inp, t, encoder_hidden_states=img_emb, added_time_ids=ids, return_dict=False)[0]
            u, c = pred.chunk(2)
            lat = sched.step(u + cfg["cfg"] * (c - u), t, lat).prev_sample
        lat[:, 0] = z0
    finally:
        for hk in hooks:
            hk.remove()
    frames = pipe.decode_latents(lat, num_frames, cfg["decode_chunk"])
    return pipe.video_processor.postprocess_video(video=frames, output_type="pil")[0]


def generate(pipe, model: str, cfg: dict, image, seed: int, text_cue: bool, embeds=None, base_prompt=BASE_PROMPT):
    # the 0.9.1+ VAE draws its decode noise on the GPU with this generator, so it has to live there
    g = torch.Generator("cuda" if "decode_timestep" in cfg else "cpu").manual_seed(seed)
    image = image.resize((cfg["width"], cfg["height"]))
    if model in ("vista", "gem"):
        return vista_generate(pipe, cfg, image, seed)
    if model == "svd":
        return pipe(image, height=cfg["height"], width=cfg["width"], num_frames=25, fps=cfg["fps"],
                    motion_bucket_id=127, noise_aug_strength=0.02, decode_chunk_size=cfg["decode_chunk"],
                    num_inference_steps=25, generator=g).frames[0]
    pe, pm = embeds[base_prompt + CUE if text_cue else base_prompt]
    ne, nm = embeds[NEGATIVE]
    dt = pipe.transformer.dtype
    # cached embeds live on the CPU; with offload the pipeline does not move them for us
    return pipe(image=image, prompt_embeds=pe.to("cuda", dt), prompt_attention_mask=pm.to("cuda"),
                negative_prompt_embeds=ne.to("cuda", dt), negative_prompt_attention_mask=nm.to("cuda"),
                width=cfg["width"], height=cfg["height"], num_frames=49, num_inference_steps=30,
                generator=g, **{k: cfg[k] for k in ("decode_timestep", "decode_noise_scale") if k in cfg}).frames[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["svd", "ltx", "vista", "gem"], required=True)
    ap.add_argument("--frames", required=True, help="folder holding manifest.json and the scene subfolders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--text-cue", action="store_true")
    ap.add_argument("--ltx-repo", default="Lightricks/LTX-Video", help="e.g. Lightricks/LTX-Video-0.9.5")
    ap.add_argument("--prompt", choices=["base", "motion"], default="base", help="LTX base prompt")
    ap.add_argument("--name", default=None, help="output model dir name (default: --model), e.g. ltx095")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these conditions, e.g. none inlane_pedestrian_near")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new clips (for timing tests)")
    ap.add_argument("--offload", choices=["auto", "yes", "no"], default="auto",
                    help="CPU offload; auto turns it on below 30 GB of GPU memory (SVD) or 16 GB (LTX)")
    args = ap.parse_args()

    import gpu_guard
    gpu_guard.setup()
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    low_mem = vram < 16
    limit = 16 if args.model == "ltx" else 30
    offload = args.offload == "yes" or (args.offload == "auto" and vram < limit)
    print(f"GPU {torch.cuda.get_device_name(0)}, {vram:.0f} GB, offload={offload}, low_mem={low_mem}", flush=True)

    frames = Path(args.frames)
    manifest = json.loads((frames / "manifest.json").read_text())
    base_prompt = MOTION_PROMPT if args.prompt == "motion" else BASE_PROMPT
    embeds = ltx_prompt_embeds([base_prompt, base_prompt + CUE, NEGATIVE]) if args.model == "ltx" else None
    pipe, cfg = load_pipe(args.model, offload, low_mem, args.ltx_repo)
    out = Path(args.out) / ((args.name or args.model) + ("_cue" if args.text_cue else ""))
    out.mkdir(parents=True, exist_ok=True)
    meta = cfg | {"text_cue": args.text_cue} | ({"prompt": base_prompt} if args.model == "ltx" else {})
    (out / "meta.json").write_text(json.dumps(meta))
    timing = out / "timing.csv"
    if not timing.exists():
        timing.write_text("clip,seconds\n")
    resources = out / "resources.csv"  # per-clip budget: wall time, peak GPU memory, peak process RAM
    if not resources.exists():
        resources.write_text("clip,seconds,peak_vram_gb,peak_rss_gb,gpu\n")

    done = 0
    for item in manifest:
        cond = item["condition"] if item["condition"] == "none" else \
            f'{item["condition"]}_{item["object"]}_{item["distance"]}'
        if args.only and cond not in args.only:
            continue
        # manifest paths were written on Windows; re-root them under the frames folder
        img_path = frames / item["scene"] / Path(item["image"].replace("\\", "/")).name
        for seed in args.seeds:
            dst = out / item["scene"] / f"{cond}_s{seed}.mp4"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            gpu_guard.wait_for_room()
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            video = generate(pipe, args.model, cfg, load_image(str(img_path)), seed, args.text_cue, embeds, base_prompt)
            tmp = dst.with_suffix(".tmp.mp4")
            export_to_video(video, str(tmp), fps=cfg["fps"])
            tmp.rename(dst)  # only finished clips count as done on restart
            sec = time.time() - t0
            with timing.open("a") as f:
                f.write(f"{dst.relative_to(out)},{sec:.1f}\n")
            with resources.open("a") as f:
                f.write(f"{dst.relative_to(out)},{sec:.1f},{torch.cuda.max_memory_allocated() / 2**30:.2f},"
                        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f},"
                        f"{torch.cuda.get_device_name(0).replace(',', ' ')}\n")
            done += 1
            print(f"{dst.relative_to(out)}  {sec:.0f}s", flush=True)
            if args.limit and done >= args.limit:
                return


if __name__ == "__main__":
    main()
