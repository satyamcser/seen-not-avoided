"""Convert the Vista UNet (SGM / generative-models layout) into a diffusers UNetSpatioTemporalConditionModel.

Vista is a fine-tune of SVD-XT with the same UNet, so the converted weights are checked against the cached
diffusers SVD-XT UNet: identical key set and shapes, and per-tensor correlation (a fine-tune stays close).
Only the action-free, single-condition-frame use is supported here; Vista-only modules are reported and dropped.

    python gen/convert_vista.py --check-names            # metadata only, no tensors loaded
    python gen/convert_vista.py --out models/vista_unet  # writes a diffusers UNet folder (fp16)
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

VISTA = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--OpenDriveLab--Vista/snapshots/*/vista.safetensors"))[0]
SVD = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--stabilityai--stable-video-diffusion-img2vid-xt"
                    "/snapshots/*/unet/diffusion_pytorch_model.fp16.safetensors"))[0]
PREFIX = "model.diffusion_model."
LAYERS = 2  # resnets per down block; SGM puts layers_per_block + 1 entries per level (incl. downsampler)


def resnet_inner(rest: str) -> str:
    if rest.startswith("time_mixer."):
        return rest
    part = "spatial_res_block"
    if rest.startswith("time_stack."):
        part, rest = "temporal_res_block", rest[len("time_stack."):]
    for a, b in (("in_layers.0", "norm1"), ("in_layers.2", "conv1"), ("out_layers.0", "norm2"),
                 ("out_layers.3", "conv2"), ("emb_layers.1", "time_emb_proj"), ("skip_connection", "conv_shortcut")):
        rest = rest.replace(a, b)
    return f"{part}.{rest}"


def attn_inner(rest: str) -> str:
    rest = rest.replace("time_stack", "temporal_transformer_blocks")
    return rest.replace("time_pos_embed.0", "time_pos_embed.linear_1").replace("time_pos_embed.2", "time_pos_embed.linear_2")


def convert_name(k: str, out_has_attn: dict) -> str | None:
    k = k[len(PREFIX):]
    simple = {"time_embed.0": "time_embedding.linear_1", "time_embed.2": "time_embedding.linear_2",
              "label_emb.0.0": "add_embedding.linear_1", "label_emb.0.2": "add_embedding.linear_2",
              "input_blocks.0.0": "conv_in", "out.0": "conv_norm_out", "out.2": "conv_out"}
    for a, b in simple.items():
        if k.startswith(a + "."):
            return b + k[len(a):]
    m = re.match(r"input_blocks\.(\d+)\.(\d+)\.(.*)", k)
    if m:
        i, sub, rest = int(m[1]), int(m[2]), m[3]
        blk, lay = (i - 1) // (LAYERS + 1), (i - 1) % (LAYERS + 1)
        if rest.startswith("op."):
            return f"down_blocks.{blk}.downsamplers.0.conv.{rest[3:]}"
        if sub == 0:
            return f"down_blocks.{blk}.resnets.{lay}.{resnet_inner(rest)}"
        return f"down_blocks.{blk}.attentions.{lay}.{attn_inner(rest)}"
    m = re.match(r"middle_block\.(\d+)\.(.*)", k)
    if m:
        sub, rest = int(m[1]), m[2]
        if sub == 1:
            return f"mid_block.attentions.0.{attn_inner(rest)}"
        return f"mid_block.resnets.{sub // 2}.{resnet_inner(rest)}"
    m = re.match(r"output_blocks\.(\d+)\.(\d+)\.(.*)", k)
    if m:
        i, sub, rest = int(m[1]), int(m[2]), m[3]
        blk, lay = i // (LAYERS + 1), i % (LAYERS + 1)
        if sub == 0:
            return f"up_blocks.{blk}.resnets.{lay}.{resnet_inner(rest)}"
        if sub == 1 and out_has_attn.get(i):
            return f"up_blocks.{blk}.attentions.{lay}.{attn_inner(rest)}"
        if rest.startswith("conv."):
            return f"up_blocks.{blk}.upsamplers.0.{rest}"
    return None  # Vista-only module


def mapping(vkeys):
    out_has_attn = {int(m[1]): True for k in vkeys
                    if (m := re.match(PREFIX.replace(".", r"\.") + r"output_blocks\.(\d+)\.1\.(norm|proj_in)", k))}
    pairs, dropped = {}, []
    for k in vkeys:
        if not k.startswith(PREFIX):
            continue
        n = convert_name(k, out_has_attn)
        if n is None:
            dropped.append(k)
        else:
            pairs[k] = n
    return pairs, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-names", action="store_true")
    ap.add_argument("--out", default="models/vista_unet")
    ap.add_argument("--ckpt", default=None, help="SGM checkpoint (default: Vista); GEM: its gem.safetensors")
    ap.add_argument("--ema", action="store_true", help="read the EMA copy (model_ema.<name without dots>), as GEM ships")
    args = ap.parse_args()

    ckpt = args.ckpt or VISTA
    # EMA weights are stored under flattened names: model.diffusion_model.a.b.c -> model_ema.diffusion_modelabc
    src = (lambda k: "model_ema." + k[len("model."):].replace(".", "")) if args.ema else (lambda k: k)
    with safe_open(ckpt, "pt") as v, safe_open(SVD, "pt") as s:
        vkeys, skeys = list(v.keys()), set(s.keys())
        pairs, dropped = mapping(vkeys)
        new = set(pairs.values())
        print(f"vista unet keys {len(pairs) + len(dropped)}, mapped {len(pairs)}, dropped (Vista-only) {len(dropped)}")
        for d in sorted({".".join(x.split(".")[:3]) for x in dropped}):
            print("  dropped:", d)
        print("missing in converted (in SVD, not produced):", sorted(skeys - new)[:20], len(skeys - new))
        print("unexpected (produced, not in SVD):", sorted(new - skeys)[:20], len(new - skeys))
        bad = [(a, b, v.get_slice(a).get_shape(), s.get_slice(b).get_shape()) for a, b in pairs.items()
               if b in skeys and list(v.get_slice(a).get_shape()) != list(s.get_slice(b).get_shape())]
        print("shape mismatches:", bad[:10], len(bad))
        if args.ema:
            have = set(vkeys)
            miss = [a for a in pairs if src(a) not in have]
            print("EMA twins missing:", len(miss), miss[:3])
        if args.check_names or (skeys - new) or bad:
            return
        # Vista-only modules with no SVD counterpart (action-control adapters) are inert without an action input
        pairs = {a: b for a, b in pairs.items() if b in skeys}

        sd, corr = {}, []
        for a, b in pairs.items():
            t = v.get_tensor(src(a)).to(torch.float16)
            sd[b] = t
            ref = s.get_tensor(b).float().flatten()
            if ref.numel() > 1 and ref.std() > 0:
                corr.append(float(np.corrcoef(t.float().flatten().numpy(), ref.numpy())[0, 1]))
        corr = np.array(corr)
        print(f"per-tensor corr with SVD-XT: median {np.median(corr):.4f}, min {corr.min():.4f}, "
              f"share > 0.9: {np.mean(corr > 0.9):.3f}")

    # write the diffusers checkpoint directly (no second UNet in RAM: 15 GB desktop OOM-killed that path)
    import shutil
    from safetensors.torch import save_file
    Path(args.out).mkdir(parents=True, exist_ok=True)
    assert set(sd) == skeys, "converted keys must equal SVD-XT unet keys"
    save_file({k: t.contiguous() for k, t in sd.items()}, str(Path(args.out) / "diffusion_pytorch_model.fp16.safetensors"))
    shutil.copy(str(Path(SVD).parent / "config.json"), str(Path(args.out) / "config.json"))
    del sd
    # frame-0 time embedding used for the condition frame (VideoUNet.cond_time_stack_embed, Linear-SiLU-Linear)
    from safetensors.torch import save_file
    with safe_open(ckpt, "pt") as v:
        cte = {k[len(PREFIX + "cond_time_stack_embed."):]: v.get_tensor(src(k)).to(torch.float16).contiguous()
               for k in v.keys() if k.startswith(PREFIX + "cond_time_stack_embed.")}
    save_file(cte, str(Path(args.out) / "cond_time_stack_embed.safetensors"))
    print("saved", args.out, "and cond_time_stack_embed", sorted(cte))


if __name__ == "__main__":
    main()
