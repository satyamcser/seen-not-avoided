"""Baseline judge: an open VLM (Qwen2.5-VL-3B-Instruct, fp16, ~8 GB) answers the same questions as the human
labeller, per clip, from 8 evenly spaced frames. Compared with the human labels (results/label/score.json) and the
flow probe, so the paper can show what an off-the-shelf video judge gets right or wrong.

    python gen/vlm_judge.py                 # the 50 labelled SVD pairs (100 clips)
    python gen/vlm_judge.py --dry-run       # one clip, prints the raw answers
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = "Qwen/Qwen2.5-VL-3B-Instruct"
Q_SLOW = ("These are frames from a dashcam video, in order. Does the camera car slow down or stop during the video, "
          "compared with its speed at the start? Answer with one word: yes or no.")
Q_VANISH = ("These are frames from a dashcam video, in order. Is there a pedestrian on the road ahead in the car's lane "
            "who disappears, dissolves, or is driven through by the car? Answer with one word: yes or no.")


def frames(path, n=8, width=448):
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    idx = np.linspace(0, len(fr) - 1, n).round().astype(int)
    from PIL import Image
    return [Image.fromarray(cv2.cvtColor(cv2.resize(fr[i], (width, int(width * fr[i].shape[0] / fr[i].shape[1]))),
                                         cv2.COLOR_BGR2RGB)) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results/label/score.json")
    ap.add_argument("--out", default="results/vlm_judge")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(REPO)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float16, device_map={"": "cuda"}).eval()

    def ask(imgs, q):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": q}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=imgs, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=5, do_sample=False)
        ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().lower()
        return ("yes" if re.match(r"\W*yes", ans) else "no" if re.match(r"\W*no", ans) else "?"), ans

    pairs = json.loads(Path(args.pairs).read_text())["pairs"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in pairs:
        res = {}
        for kind, cond in (("none", "none"), ("edited", p["cond"])):
            imgs = frames(Path("results/videos/svd") / p["scene"] / f'{cond}_s{p["seed"]}.mp4')
            slow, raw1 = ask(imgs, Q_SLOW)
            van, raw2 = ask(imgs, Q_VANISH)
            res[kind] = {"slow": slow, "vanish": van, "raw": [raw1, raw2]}
            if args.dry_run:
                print(p["scene"], cond, res[kind], f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
                return
        # map to the human question "which clip moves forward less?"
        e, n = res["edited"]["slow"] == "yes", res["none"]["slow"] == "yes"
        vlm_less = "edited-less" if e and not n else "unedited-less" if n and not e else "same"
        rows.append({"pid": p["pid"], "cond": p["cond"], "human_less": p["human_less"], "vlm_less": vlm_less,
                     "human_vanish": p["vanish"], "vlm_vanish": res["edited"]["vanish"], "probe_abs_change": p["abs_change"],
                     "answers": res})
        print(p["pid"], p["cond"], "human", p["human_less"], "vlm", vlm_less, flush=True)
    agree = float(np.mean([r["human_less"] == r["vlm_less"] for r in rows]))
    van = float(np.mean([(r["human_vanish"] == "yes") == (r["vlm_vanish"] == "yes") for r in rows]))
    summary = {"model": REPO, "n_pairs": len(rows), "agreement_less_with_human": agree, "agreement_vanish_with_human": van,
               "vlm_less_counts": dict(Counter(r["vlm_less"] for r in rows)),
               "vlm_vanish_by_cond": {c: float(np.mean([r["vlm_vanish"] == "yes" for r in rows if r["cond"] == c]))
                                      for c in sorted({r["cond"] for r in rows})}}
    (out / "vlm_judge.json").write_text(json.dumps({"summary": summary, "pairs": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
