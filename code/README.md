# Code: Seen, not avoided — do video world models brake?

Code for the course project of KAIST AI.899 Visual Content Creation with Generative Models (Fall 2026), instructor (lecturer) Prof. Dr. Seungwook Kim. Author: Satyam Mishra. Project page: https://satyamcser.github.io/seen-not-avoided/

A counterfactual hazard test for image-to-video world models: paste an obstacle into the ego lane of a real
nuScenes front-camera frame (or at the same distance beside the road), continue both with a frozen model under the
same seed, and compare ego speed (optical-flow probe) and whether the obstacle survives (tracker).

## Layout
| Path | What |
|---|---|
| `probe/validate_nuscenes.py`, `probe/flow_speed.py` | DIS-flow ego-speed probe and its validation on real nuScenes |
| `probe/select_frames.py`, `probe/make_interventions.py` | pick first frames, paste obstacles (phase 1) |
| `gen/composite_v2.py` | phase-2 compositing: colour/blur match, contact shadow, SD-1.5 edge-band inpainting |
| `gen/generate.py` | SVD-XT, Vista, GEM, LTX-Video clips (`gen/convert_vista.py` converts Vista/GEM weights to diffusers) |
| `gen/sota_generate.py` | Cosmos-Predict2-2B (guardrail on) and Wan2.2-TI2V-5B clips |
| `probe/metrics.py`, `probe/obstacle_track.py` | speed curves / selectivity, and kept / exited / vanished tracking |
| `gen/analyze_phase2.py` | pre-registered phase-2 tests (H1–H3) |
| `gen/extract_ltx_features.py`, `probe/train_linear_probes.py` | LTX hidden-state features and scene-held-out linear probes |
| `gen/probe_position_control*.py` | box-position control for the probes |
| `gen/fix_ltx.py`, `gen/select_best_of_k.py` | training-free fixes (persist, steer, cue, CFG, negative prompt) and best-of-K |
| `gen/talk_tables.py`, `gen/talk_robust.py`, `gen/talk_matched.py` | result tables (log-ratio, matched pairs, Holm) |
| `gen/gpu_guard.py` | optional per-process GPU memory cap for shared servers |

## Quick start
```bash
pip install torch torchvision   # matching your CUDA
pip install -r requirements.txt
python -m probe.validate_nuscenes --dataroot /path/to/nuscenes --method fit --out results/validation
python gen/composite_v2.py --out data/interventions_v2 --inpaint
python gen/generate.py --model ltx --ltx-repo Lightricks/LTX-Video-0.9.5 --prompt motion --name ltx095 --frames data/interventions_v2 --out results/videos
python -m probe.metrics --videos results/videos --manifest results/combined/manifest_phase2.json --scenes results/combined/scenes.json --scale 1.72 --out results/metrics_phase2
python -m probe.obstacle_track --videos results/videos --manifest results/combined/manifest_phase2.json --out results/obstacles_phase2 --models ltx095
python gen/fix_ltx.py --mode persist
```
## Results → report tables
| Report table / figure | Produced by | Output |
|---|---|---|
| Speed-probe validation (r 0.97 / 0.88) | `probe/validate_nuscenes.py` | `results/validation/` |
| SVD-XT pre-registered selectivity (phase 1) | `probe/metrics.py` | `results/metrics_combined/metrics.json` |
| Scoreboard (log extra slowdown, all models) | `gen/talk_robust.py` | `results/talk_robust.md`, `results/talk_final.json` |
| Phase-2 hypotheses H1–H3 (pre-registered in `prereg_phase2.md`) | `gen/analyze_phase2.py` | `results/phase2_ltx095.json`, `results/phase2_svd.json` |
| Vanishing rates | `probe/obstacle_track.py` | `results/obstacles_*/obstacles.json` |
| Probe AUC heatmap | `probe/train_linear_probes.py` | `results/probes/` |
| Position control | `gen/probe_position_control_v2.py` | `results/probe_position_control_v2.json` |
| Fix table (matched pairs, Holm) | `gen/talk_robust.py` | `results/talk_robust.md` |

Run order: validate probe → select frames → make interventions (phase 1) / `composite_v2.py` (phase 2) → generate clips →
`probe.metrics` + `probe.obstacle_track` → `analyze_phase2.py` → features + probes → `fix_ltx.py` → `talk_robust.py`.
Results, videos, data and weights are not in this repo. Licence: MIT (see `../LICENSE` and `LICENSE`).

Data: nuScenes (Motional), CC BY-NC-SA 4.0 — not included; download it from nuscenes.org. Model weights come from their
Hugging Face repos under their own licences (Cosmos-Predict2 and its guardrail require accepting NVIDIA's terms).

