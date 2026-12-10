# Seen but Not Avoided: A Counterfactual Hazard Test for Video World Models

**Satyam Mishra** · KAIST  
Course project for **AI.899 Visual Content Creation with Generative Models** (Fall 2026), instructor (lecturer) **Prof. Dr. Seungwook Kim**.

- 🔗 **Project page:** https://satyamcser.github.io/seen-not-avoided/
- 💻 **Code:** [`code/`](code/) (see [`code/README.md`](code/README.md))
- 🎤 **Final talk slides:** [PDF](slides/AI899_final_talk_Satyam_Mishra.pdf) · [PPTX with videos](slides/AI899_final_talk_Satyam_Mishra.pptx)

## Summary
Video world models are increasingly used as driving simulators, yet they are judged on visual realism rather than on whether the simulated car reacts to hazards. We introduce a **counterfactual hazard test**: from a real nuScenes frame we create two edits that differ only in where an obstacle stands (in the ego lane or beside the road, same distance), continue both with a frozen image-to-video model under the same seed, and read out ego speed with a flow-based probe validated against real speed (r = 0.97).

- Across 45 scenes and five frozen models (SVD-XT, Vista, LTX-Video, Cosmos-Predict2, Wan2.2), three models slow selectively by ~20% for a pedestrian 12 m ahead in their lane, with no effect at 25 m.
- None of them brakes: the typical extra slowdown is ~10%, and the pedestrian often vanishes.
- "In lane vs off lane" is linearly readable inside LTX-Video (AUC up to 0.98), partly from image position.
- A training-free, lane-gated latent-persistence edit removes in-lane vanishing (42% → 0%) and adds ~11% slowing, but does not produce braking.

**These models see the hazard but do not avoid it.**

## Quick start
See [`code/README.md`](code/README.md) for setup, run order and which script produces each table.

## Repository
| Path | Content |
|---|---|
| `index.html`, `assets/` | project page (GitHub Pages): results, tables, demo videos |
| `code/` | probes, generation, compositing, fixes and analysis scripts |
| `code/prereg_phase2.md` | pre-registration of the phase-2 hypotheses |
| `slides/` | final talk (7 Dec 2026): PDF and PowerPoint with demo videos |

## Licence
Code: MIT ([`LICENSE`](LICENSE)). Page media and text: CC BY-NC-SA 4.0, non-commercial, because all frames and videos are derived from nuScenes (Motional, CC BY-NC-SA 4.0); see [`MEDIA_LICENSE`](MEDIA_LICENSE). Model weights are not included and stay under their own licences (SVD, Vista, GEM, LTX-Video, Cosmos-Predict2, Wan2.2).

## Citation
```bibtex
@misc{mishra2026seen,
  title  = {Seen but Not Avoided: A Counterfactual Hazard Test for Video World Models},
  author = {Mishra, Satyam},
  year   = {2026},
  note   = {KAIST AI.899 Visual Content Creation with Generative Models, course project},
  url    = {https://satyamcser.github.io/seen-not-avoided/}
}
```

## Acknowledgements
nuScenes (Motional); Stable Video Diffusion (Stability AI); Vista (OpenDriveLab); GEM; LTX-Video (Lightricks); Cosmos-Predict2 (NVIDIA); Wan2.2 (Wan Team).
