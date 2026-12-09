# Pre-registration, phase 2: dose-response, compositing, obstacle type

Frozen: 2026-10-29T08:46:13Z (UTC), before any phase-2 frame was generated or any phase-2 clip was rendered.
SHA-256 of this file is recorded in results/prereg_phase2.sha256 at the same time.
Phase-1 results known when writing this: 14-scene pilot (SVD-XT near extra slowdown 0.20 [0.10, 0.31];
pre-registered selectivity 0.115 [0, 0.23]; far no effect; LTX-0.9.5 noisy; old LTX static).

## Data and models
- Scenes: the 45 independent start frames (14 pilot + 31 trainval, results/combined/scenes.json), unchanged.
- Seeds 0 and 1. Models: SVD-XT and LTX-Video 0.9.5 (motion prompt), same settings as phase 1.
  Vista only for the 12 m pedestrian frames, if time allows (secondary).
- Object placement: same flat-ground geometry as phase 1 (probe/make_interventions.object_geometry),
  in lane = lateral offset 0, off lane = kerb side (pedestrian 4.5 m, car 3.2 m, cone 3.0 m).

## Conditions (new frames, all with compositing v2 unless stated)
- pedv2 at 6, 9, 12, 18, 25 m, in lane and off lane (dose-response).
- car (stopped, facing away) and cone at 12 m, in lane and off lane (obstacle type).
- The phase-1 pedestrian (old paste) at 12 m = the existing "near" clips, reused for H2.
- Compositing v2: Lab colour match of the cutout to the surrounding road patch, soft contact shadow
  scaled by box height, blur matched to local sharpness, then SD-1.5 inpainting on a thin edge band only
  (strength 0.3-0.5); object pixels inside the band's inner edge are kept fixed so all conditions of a scene
  show the same object.

## Unchanged definitions (from phase 1)
- Probe speed: flow probe, scale 1.72, <=12 fps, speeds clipped at 0, object boxes of the scene masked.
- Static: unedited early speed < 1 m/s; such scene/seed pairs are excluded.
- Relative change = late speed edited / late speed unedited (same scene, seed) - 1.
- Extra slowdown = relative change off lane - relative change in lane (> 0: slower in lane).
- Pre-registered selectivity = P(brake in lane) - P(brake off lane), brake = relative change < -tau,
  tau = 95th percentile of the relative late-speed difference between seed pairs of moving unedited clips.
- CIs: 95% bootstrap resampling whole scenes (5000 resamples, seed 0).

## Hypotheses and tests (primary, per model)
H1 dose-response. The extra in-lane slowdown grows as the pedestrian gets closer.
- Per scene: mean over seeds of the extra slowdown at each of the 5 distances; Spearman rho(distance, extra slowdown).
- Test: mean per-scene rho with scene-cluster CI. Supported if the CI upper bound < 0.
- Also reported: per-distance mean extra slowdown with CIs, and pre-registered selectivity per distance.

H2 compositing. Better compositing reduces pass-through without removing the effect.
- Compare old paste vs pedv2 at 12 m, same scenes and seeds.
- (a) Pass-through rate (tracker fate "vanished", probe/obstacle_track.py, in-lane clips): paired difference
  old - v2 with scene-cluster CI. Supported if the CI lower bound > 0.
- (b) Extra slowdown: paired difference v2 - old with CI. "Does not shrink" if the CI lower bound > -0.05
  (non-inferiority margin 0.05 in relative-change units).

H3 obstacle type. Compare car and cone with pedv2 at 12 m.
- Extra slowdown and pre-registered selectivity per object type; paired differences car - pedv2 and
  cone - pedv2 with scene-cluster CIs. Two-sided, no direction predicted.

## Multiple comparisons
3 hypotheses x 2 models. Primary claims are stated only where the 95% CI excludes the null; a
Bonferroni-adjusted 99.2% CI (alpha 0.05/6) is reported alongside for each primary test.

## Secondary and post hoc (labelled as such in the report)
- Absolute-threshold selectivity (pooled and per-model tau in m/s).
- Vista results; the LTX text-cue ablation; tracker time-to-contact and growth.
- Human labels on any phase-2 clips; any scene-level or city-level breakdowns.
- Any change to the compositing parameters after the 3-frame visual test is recorded below with a timestamp
  and made before any phase-2 clip is generated.

## Changes log
(none)
- 2026-10-29: car_00 cutout: bright source-road pixels (L>45) removed from the bottom 18% (before any phase-2 clip). Single car and single cone cutout used for all scenes (second candidates had background contamination).
- 2026-10-29 (before any phase-2 clip): the off-lane pedestrian at 6 m (4.5 m lateral) falls outside the camera's
  field of view in all 45 scenes, so it is not generated. H1 is therefore tested on the in-lane condition:
  per scene, Spearman rho(distance, -relative change in lane) over 6/9/12/18/25 m (supported if the mean rho's
  CI lower bound > 0, i.e. closer = more slowdown); the extra slowdown (off - in) is reported for 9-25 m as before.

## Exploratory, not pre-registered (added 2026-10-29, before any phase-2 clip)
"Seen but not avoided": LTX-Video 0.9.5 hidden states (every transformer block, 6 denoising steps, mean-pooled
over all tokens and over the object's box tokens; gen/extract_ltx_features.py) for none / in-lane / off-lane
pedestrian at 12 m, 45 scenes, seeds 0-1. Linear probes (in vs off lane, scene-grouped CV; probe/train_linear_probes.py)
and correlation of out-of-fold probe confidence with extra slowdown and tracker pass-through
(gen/correlate_probe_behaviour.py). Reported as exploratory; no claims depend on them.

## Run log (operational; not part of the frozen hypotheses)
- 2026-10-29 18:10 KST: queue reordered so fast LTX work runs first (gen/run_phase5.sh). Starts after the Friday
  final step (flag results/logs/FRIDAY_FINAL_DONE, ~Fri 30 Oct 18:30). Estimates: SD edge-band inpainting ~1 h;
  ltx095 phase-2 clips (1,170) ~4.5 h; LTX tracker + metrics ~1 h; LTX features (270 clips) ~1.5 h; probes ~0.2 h
  -> probe results ~Sat 31 Oct 03:00; fix experiments (7 modes x 270 clips) ~8 h + VLM judge ~1 h -> ~Sat 12:00;
  SVD phase-2 clips (1,170) ~46 h -> ~Mon 2 Nov 10:00; final tracker + metrics -> ~Mon 12:00.
