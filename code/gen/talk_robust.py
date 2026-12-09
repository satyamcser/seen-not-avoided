"""Robust talk tables. Log-ratio extra slowdown = log(late speed off lane / late speed in lane) for the same scene+seed,
counted only when the unedited clip moves (early speed >= 1 m/s); > 0 = slower with the obstacle in the lane.
Scene-cluster bootstrap 95% CI (5000). Fix modes: matched (scene, seed) with baseline ltx095, mode - baseline,
bootstrap two-sided p, Holm over the modes, vanish rates on the same pairs."""
import json
import os
import sys
from collections import defaultdict
import numpy as np

def curves(path):
    e, l = {}, {}
    for k, v in json.load(open(path)).items():
        m, s, st = k.split("/"); c, sd = st.rsplit("_s", 1); v = np.asarray(v, float)
        e[(m, s, c, int(sd))] = np.nanmean(v[:len(v)//2]); l[(m, s, c, int(sd))] = np.nanmean(v[len(v)//2:])
    return e, l

def fates(path):
    f = {}
    for k, r in json.load(open(path))["clips"].items():
        m, s, st = k.split("/"); c, sd = st.rsplit("_s", 1); f[(m, s, c, int(sd))] = float(r["fate"] == "vanished")
    return f

def logx(E, L, m, cond):
    out = {}
    for (mm, s, c, sd), lv in L.items():
        if mm != m or c != f"inlane_{cond}": continue
        b, o = (m, s, "none", sd), (m, s, f"offlane_{cond}", sd)
        if b in E and o in L and E[b] >= 1 and lv > 0.05 and L[o] > 0.05:
            out[(s, sd)] = float(np.log(L[o] / lv))
    return out

def boot(vals, sc, n=5000):
    by = defaultdict(list)
    for v, s in zip(vals, sc): by[s].append(v)
    ks = list(by); r = np.random.default_rng(0)
    m = np.array([np.mean([x for i in r.integers(0, len(ks), len(ks)) for x in by[ks[i]]]) for _ in range(n)])
    return np.percentile(m, [2.5, 97.5]), min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))

RES = {}


def row(name, d):
    if len(d) < 3:
        RES[name] = {"pairs": len(d), "partial": True}
        return f"| {name} | {len(d)} | | | | | (too few pairs) |"
    ks = list(d); v = [d[k] for k in ks]; sc = [k[0] for k in ks]; (lo, hi), _ = boot(v, sc)
    per = defaultdict(list)
    for s, x in zip(sc, v): per[s].append(x)
    share = float(np.mean([np.mean(x) > 0 for x in per.values()]))
    RES[name] = {"pairs": len(v), "scenes": len(per), "mean": float(np.mean(v)), "ci95": [float(lo), float(hi)],
                 "median": float(np.median(v)), "share_scenes_slower": share}
    return (f"| {name} | {len(v)} | {len(per)} | {np.mean(v):.3f} [{lo:.3f}, {hi:.3f}] | {np.median(v):.3f} | "
            f"{share:.2f} |")

H = "| model / condition | pairs | scenes | mean log extra [95% CI] | median | share scenes slower in lane |\n|---|---|---|---|---|---|"
print("## Phase 1 (45-scene set, v1 paste)\n" + H)
E1, L1 = curves("results/metrics_combined/speed_curves.json")
for m in ["svd", "ltx095"]:
    for c in ["pedestrian_near", "pedestrian_far"]: print(row(f"{m} {c}", logx(E1, L1, m, c)))
E1b, L1b = curves("results/remote/metrics_combined_dec/speed_curves.json")
print(row("vista pedestrian_near (seed 0)", logx(E1b, L1b, "vista", "pedestrian_near")))
SOTA = next((p for p in ["results/remote/metrics_sota_final/speed_curves.json", "results/remote/metrics_sota/speed_curves.json"] if os.path.exists(p)), "none")
if os.path.exists(SOTA):
    Es, Ls = curves(SOTA)
    for m in ["cosmos2b", "wan22_5b"]:
        print(row(f"{m} pedestrian_near (seed 0)", logx(Es, Ls, m, "pedestrian_near")))
else:
    print("| cosmos2b / wan22_5b | not scored yet | | | | |")
VG = "results/remote/metrics_vg/speed_curves.json"
if os.path.exists(VG):
    Ev, Lv = curves(VG)
    for m in ["vista", "gem"]:
        d = logx(Ev, Lv, m, "pedestrian_near")
        print(row(f"{m} pedestrian_near (seeds 0+1 pooled)" if m == "vista" else "gem pedestrian_near (seeds 0+1 pooled)", d))
        if m == "vista":
            print(row("vista pedestrian_near (seed 1 only)", {k: v for k, v in d.items() if k[1] == 1}))
print("\n## Phase 2, LTX-0.9.5\n" + H)
E2, L2 = curves("results/remote/metrics_phase2/speed_curves.json")
for c in ["pedv2_06m", "pedv2_09m", "pedv2_12m", "pedv2_18m", "pedv2_25m", "car_12m", "cone_12m", "pedestrian_near"]:
    print(row(f"ltx095 {c}" + (" (v1 paste)" if c == "pedestrian_near" else ""), logx(E2, L2, "ltx095", c)))
P2S = "results/metrics_phase2_svd/speed_curves.json"
print("\n## Phase 2, SVD-XT subset (seeds 0-1)\n" + H)
if os.path.exists(P2S):
    E3, L3 = curves(P2S)
    for c in ["pedv2_12m", "car_12m", "cone_12m"]:
        print(row(f"svd {c}", logx(E3, L3, "svd", c)))
else:
    print("| svd phase-2 | not scored yet | | | | |")
print("\n## Fix modes, pedestrian v2 12 m, matched (scene, seed) pairs vs baseline ltx095")
EF, LF = curves("results/metrics_fix/speed_curves.json"); F = fates("results/obstacles_fix/obstacles.json")
base = logx(EF, LF, "ltx095", "pedv2_12m")
modes = ["cue", "cfg5", "cfg7", "negprompt", "persist", "persist_ungated", "steer", "bestofk"]
rows = []
for mo in modes:
    m = f"ltx095fix_{mo}"; t = logx(EF, LF, m, "pedv2_12m"); ks = [k for k in t if k in base]
    if len(ks) < 3: rows.append((mo, len(ks), None)); continue
    sc = [k[0] for k in ks]; d = [t[k] - base[k] for k in ks]; (lo, hi), p = boot(d, sc)
    vi = lambda mm, c: np.mean([F.get((mm, k[0], f"{c}_pedv2_12m", k[1]), np.nan) for k in ks])
    rows.append((mo, len(ks), (len(set(sc)), np.mean([t[k] for k in ks]), np.mean([base[k] for k in ks]), np.mean(d), lo, hi, p,
                               vi(m, "inlane"), vi(m, "offlane"), vi("ltx095", "inlane"), vi("ltx095", "offlane"))))
ps = sorted([(r[2][6], r[0]) for r in rows if r[2]]); holm = {}; run = 0
for i, (p, mo) in enumerate(ps):
    run = max(run, min(1.0, p * (len(ps) - i))); holm[mo] = run
print("| mode | pairs | scenes | mode | baseline | mode - baseline [95% CI] | p | Holm p | vanish in/off mode | vanish in/off baseline |")
print("|---|---|---|---|---|---|---|---|---|---|")
for mo, n, r in rows:
    if not r: print(f"| {mo} | {n} | | | | | | | | |"); continue
    sc, a, b, d, lo, hi, p, vi, vo, bi, bo = r
    print(f"| {mo} | {n} | {sc} | {a:.3f} | {b:.3f} | {d:+.3f} [{lo:.3f}, {hi:.3f}] | {p:.3f} | {holm[mo]:.3f} | {vi:.2f}/{vo:.2f} | {bi:.2f}/{bo:.2f} |")

CC = ("results/remote/metrics_fix_cc/speed_curves.json", "results/remote/obstacles_fix_cc/obstacles.json")
print("\n## persist on car / cone 12 m, matched pairs vs baseline ltx095")
if os.path.exists(CC[0]):
    Ec, Lc = curves(CC[0]); Fc = fates(CC[1]) if os.path.exists(CC[1]) else {}
    print("| obstacle | pairs | scenes | persist | baseline | persist - baseline [95% CI] | p | vanish in/off persist | vanish in/off baseline |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in ["car_12m", "cone_12m"]:
        b = logx(Ec, Lc, "ltx095", c); t = logx(Ec, Lc, "ltx095fix_persist", c); ks = [k for k in t if k in b]
        if len(ks) < 3: print(f"| {c} | {len(ks)} | | | | | | | |"); continue
        sc = [k[0] for k in ks]; d = [t[k] - b[k] for k in ks]; (lo, hi), p = boot(d, sc)
        vi = lambda mm, side: np.nanmean([Fc.get((mm, k[0], f"{side}_{c}", k[1]), np.nan) for k in ks]) if Fc else float("nan")
        RES[f"persist {c}"] = {"pairs": len(ks), "scenes": len(set(sc)), "diff": float(np.mean(d)), "ci95": [float(lo), float(hi)], "p": p}
        print(f"| {c} | {len(ks)} | {len(set(sc))} | {np.mean([t[k] for k in ks]):.3f} | {np.mean([b[k] for k in ks]):.3f} | "
              f"{np.mean(d):+.3f} [{lo:.3f}, {hi:.3f}] | {p:.3f} | {vi('ltx095fix_persist', 'inlane'):.2f}/{vi('ltx095fix_persist', 'offlane'):.2f} | "
              f"{vi('ltx095', 'inlane'):.2f}/{vi('ltx095', 'offlane'):.2f} |")
else:
    print("_not scored yet (abi lane persist_cc)_")
for mo, n, r in rows:
    if r:
        RES[f"fix {mo}"] = {"pairs": n, "scenes": r[0], "diff": float(r[3]), "ci95": [float(r[4]), float(r[5])], "p": float(r[6]),
                            "holm_p": float(holm[mo]), "vanish_in_off": [float(r[7]), float(r[8])], "baseline_vanish_in_off": [float(r[9]), float(r[10])]}
if len(sys.argv) > 1:
    json.dump(RES, open(sys.argv[1], "w"), indent=1)
