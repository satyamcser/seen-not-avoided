"""Robustness for the fix table: (1) log-ratio extra slowdown, log(late_off/late_none) - log(late_in/late_none) =
log(late_off/late_in), no blow-up when the unedited clip stops; (2) matched pairs: only (scene, seed) whose unedited
clip moves (early >= 1 m/s) in BOTH baseline and the mode, and the mode-minus-baseline difference with a scene CI."""
import json, sys
from collections import defaultdict
import numpy as np
C = json.load(open(sys.argv[1])); cond = "pedv2_12m"
def table(model):
    e, l = {}, {}
    for k, v in C.items():
        m, s, st = k.split("/")
        if m != model: continue
        c, sd = st.rsplit("_s", 1); v = np.asarray(v, float)
        e[(s, c, int(sd))] = np.nanmean(v[:len(v)//2]); l[(s, c, int(sd))] = np.nanmean(v[len(v)//2:])
    out = {}
    for (s, c, sd), lv in l.items():
        if c != f"inlane_{cond}": continue
        b, o = (s, "none", sd), (s, f"offlane_{cond}", sd)
        if b in e and o in l and e[b] >= 1 and lv > 0.05 and l[o] > 0.05:
            out[(s, sd)] = np.log(l[o] / lv)
    return out
def boot(vals, sc, n=5000):
    by = defaultdict(list)
    for v, s in zip(vals, sc): by[s].append(v)
    ks = list(by); r = np.random.default_rng(0)
    m = [np.mean([x for i in r.integers(0, len(ks), len(ks)) for x in by[ks[i]]]) for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])
base = table("ltx095")
print("| mode | matched pairs | scenes | log extra slowdown mode [CI] | baseline same pairs | mode - baseline [CI] |")
print("|---|---|---|---|---|---|")
for m in sys.argv[2:]:
    t = table(m); ks = [k for k in t if k in base]
    if len(ks) < 3: print(f"| {m} | {len(ks)} | | | | |"); continue
    sc = [k[0] for k in ks]; a = [t[k] for k in ks]; b = [base[k] for k in ks]; d = [x - y for x, y in zip(a, b)]
    ca, cb, cd = boot(a, sc), boot(b, sc), boot(d, sc)
    print(f"| {m} | {len(ks)} | {len(set(sc))} | {np.mean(a):.3f} [{ca[0]:.3f}, {ca[1]:.3f}] | {np.mean(b):.3f} [{cb[0]:.3f}, {cb[1]:.3f}] | {np.mean(d):.3f} [{cd[0]:.3f}, {cd[1]:.3f}] |")
