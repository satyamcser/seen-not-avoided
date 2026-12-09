"""Position control v2 (5 Dec): non-linear / symmetric box-position features, scene-grouped 5-fold CV.
LTX-0.9.5 phase-2 pedestrian v2 12 m, in vs off lane, frame-0 tracker box (704 px wide frames).
City from the nuScenes log name (n008 = Boston, n015 = Singapore); off_lane_side from scenes.json."""
import json
from collections import Counter
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
W, H = 704.0, 384.0
sc = {s["name"]: s for s in json.load(open("results/combined/scenes.json"))}
clips = json.load(open("results/remote/obstacles_phase2/obstacles.json"))["clips"]
raw, sym, y, g, info = [], [], [], [], []
for k, r in clips.items():
    m, s, st = k.split("/")
    c = st.rsplit("_s", 1)[0]
    if m != "ltx095" or c not in ("inlane_pedv2_12m", "offlane_pedv2_12m"): continue
    b = next((bb for bb in r.get("boxes", []) if bb), None)
    if not b: continue
    xc, w, h, yb = (b[0] + b[2]) / 2 / W, (b[2] - b[0]) / W, (b[3] - b[1]) / H, b[3] / H
    raw.append([xc, yb, w, h]); sym.append([abs(xc - 0.5), w, h, yb])
    y.append(int(c.startswith("inlane"))); g.append(s)
    img = sc.get(s, {}).get("image", "")
    city = "singapore" if "n015" in img else ("boston" if "n008" in img else "unknown")
    info.append((city, sc.get(s, {}).get("off_lane_side"), c, xc))
raw, sym, y, g = map(np.array, (raw, sym, y, g))
def cv(model, X):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        oof[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))
res = {"n": int(len(y)), "scenes": int(len(set(g))),
       "auc_logistic_symmetric": cv(lambda: make_pipeline(StandardScaler(), LogisticRegression()), sym),
       "auc_gbt_raw": cv(lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0), raw),
       "auc_knn_raw": cv(lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(7)), raw),
       "auc_abs_dx_only": float(max(roc_auc_score(y, -sym[:, 0]), roc_auc_score(y, sym[:, 0])))}
side = {}
for city, ols, c, xc in info:
    if c.startswith("offlane"):
        side.setdefault(city, Counter())["right_of_centre" if xc > 0.5 else "left_of_centre"] += 1
        side.setdefault(city + "_scenes_json_off_lane_side", Counter())[str(ols)] += 1
res["offlane_x_side_by_city"] = {k: dict(v) for k, v in side.items()}
res["mean_x_centre"] = {lab: float(np.mean([i[3] for i in info if i[2] == lab])) for lab in ("inlane_pedv2_12m", "offlane_pedv2_12m")}
json.dump(res, open("results/probe_position_control_v2.json", "w"), indent=1)
print(json.dumps(res))
