"""Position control for the obstacle-pooled probe: how well does the obstacle's frame-0 box position alone
(x-centre, y-bottom, width; LTX-0.9.5 phase-2, pedestrian v2 12 m, in vs off lane) separate the classes?
Same scene-grouped 5-fold logistic regression as probe/train_linear_probes.py. AUC ~1 here means an
obstacle-pooled probe AUC of 1 is explained by position, not by hazard understanding."""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
clips = json.load(open(sys.argv[1]))["clips"]
X, y, g = [], [], []
for k, r in clips.items():
    m, s, st = k.split("/")
    if m != "ltx095": continue
    c = st.rsplit("_s", 1)[0]
    if c not in ("inlane_pedv2_12m", "offlane_pedv2_12m"): continue
    b = next((bb for bb in r.get("boxes", []) if bb), None)
    if not b: continue
    X.append([(b[0] + b[2]) / 2, b[3], b[2] - b[0]]); y.append(int(c.startswith("inlane"))); g.append(s)
X, y, g = np.array(X), np.array(y), np.array(g)
oof = np.zeros(len(y))
for tr, te in GroupKFold(5).split(X, y, g):
    oof[te] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
print(json.dumps({"n": int(len(y)), "scenes": int(len(set(g))), "auc_box_position_only": float(roc_auc_score(y, oof)),
                  "auc_x_centre_only": float(max(roc_auc_score(y, X[:, 0]), 1 - roc_auc_score(y, X[:, 0])))}))
