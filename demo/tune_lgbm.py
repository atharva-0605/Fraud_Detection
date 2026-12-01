"""Small random search with the SAME 5 folds. Uses train data only (rule 7)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

X = pd.read_csv("outputs/X_train.csv").astype(float)
y = pd.read_csv("outputs/y_train.csv").iloc[:, 0]
spw = (y == 0).sum() / (y == 1).sum()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rng = np.random.RandomState(42)
ts = np.arange(0.05, 0.96, 0.01)

best = None
for i in range(25):
    params = dict(num_leaves=int(rng.choice([4, 7, 15, 31])),
                  n_estimators=int(rng.choice([100, 200, 300, 500])),
                  learning_rate=float(rng.choice([0.01, 0.03, 0.05])),
                  min_child_samples=int(rng.choice([20, 40, 80])),
                  subsample=0.8, subsample_freq=1,
                  colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
                  reg_lambda=float(rng.choice([0, 1, 5, 10])))
    model = LGBMClassifier(scale_pos_weight=spw, random_state=42, verbose=-1, **params)
    p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    f1s = [f1_score(y, p >= t) for t in ts]
    j = int(np.argmax(f1s))
    print(f"trial {i:2d}  best F1={f1s[j]:.4f} at thr={ts[j]:.2f}  {params}")
    if best is None or f1s[j] > best[0]:
        best = (f1s[j], ts[j], params, p)

Path("demo/models").mkdir(parents=True, exist_ok=True)
json.dump(best[2], open("demo/models/best_params.json", "w"), indent=2)
np.save("outputs/oof_lgbm_tuned.npy", best[3])
print("\nBEST F1:", round(best[0], 4), "threshold:", round(float(best[1]), 2), "params:", best[2])
