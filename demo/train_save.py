"""Retrain the chosen model on ALL training rows and SAVE it."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- change this ONE line to your winner ------------
MODEL_TYPE = "lgbm"          # "logreg" | "lgbm" | "lgbm_tuned" | "xgb"
# -----------------------------------------------------

OUT = Path("demo/models")
OUT.mkdir(parents=True, exist_ok=True)

X = pd.read_csv("outputs/X_train.csv").astype(float)
y = pd.read_csv("outputs/y_train.csv").iloc[:, 0]
spw = (y == 0).sum() / (y == 1).sum()

if MODEL_TYPE == "logreg":
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
elif MODEL_TYPE == "lgbm":
    from lightgbm import LGBMClassifier
    model = LGBMClassifier(scale_pos_weight=spw, n_estimators=300, learning_rate=0.05,
                           random_state=42, verbose=-1)
elif MODEL_TYPE == "lgbm_tuned":
    from lightgbm import LGBMClassifier
    params = json.load(open(OUT / "best_params.json"))
    model = LGBMClassifier(scale_pos_weight=spw, random_state=42, verbose=-1, **params)
elif MODEL_TYPE == "xgb":
    from xgboost import XGBClassifier
    model = XGBClassifier(scale_pos_weight=spw, n_estimators=300, learning_rate=0.05,
                          eval_metric="logloss", random_state=42)
else:
    raise SystemExit(f"Unknown MODEL_TYPE: {MODEL_TYPE}")

model.fit(X, y)

t = json.load(open("outputs/threshold.json"))
if isinstance(t, dict):
    t = t["threshold"] if "threshold" in t else list(t.values())[0]

meta = {
    "model_type": MODEL_TYPE,
    "threshold": float(t),
    "feature_cols": list(X.columns),
    "medians": json.load(open("outputs/medians.json")),
}
joblib.dump(model, OUT / "fraud_model.joblib")
json.dump(meta, open(OUT / "meta.json", "w"), indent=2)
print("Saved model:", MODEL_TYPE, "| threshold:", meta["threshold"], "| features:", len(meta["feature_cols"]))
