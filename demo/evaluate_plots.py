"""Charts for the judges. Uses the out-of-fold predictions saved by the main branch."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             f1_score, precision_score, recall_score)

OUT = Path("demo/plots"); OUT.mkdir(parents=True, exist_ok=True)
y = pd.read_csv("outputs/y_train.csv").iloc[:, 0].values
meta = json.load(open("demo/models/meta.json"))
oof = {n: np.load(f"outputs/oof_{n}.npy") for n in ("logreg", "lgbm", "xgb", "lgbm_tuned") if Path(f"outputs/oof_{n}.npy").exists()}
chosen = {"logreg": "logreg", "lgbm": "lgbm", "lgbm_tuned": "lgbm_tuned", "xgb": "xgb"}[meta["model_type"]]
p, thr = oof[chosen], meta["threshold"]

# 1 PR + ROC curves for every model
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n, v in oof.items():
    PrecisionRecallDisplay.from_predictions(y, v, ax=ax[0], name=n)
    RocCurveDisplay.from_predictions(y, v, ax=ax[1], name=n)
ax[0].set_title("Precision-Recall (out-of-fold)"); ax[1].set_title("ROC (out-of-fold)")
fig.tight_layout(); fig.savefig(OUT / "curves.png", dpi=150); plt.close(fig)

# 2 Confusion matrix at the chosen threshold
fig, ax = plt.subplots(figsize=(4, 4))
ConfusionMatrixDisplay.from_predictions(y, (p >= thr).astype(int), ax=ax, colorbar=False)
ax.set_title(f"{chosen} @ threshold {thr}"); fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close(fig)

# 3 F1 / precision / recall versus threshold
ts = np.arange(0.05, 0.96, 0.01)
f1 = [f1_score(y, p >= t) for t in ts]
pr = [precision_score(y, p >= t, zero_division=0) for t in ts]
rc = [recall_score(y, p >= t) for t in ts]
plt.figure(figsize=(6, 4))
plt.plot(ts, f1, label="F1"); plt.plot(ts, pr, label="precision"); plt.plot(ts, rc, label="recall")
plt.axvline(thr, ls="--", c="grey", label="chosen"); plt.xlabel("threshold"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "threshold_curve.png", dpi=150); plt.close()

# 4 Feature importance of the saved model
model = joblib.load("demo/models/fraud_model.joblib")
if meta["model_type"] == "logreg":
    imp = np.abs(model[-1].coef_[0])
else:
    imp = np.asarray(model.feature_importances_, dtype=float)
s = pd.Series(imp, index=meta["feature_cols"]).sort_values().tail(15)
plt.figure(figsize=(6, 5)); s.plot.barh(); plt.title("Top 15 features")
plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()

print("Saved:", sorted(f.name for f in OUT.glob("*.png")))
print(f"{chosen}: F1={f1_score(y, p >= thr):.4f} precision={precision_score(y, p >= thr):.4f} recall={recall_score(y, p >= thr):.4f} at threshold {thr}")
