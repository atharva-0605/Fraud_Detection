"""One class the UI (daksh_ui) can import:  from demo.predictor import FraudPredictor"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from demo.features import prepare

MODEL_DIR = Path(__file__).parent / "models"


class FraudPredictor:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / "fraud_model.joblib")
        self.meta = json.load(open(model_dir / "meta.json"))
        self.cols = self.meta["feature_cols"]
        self.threshold = self.meta["threshold"]

    # ---------- batch ----------
    def predict_df(self, df_raw):
        X = prepare(df_raw, self.meta["medians"], self.cols)
        proba = self.model.predict_proba(X)[:, 1]
        out = pd.DataFrame({"fraud_probability": proba})
        out["fraud"] = (proba >= self.threshold).astype(int)
        return out, X

    # ---------- explanation: which features pushed the score up/down ----------
    def _contributions(self, X):
        t = self.meta["model_type"]
        if t == "logreg":
            scaler, lr = self.model[0], self.model[-1]
            return lr.coef_[0] * scaler.transform(X)
        if t.startswith("lgbm"):
            return self.model.predict(X, pred_contrib=True)[:, :-1]
        import xgboost as xgb
        return self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]

    # ---------- single transaction (what the UI will call) ----------
    def predict_one(self, record: dict, top_k=4):
        out, X = self.predict_df(pd.DataFrame([record]))
        contrib = self._contributions(X)[0]
        order = np.argsort(-np.abs(contrib))[:top_k]
        reasons = [{"feature": self.cols[i], "value": float(X.iloc[0, i]),
                    "effect": "raises risk" if contrib[i] > 0 else "lowers risk",
                    "strength": round(float(contrib[i]), 3)} for i in order]
        return {"fraud_probability": round(float(out.fraud_probability[0]), 4),
                "fraud": int(out.fraud[0]),
                "threshold": self.threshold,
                "top_reasons": reasons}
