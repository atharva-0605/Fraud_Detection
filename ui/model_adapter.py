"""Bridge between the Streamlit UI and the ML team's files.

The UI never reads files by itself. It only talks to the Backend class here.

Live mode : outputs/model.joblib loads, so real predictions are used.
Demo mode : model is missing, so sample numbers from mock_data.py are used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import mock_data

ROOT = Path(__file__).resolve().parent.parent   # project folder (has scripts/ and outputs/)
OUT = ROOT / "outputs"
if str(ROOT) not in sys.path:                    # lets joblib find scripts/features.py
    sys.path.insert(0, str(ROOT))

RAW_COLUMNS = mock_data.RAW_COLUMNS


# ---------- metric helpers ----------
def metrics_at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = p >= t
    pos = y == 1
    tp = int((pred & pos).sum())
    fp = int((pred & ~pos).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & ~pos).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1,
                flagged=tp + fp, accuracy=(tp + tn) / len(y))


def metric_curve(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    ts = np.round(np.arange(0.05, 0.9501, 0.01), 2)
    rows = [metrics_at(y, p, t) for t in ts]
    return pd.DataFrame({
        "threshold": ts,
        "f1": [r["f1"] for r in rows],
        "precision": [r["precision"] for r in rows],
        "recall": [r["recall"] for r in rows],
    })


def _read_json(name: str):
    path = OUT / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _normalize_comparison(data):
    if isinstance(data, dict):
        if isinstance(data.get("models"), list):
            data = data["models"]
        elif data and all(isinstance(v, dict) for v in data.values()):
            data = [{"model": k, **v} for k, v in data.items()]
        else:
            return None
    if not isinstance(data, list) or not data:
        return None
    df = pd.DataFrame(data)
    df.columns = [str(c).lower() for c in df.columns]
    if "model" not in df and "name" in df:
        df = df.rename(columns={"name": "model"})
    if "best_f1" not in df and "f1" in df:
        df = df.rename(columns={"f1": "best_f1"})
    for c in ["pr_auc", "best_f1", "threshold", "precision", "recall"]:
        if c not in df:
            df[c] = np.nan
    if "model" not in df:
        df["model"] = [f"model_{i + 1}" for i in range(len(df))]
    cols = ["model", "pr_auc", "best_f1", "threshold", "precision", "recall"]
    return df[cols].sort_values("best_f1", ascending=False).reset_index(drop=True)


class Backend:
    def __init__(self):
        self.notes: list[str] = []
        self.model = None
        self.make_features = None
        self.has_model = False
        self._load_model()

        info = _read_json("threshold.json")
        if isinstance(info, dict) and "threshold" in info:
            self.threshold = float(info["threshold"])
            self.winner = str(info.get("winner", "model"))
            self.threshold_source = "live"
        elif self.has_model:
            self.threshold, self.winner, self.threshold_source = 0.5, "model", "live"
            self.notes.append("outputs/threshold.json was not found. Using 0.50 as the cut-off.")
        else:
            demo = mock_data.demo_bundle()
            self.threshold, self.winner = demo["threshold"], demo["winner"]
            self.threshold_source = "demo"

        self.train = self._load_csv("train.csv")
        self.schema, self.cats = self._build_schema()

    # ---------- loading ----------
    def _load_csv(self, name: str):
        path = ROOT / name
        if not path.exists():
            return None
        try:
            return pd.read_csv(path)
        except Exception:
            return None

    def _load_model(self):
        path = OUT / "model.joblib"
        if not path.exists():
            self.notes.append("outputs/model.joblib was not found.")
            return
        try:
            import joblib
            from scripts.features import make_features

            self.model = joblib.load(path)
            self.make_features = make_features
            self.has_model = True
        except Exception as exc:  # show the reason in the UI instead of crashing
            self.notes.append(f"Could not load the model: {exc}")

    def _build_schema(self):
        schema = {k: dict(v) for k, v in mock_data.SCHEMA.items()}
        cats = {k: list(v) for k, v in mock_data.CATEGORIES.items()}
        t = self.train
        if t is not None:
            for c in schema:
                if c in t.columns:
                    s = pd.to_numeric(t[c], errors="coerce").dropna()
                    if len(s):
                        q = s.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
                        schema[c] = dict(min=float(s.min()), q10=float(q[0.1]), q25=float(q[0.25]),
                                         median=float(q[0.5]), q75=float(q[0.75]),
                                         q90=float(q[0.9]), max=float(s.max()))
            for c in cats:
                if c in t.columns:
                    vals = sorted(t[c].dropna().astype(str).unique())
                    if vals:
                        cats[c] = vals
        return schema, cats

    # ---------- scoring ----------
    def _proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.has_model:
            return mock_data.demo_proba(df, self.schema)
        last = None
        for variant in (df, df.drop(columns=["transaction_id"], errors="ignore")):
            try:
                X = self.make_features(variant.copy())
                return np.asarray(self.model.predict_proba(X))[:, 1]
            except Exception as exc:
                last = exc
        raise RuntimeError(f"The model could not score these rows: {last}") from last

    def predict_single(self, row: dict) -> dict:
        data = {"transaction_id": "UI-0001", **{c: row[c] for c in RAW_COLUMNS}}
        p = float(self._proba(pd.DataFrame([data]))[0])
        return dict(prob=p, is_fraud=p >= self.threshold, threshold=self.threshold,
                    flags=self.risk_flags(row))

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        if "transaction_id" not in df.columns:
            raise ValueError("The file needs a 'transaction_id' column.")
        missing = [c for c in RAW_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError("These columns are missing: " + ", ".join(missing))
        p = self._proba(df)
        return pd.DataFrame({
            "transaction_id": df["transaction_id"].to_numpy(),
            "risk": p,
            "fraud": (p >= self.threshold).astype(int),
        })

    def risk_flags(self, row: dict) -> list[str]:
        sc = self.schema
        flags = []
        failed = int(row["failed_attempts"])
        if row["new_device"] and failed > 0:
            flags.append("New device with failed attempts")
        elif row["new_device"]:
            flags.append("New device")
        elif failed >= 2:
            flags.append(f"{failed} failed attempts")
        if 0 <= int(row["transaction_hour"]) <= 5:
            flags.append("Late-night transaction")
        avg, amt = float(row["average_transaction_amount"] or 0), float(row["amount"])
        if avg > 0 and amt > 3 * avg:
            flags.append(f"Amount is {amt / avg:.1f}x the usual average")
        if row["international_transaction"]:
            flags.append("International transaction")
        if row["transactions_last_1h"] >= max(sc["transactions_last_1h"]["q90"], 3):
            flags.append("Many transactions in the last hour")
        if row["location_risk"] >= sc["location_risk"]["q75"]:
            flags.append("High location risk")
        if row["merchant_risk"] >= sc["merchant_risk"]["q75"]:
            flags.append("High merchant risk")
        if row["account_age_days"] <= sc["account_age_days"]["q10"]:
            flags.append("Very new account")
        return flags

    # ---------- performance data ----------
    def threshold_data(self) -> dict:
        """y (true labels) and p (out-of-fold risk scores) for the cut-off slider."""
        p_path, y_path = OUT / f"oof_{self.winner}.npy", OUT / "y_train.npy"
        if p_path.exists():
            p = np.load(p_path)
            p = p[:, 1] if p.ndim == 2 else p
            y = None
            if y_path.exists():
                y = np.load(y_path)
            elif self.train is not None and "fraud" in self.train.columns:
                y = self.train["fraud"].to_numpy()
            if y is None:
                return dict(y=None, p=None, source="live",
                            note="outputs/y_train.npy is missing. Ask a teammate to send it.")
            if len(y) != len(p):
                return dict(y=None, p=None, source="live",
                            note="y_train.npy and the oof file have different lengths.")
            return dict(y=y.astype(int), p=p.astype(float), source="live", note=None)
        if self.threshold_source == "demo":
            d = mock_data.demo_bundle()
            return dict(y=d["y"], p=d["oof"][d["winner"]], source="demo", note=None)
        return dict(y=None, p=None, source="live", note=f"outputs/oof_{self.winner}.npy was not found.")

    def leaderboard(self):
        df = _normalize_comparison(_read_json("model_comparison.json"))
        if df is not None:
            return df, "live"
        return _normalize_comparison(mock_data.demo_bundle()["comparison"]), "demo"

    # ---------- submission checks ----------
    def validate(self, sub: pd.DataFrame, test_df: pd.DataFrame) -> list[dict]:
        sample = self._load_csv("sample_submission.csv")
        ref = sample if sample is not None else test_df
        ref_name = "sample_submission.csv" if sample is not None else "the uploaded file"
        same_ids = set(sub["transaction_id"]) == set(ref["transaction_id"])
        return [
            dict(name="Row count matches", ok=len(sub) == len(ref),
                 detail=f"{len(sub):,} rows, {ref_name} has {len(ref):,}"),
            dict(name="Columns are exactly transaction_id, fraud",
                 ok=list(sub.columns) == ["transaction_id", "fraud"], detail=", ".join(sub.columns)),
            dict(name="IDs match the expected list", ok=same_ids, detail=f"Compared with {ref_name}"),
            dict(name="No duplicate IDs", ok=not sub["transaction_id"].duplicated().any(),
                 detail=f"{int(sub['transaction_id'].duplicated().sum())} duplicates"),
            dict(name="Only 0 and 1 in fraud", ok=set(sub["fraud"].unique()) <= {0, 1},
                 detail="Values: " + ", ".join(str(v) for v in sorted(sub["fraud"].unique()))),
            dict(name="No missing values", ok=not sub.isna().any().any(),
                 detail=f"{int(sub.isna().sum().sum())} missing"),
        ]

    def compare_with_team(self, sub: pd.DataFrame):
        team = self._load_csv("predictions.csv")
        if team is None or not {"transaction_id", "fraud"} <= set(team.columns):
            return None
        m = sub.merge(team[["transaction_id", "fraud"]], on="transaction_id", suffixes=("_ui", "_team"))
        return dict(team_flagged=int(team["fraud"].sum()), ui_flagged=int(sub["fraud"].sum()),
                    compared=len(m), different=int((m["fraud_ui"] != m["fraud_team"]).sum()))

    # ---------- data insights (needs train.csv) ----------
    def insights(self):
        t = self.train
        if t is None or "fraud" not in t.columns:
            return None
        fraud = pd.to_numeric(t["fraud"], errors="coerce").fillna(0).astype(int)
        flag_rates = []
        for col, label in [("new_device", "New device"), ("international_transaction", "International")]:
            if col in t.columns:
                for v in (0, 1):
                    mask = pd.to_numeric(t[col], errors="coerce") == v
                    if mask.any():
                        flag_rates.append((f"{label}: {'Yes' if v else 'No'}", float(fraud[mask].mean())))
        ratio_rows = []
        if {"amount", "average_transaction_amount"} <= set(t.columns):
            avg = t["average_transaction_amount"].fillna(t["average_transaction_amount"].median())
            bins = pd.qcut(t["amount"] / (avg + 1), 5, labels=False, duplicates="drop")
            for i, v in fraud.groupby(bins).mean().items():
                ratio_rows.append((str(int(i) + 1), float(v)))
        return dict(n=len(t), n_fraud=int(fraud.sum()), flag_rates=flag_rates, ratio_rows=ratio_rows)