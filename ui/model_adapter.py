"""Bridge between the Streamlit UI and the ML team's files.

The UI never reads files by itself. It only talks to the Backend class here.

Live mode       : outputs/model.joblib (or demo/models/fraud_model.joblib) loads.
Demo mock mode  : no saved model exists, so sample numbers from mock_data.py are used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve

import mock_data

ROOT = Path(__file__).resolve().parent.parent   # project folder (has scripts/, demo/, outputs/)
OUT = ROOT / "outputs"
DEMO_DIR = ROOT / "demo"
DEMO_MODELS = DEMO_DIR / "models"
DEMO_PLOTS = DEMO_DIR / "plots"
if str(ROOT) not in sys.path:                    # lets joblib find scripts/features.py & demo/features.py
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


def pr_roc_curves(y: np.ndarray, p: np.ndarray) -> dict:
    """Compute Precision-Recall and ROC curve arrays plus AUC scores."""
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return dict(
        pr_auc=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        precision=prec,
        recall=rec,
        fpr=fpr,
        tpr=tpr,
    )


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _clean_feature_name(name: str) -> str:
    s = str(name)
    for prefix in ("num__", "cat__"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def _pipeline_feature_names(prep) -> list[str]:
    """Extract output feature names from a sklearn ColumnTransformer or Pipeline."""
    try:
        return [_clean_feature_name(n) for n in prep.get_feature_names_out()]
    except Exception:
        pass
    target = prep[-1] if hasattr(prep, "__getitem__") and not hasattr(prep, "transformers_") else prep
    if hasattr(target, "transformers_"):
        names: list[str] = []
        for t_name, trans, cols in target.transformers_:
            if trans == "drop" or t_name == "remainder":
                continue
            cols_list = list(cols)
            if hasattr(trans, "named_steps"):
                if "ohe" in trans.named_steps and hasattr(trans.named_steps["ohe"], "get_feature_names_out"):
                    names.extend(str(c) for c in trans.named_steps["ohe"].get_feature_names_out(cols_list))
                    continue
                last = trans[-1]
                if hasattr(last, "get_feature_names_out"):
                    try:
                        names.extend(_clean_feature_name(c) for c in last.get_feature_names_out(cols_list))
                        continue
                    except Exception:
                        pass
            elif hasattr(trans, "get_feature_names_out"):
                try:
                    names.extend(_clean_feature_name(c) for c in trans.get_feature_names_out(cols_list))
                    continue
                except Exception:
                    pass
            names.extend(str(c) for c in cols_list)
        return names
    return []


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


def available_model_sources() -> list[str]:
    sources = []
    if (OUT / "model.joblib").exists():
        sources.append("outputs")
    if (DEMO_MODELS / "fraud_model.joblib").exists() and (DEMO_MODELS / "meta.json").exists():
        sources.append("demo_saved")
    return sources


class Backend:
    def __init__(self, model_source: str = "auto"):
        self.notes: list[str] = []
        self.model = None
        self.make_features = None
        self.demo_prepare = None
        self.demo_meta = None
        self.has_model = False
        self.model_source = "mock"
        self._load_model(model_source)

        if self.model_source == "demo_saved" and self.demo_meta is not None:
            self.threshold = float(self.demo_meta.get("threshold", 0.5))
            self.winner = str(self.demo_meta.get("model_type", "demo_saved"))
            self.threshold_source = "demo_saved"
        else:
            info = _read_json(OUT / "threshold.json")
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
        self.test = self._load_csv("test.csv")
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

    def _load_model(self, model_source: str = "auto"):
        out_path = OUT / "model.joblib"
        demo_path = DEMO_MODELS / "fraud_model.joblib"
        demo_meta_path = DEMO_MODELS / "meta.json"

        want_demo = model_source == "demo_saved" or (model_source == "auto" and not out_path.exists() and demo_path.exists())
        if want_demo:
            if not (demo_path.exists() and demo_meta_path.exists()):
                self.notes.append("demo/models/fraud_model.joblib or meta.json was not found.")
                return
            try:
                import joblib
                from demo.features import prepare

                self.model = joblib.load(demo_path)
                self.demo_meta = _read_json(demo_meta_path)
                self.demo_prepare = prepare
                self.has_model = True
                self.model_source = "demo_saved"
            except Exception as exc:
                self.notes.append(f"Could not load the demo model: {exc}")
            return

        if not out_path.exists():
            self.notes.append("outputs/model.joblib was not found.")
            return
        try:
            import joblib
            from scripts.features import make_features

            self.model = joblib.load(out_path)
            self.make_features = make_features
            self.has_model = True
            self.model_source = "outputs"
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
    def _prepare_demo_X(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.drop(columns=["transaction_id", "fraud"], errors="ignore")
        return self.demo_prepare(work, self.demo_meta["medians"], self.demo_meta["feature_cols"])

    def _proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.has_model:
            return mock_data.demo_proba(df, self.schema)
        if self.model_source == "demo_saved":
            try:
                X = self._prepare_demo_X(df)
                return np.asarray(self.model.predict_proba(X))[:, 1]
            except Exception as exc:
                raise RuntimeError(f"The demo model could not score these rows: {exc}") from exc
        last = None
        for variant in (df, df.drop(columns=["transaction_id"], errors="ignore")):
            try:
                X = self.make_features(variant.copy())
                return np.asarray(self.model.predict_proba(X))[:, 1]
            except Exception as exc:
                last = exc
        raise RuntimeError(f"The model could not score these rows: {last}") from last

    def _contributions(self, df_one: pd.DataFrame) -> list[tuple[str, float, float]]:
        """Return [(feature_name, feature_value, signed_contribution), ...] for one row."""
        if not self.has_model:
            r = df_one.iloc[0]
            med = lambda k: float(self.schema[k]["median"])
            val = lambda k: float(pd.to_numeric(r[k], errors="coerce") if pd.notna(r[k]) else med(k))
            ratio = val("amount") / (val("average_transaction_amount") + 1.0)
            hour = val("transaction_hour")
            items = [
                ("new_device", val("new_device"), 1.1 * val("new_device")),
                ("international_transaction", val("international_transaction"), 0.6 * val("international_transaction")),
                ("failed_attempts", val("failed_attempts"), 0.35 * val("failed_attempts")),
                ("location_risk", val("location_risk"), 1.6 * (val("location_risk") - 0.5)),
                ("merchant_risk", val("merchant_risk"), 1.4 * (val("merchant_risk") - 0.5)),
                ("is_night", float(hour <= 5), 0.9 * float(hour <= 5)),
                ("amount_to_avg", ratio, 0.3 * min(ratio, 6.0)),
                ("transactions_last_1h", val("transactions_last_1h"), 0.25 * val("transactions_last_1h")),
                ("account_age_days", val("account_age_days"), -0.0003 * val("account_age_days")),
            ]
            return items

        if self.model_source == "demo_saved":
            X = self._prepare_demo_X(df_one)
            t = self.demo_meta["model_type"]
            if t == "logreg":
                scaler, lr = self.model[0], self.model[-1]
                contrib = (lr.coef_[0] * scaler.transform(X))[0]
            elif str(t).startswith("lgbm"):
                contrib = self.model.predict(X, pred_contrib=True)[0, :-1]
            else:
                import xgboost as xgb
                contrib = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0, :-1]
            return [(c, float(X.iloc[0][c]), float(v)) for c, v in zip(X.columns, contrib)]

        # Pipeline from outputs/model.joblib
        X_feat = self.make_features(df_one.copy())
        if hasattr(self.model, "named_steps") and len(self.model.steps) >= 2:
            prep = self.model[:-1]
            clf = self.model[-1]
            Z = np.asarray(prep.transform(X_feat))
            names = _pipeline_feature_names(prep)
            if len(names) != Z.shape[1]:
                names = [f"f_{i}" for i in range(Z.shape[1])]
            if hasattr(clf, "coef_"):
                contrib = clf.coef_[0] * Z[0]
            elif hasattr(clf, "predict") and "lgbm" in type(clf).__name__.lower():
                contrib = clf.predict(Z, pred_contrib=True)[0, :-1]
            elif hasattr(clf, "get_booster"):
                import xgboost as xgb
                contrib = clf.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[0, :-1]
            else:
                return []
            def _display_val(fname: str, zval: float) -> float:
                if fname in X_feat.columns:
                    return float(X_feat.iloc[0][fname])
                for cat_col in ("transaction_type", "device_type"):
                    prefix = f"{cat_col}_"
                    if fname.startswith(prefix):
                        return 1.0 if str(X_feat.iloc[0][cat_col]) == fname[len(prefix):] else 0.0
                return float(zval)

            return [(n, _display_val(n, float(Z[0, i])), float(contrib[i])) for i, n in enumerate(names)]
        return []

    def top_reasons(self, row: dict, top_k: int = 5) -> list[dict]:
        """Top positive/negative drivers for a single transaction (from demo/predictor.py)."""
        data = {"transaction_id": "UI-0001", **{c: row[c] for c in RAW_COLUMNS}}
        df_one = pd.DataFrame([data])
        try:
            items = self._contributions(df_one)
        except Exception:
            return []
        if not items:
            return []
        order = np.argsort([-abs(c[2]) for c in items])[:top_k]
        reasons = []
        for idx in order:
            feat, val, strength = items[int(idx)]
            if abs(strength) < 1e-6:
                continue
            reasons.append({
                "feature": feat,
                "value": round(val, 4),
                "effect": "raises risk" if strength > 0 else "lowers risk",
                "strength": round(float(strength), 3),
            })
        return reasons

    def predict_single(self, row: dict, top_k: int = 5) -> dict:
        data = {"transaction_id": "UI-0001", **{c: row[c] for c in RAW_COLUMNS}}
        p = float(self._proba(pd.DataFrame([data]))[0])
        return dict(
            prob=p,
            is_fraud=p >= self.threshold,
            threshold=self.threshold,
            flags=self.risk_flags(row),
            reasons=self.top_reasons(row, top_k=top_k),
        )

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

    # ---------- test.csv single-row loader (from demo/predict_demo.py) ----------
    def test_transaction_ids(self) -> list[str]:
        if self.test is None or "transaction_id" not in self.test.columns:
            return []
        return self.test["transaction_id"].astype(str).tolist()

    def get_test_row(self, tx_id: str | None = None, seed: int | None = None) -> tuple[str, dict] | None:
        if self.test is None or len(self.test) == 0:
            return None
        if tx_id is not None and "transaction_id" in self.test.columns:
            sub = self.test[self.test["transaction_id"].astype(str) == str(tx_id)]
            row = sub.iloc[0] if len(sub) else self.test.iloc[0]
        else:
            row = self.test.sample(1, random_state=seed).iloc[0]
        tid = str(row.get("transaction_id", "ROW-0"))
        out = {}
        for col in RAW_COLUMNS:
            val = row[col]
            if col in ("transaction_type", "device_type"):
                sval = "Unknown" if pd.isna(val) else str(val)
                out[col] = sval if sval in self.cats[col] else self.cats[col][0]
            elif col in ("new_device", "international_transaction"):
                out[col] = bool(int(val)) if pd.notna(val) else False
            elif col in ("transaction_hour", "failed_attempts", "account_age_days",
                         "previous_transactions", "transactions_last_1h"):
                v = self.schema[col]["median"] if pd.isna(val) else float(val)
                out[col] = int(round(v))
            else:
                v = self.schema[col]["median"] if pd.isna(val) else float(val)
                out[col] = float(round(v, 2))
        return tid, out

    # ---------- performance data ----------
    def _load_y_train(self) -> np.ndarray | None:
        y_npy = OUT / "y_train.npy"
        y_csv = OUT / "y_train.csv"
        if y_npy.exists():
            return np.load(y_npy).astype(int)
        if y_csv.exists():
            return pd.read_csv(y_csv).iloc[:, 0].to_numpy().astype(int)
        if self.train is not None and "fraud" in self.train.columns:
            return pd.to_numeric(self.train["fraud"], errors="coerce").fillna(0).astype(int).to_numpy()
        return None

    def all_oof_data(self) -> dict:
        """Load true labels and all available OOF score arrays for PR/ROC comparison."""
        y = self._load_y_train()
        oof: dict[str, np.ndarray] = {}
        if y is not None:
            candidates: dict[str, Path] = {}
            for p in sorted(OUT.glob("oof_*.npy")):
                candidates[p.stem[len("oof_"):]] = p
            demo_oof = DEMO_MODELS / "oof_lgbm_tuned.npy"
            if demo_oof.exists():
                candidates["lgbm_tuned (demo)"] = demo_oof
            for name, path in candidates.items():
                try:
                    arr = np.load(path)
                    arr = arr[:, 1] if arr.ndim == 2 else arr
                    if len(arr) == len(y):
                        oof[name] = arr.astype(float)
                except Exception:
                    continue
        if oof and y is not None:
            return dict(y=y, oof=oof, source="live", note=None)
        if self.threshold_source == "demo" or not oof:
            d = mock_data.demo_bundle()
            if not self.has_model:
                return dict(y=d["y"], oof=d["oof"], source="demo", note=None)
        return dict(y=y, oof={}, source="live", note="No matching out-of-fold files found in outputs/.")

    def threshold_data(self, model_name: str | None = None) -> dict:
        """y (true labels) and p (out-of-fold risk scores) for the cut-off slider."""
        target = model_name or self.winner
        p_path = OUT / f"oof_{target}.npy"
        if not p_path.exists() and target == "lgbm_tuned (demo)":
            p_path = DEMO_MODELS / "oof_lgbm_tuned.npy"
        if not p_path.exists() and target == "lgbm_tuned" and (DEMO_MODELS / "oof_lgbm_tuned.npy").exists():
            p_path = DEMO_MODELS / "oof_lgbm_tuned.npy"

        if p_path.exists():
            p = np.load(p_path)
            p = p[:, 1] if p.ndim == 2 else p
            y = self._load_y_train()
            if y is None:
                return dict(y=None, p=None, source="live",
                            note="outputs/y_train.npy is missing. Ask a teammate to send it.")
            if len(y) != len(p):
                return dict(y=None, p=None, source="live",
                            note="y_train.npy and the oof file have different lengths.")
            return dict(y=y.astype(int), p=p.astype(float), source="live", note=None)
        if self.threshold_source == "demo":
            d = mock_data.demo_bundle()
            sel = target if target in d["oof"] else d["winner"]
            return dict(y=d["y"], p=d["oof"][sel], source="demo", note=None)
        return dict(y=None, p=None, source="live", note=f"outputs/oof_{target}.npy was not found.")

    def leaderboard(self):
        df = _normalize_comparison(_read_json(OUT / "model_comparison.json"))
        if df is not None:
            return df, "live"
        return _normalize_comparison(mock_data.demo_bundle()["comparison"]), "demo"

    def feature_importance(self, top_n: int = 15) -> pd.DataFrame | None:
        """Top N features for the currently loaded model (from demo/evaluate_plots.py)."""
        if not self.has_model:
            return None
        try:
            if self.model_source == "demo_saved" and self.demo_meta is not None:
                cols = list(self.demo_meta["feature_cols"])
                if self.demo_meta["model_type"] == "logreg":
                    imp = np.abs(self.model[-1].coef_[0])
                else:
                    imp = np.asarray(self.model.feature_importances_, dtype=float)
                return (
                    pd.DataFrame({"feature": cols, "importance": imp})
                    .sort_values("importance", ascending=False)
                    .head(top_n)
                    .reset_index(drop=True)
                )

            if hasattr(self.model, "named_steps") and len(self.model.steps) >= 2:
                prep = self.model[:-1]
                clf = self.model[-1]
                names = _pipeline_feature_names(prep)
                if hasattr(clf, "coef_"):
                    imp = np.abs(clf.coef_[0])
                elif hasattr(clf, "feature_importances_"):
                    imp = np.asarray(clf.feature_importances_, dtype=float)
                else:
                    return None
                if len(names) != len(imp):
                    names = [f"f_{i}" for i in range(len(imp))]
                return (
                    pd.DataFrame({"feature": names, "importance": imp})
                    .sort_values("importance", ascending=False)
                    .head(top_n)
                    .reset_index(drop=True)
                )
        except Exception:
            return None
        return None

    # ---------- submission & demo consistency checks ----------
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

    def check_predictor(self, scored: pd.DataFrame | None = None, df_in: pd.DataFrame | None = None) -> list[dict]:
        """Consistency checks from demo/check_predictor.py against outputs/test_ids.csv, test_proba.npy, predictions.csv."""
        checks = []
        if scored is None:
            if self.test is None:
                return [dict(name="test.csv available", ok=False, detail="test.csv not found in project root")]
            df_in = self.test
            scored = self.score_batch(df_in)

        ids_path = OUT / "test_ids.csv"
        if ids_path.exists():
            try:
                ref_ids = pd.read_csv(ids_path)["transaction_id"].astype(str).to_numpy()
                cur_ids = scored["transaction_id"].astype(str).to_numpy()
                same_order = len(ref_ids) == len(cur_ids) and bool((ref_ids == cur_ids).all())
                checks.append(dict(
                    name="Row order matches outputs/test_ids.csv",
                    ok=same_order,
                    detail="Exact match" if same_order else f"Mismatch ({len(cur_ids):,} vs {len(ref_ids):,})",
                ))
            except Exception as exc:
                checks.append(dict(name="Row order matches outputs/test_ids.csv", ok=False, detail=str(exc)))
        elif self.test is not None and df_in is not None and len(df_in) == len(self.test):
            same_order = bool((self.test["transaction_id"].astype(str).to_numpy() ==
                               scored["transaction_id"].astype(str).to_numpy()).all())
            checks.append(dict(
                name="Row order matches test.csv",
                ok=same_order,
                detail="Exact match" if same_order else "Order differs from test.csv",
            ))

        proba_path = OUT / "test_proba.npy"
        if proba_path.exists():
            ref_p = np.load(proba_path)
            if len(ref_p) == len(scored):
                max_diff = float(np.abs(ref_p - scored["risk"].to_numpy()).max())
                checks.append(dict(
                    name="Probabilities match outputs/test_proba.npy",
                    ok=max_diff < 1e-6,
                    detail=f"max diff = {max_diff:.2e}",
                ))
            else:
                checks.append(dict(
                    name="Probabilities match outputs/test_proba.npy",
                    ok=False,
                    detail=f"Length {len(scored):,} vs {len(ref_p):,}",
                ))

        preds_path = ROOT / "predictions.csv"
        if preds_path.exists():
            try:
                sub = pd.read_csv(preds_path)
                if len(sub) == len(scored) and "fraud" in sub.columns:
                    agree = float((sub["fraud"].to_numpy() == scored["fraud"].to_numpy()).mean())
                    checks.append(dict(
                        name="Labels match predictions.csv",
                        ok=agree == 1.0,
                        detail=f"{agree:.2%} identical",
                    ))
            except Exception:
                pass
        return checks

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

    # ---------- demo workbench: train, tune & export plots ----------
    def _load_demo_training_data(self) -> tuple[pd.DataFrame, pd.Series, dict]:
        """Load (X, y, medians) from outputs/X_train.csv or build from train.csv using demo/features.py."""
        medians = _read_json(OUT / "medians.json")
        x_csv = OUT / "X_train.csv"
        y_csv = OUT / "y_train.csv"
        if x_csv.exists() and y_csv.exists():
            X = pd.read_csv(x_csv).astype(float)
            y = pd.read_csv(y_csv).iloc[:, 0].astype(int)
            if medians is None:
                medians = {}
            return X, y, medians

        if self.train is None or "fraud" not in self.train.columns:
            raise FileNotFoundError("train.csv (or outputs/X_train.csv + outputs/y_train.csv) is required.")

        from demo.features import CAT_COLS, add_features

        df = self.train.drop(columns=["transaction_id", "fraud"], errors="ignore").copy()
        y = pd.to_numeric(self.train["fraud"], errors="coerce").fillna(0).astype(int)
        for c in CAT_COLS:
            df[c] = df[c].fillna("Unknown")
        if medians is None:
            num_cols = [c for c in RAW_COLUMNS if c not in CAT_COLS]
            medians = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in num_cols if c in df.columns}
        for c, m in medians.items():
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(m)
        df = add_features(df)
        X = pd.get_dummies(df, columns=CAT_COLS).astype(float)
        return X, y, medians

    def tune_lgbm(self, n_trials: int = 15, progress_cb=None) -> dict:
        """5-fold StratifiedKFold LightGBM random search (from demo/tune_lgbm.py)."""
        from lightgbm import LGBMClassifier
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        X, y, _ = self._load_demo_training_data()
        spw = float((y == 0).sum() / max((y == 1).sum(), 1))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        rng = np.random.RandomState(42)
        ts = np.arange(0.05, 0.96, 0.01)

        best = None
        history = []
        for i in range(int(n_trials)):
            params = dict(
                num_leaves=int(rng.choice([4, 7, 15, 31])),
                n_estimators=int(rng.choice([100, 200, 300, 500])),
                learning_rate=float(rng.choice([0.01, 0.03, 0.05])),
                min_child_samples=int(rng.choice([20, 40, 80])),
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
                reg_lambda=float(rng.choice([0, 1, 5, 10])),
            )
            model = LGBMClassifier(scale_pos_weight=spw, random_state=42, verbose=-1, **params)
            p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            f1s = [f1_score(y, p >= t) for t in ts]
            j = int(np.argmax(f1s))
            history.append(dict(trial=i + 1, best_f1=round(float(f1s[j]), 4), threshold=round(float(ts[j]), 2), **params))
            if best is None or f1s[j] > best[0]:
                best = (float(f1s[j]), float(ts[j]), params, p)
            if progress_cb is not None:
                progress_cb((i + 1) / n_trials)

        DEMO_MODELS.mkdir(parents=True, exist_ok=True)
        (DEMO_MODELS / "best_params.json").write_text(json.dumps(best[2], indent=2), encoding="utf-8")
        np.save(DEMO_MODELS / "oof_lgbm_tuned.npy", best[3])
        return dict(
            best_f1=round(best[0], 4),
            threshold=round(best[1], 2),
            params=best[2],
            trials=pd.DataFrame(history).sort_values("best_f1", ascending=False).reset_index(drop=True),
        )

    def train_demo_model(self, model_type: str = "lgbm", threshold: float | None = None) -> dict:
        """Train and save demo/models/fraud_model.joblib + meta.json (from demo/train_save.py)."""
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X, y, medians = self._load_demo_training_data()
        spw = float((y == 0).sum() / max((y == 1).sum(), 1))

        if model_type == "logreg":
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            )
        elif model_type == "lgbm":
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(scale_pos_weight=spw, n_estimators=300, learning_rate=0.05,
                                   random_state=42, verbose=-1)
        elif model_type == "lgbm_tuned":
            from lightgbm import LGBMClassifier
            params = _read_json(DEMO_MODELS / "best_params.json")
            if params is None:
                raise FileNotFoundError("demo/models/best_params.json not found. Run LightGBM tuning first.")
            model = LGBMClassifier(scale_pos_weight=spw, random_state=42, verbose=-1, **params)
        elif model_type == "xgb":
            from xgboost import XGBClassifier
            model = XGBClassifier(scale_pos_weight=spw, n_estimators=300, learning_rate=0.05,
                                  eval_metric="logloss", random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        model.fit(X, y)
        thr = threshold
        if thr is None:
            t_info = _read_json(OUT / "threshold.json")
            if isinstance(t_info, dict):
                thr = float(t_info.get("threshold", next(iter(t_info.values()))))
            else:
                thr = float(self.threshold)

        DEMO_MODELS.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_type": model_type,
            "threshold": float(thr),
            "feature_cols": list(X.columns),
            "medians": medians,
        }
        joblib.dump(model, DEMO_MODELS / "fraud_model.joblib")
        (DEMO_MODELS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return dict(model_type=model_type, threshold=float(thr), n_features=len(meta["feature_cols"]),
                    model_path=str(DEMO_MODELS / "fraud_model.joblib"))

    def generate_demo_plots(self) -> dict:
        """Generate the 4 matplotlib report PNGs in demo/plots/ (from demo/evaluate_plots.py)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

        oof_bundle = self.all_oof_data()
        y, oof = oof_bundle["y"], oof_bundle["oof"]
        if y is None or not oof:
            raise RuntimeError("Need y_train and at least one OOF score file to generate plots.")

        DEMO_PLOTS.mkdir(parents=True, exist_ok=True)
        chosen = self.winner if self.winner in oof else next(iter(oof.keys()))
        p, thr = oof[chosen], self.threshold

        # 1 PR + ROC curves
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for n, v in oof.items():
            PrecisionRecallDisplay.from_predictions(y, v, ax=ax[0], name=n)
            RocCurveDisplay.from_predictions(y, v, ax=ax[1], name=n)
        ax[0].set_title("Precision-Recall (out-of-fold)")
        ax[1].set_title("ROC (out-of-fold)")
        fig.tight_layout()
        fig.savefig(DEMO_PLOTS / "curves.png", dpi=150)
        plt.close(fig)

        # 2 Confusion matrix
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(y, (p >= thr).astype(int), ax=ax, colorbar=False)
        ax.set_title(f"{chosen} @ threshold {thr:.2f}")
        fig.tight_layout()
        fig.savefig(DEMO_PLOTS / "confusion_matrix.png", dpi=150)
        plt.close(fig)

        # 3 Threshold curve
        ts = np.arange(0.05, 0.96, 0.01)
        f1s = [f1_score(y, p >= t) for t in ts]
        prs = [precision_score(y, p >= t, zero_division=0) for t in ts]
        rcs = [recall_score(y, p >= t) for t in ts]
        plt.figure(figsize=(6, 4))
        plt.plot(ts, f1s, label="F1")
        plt.plot(ts, prs, label="precision")
        plt.plot(ts, rcs, label="recall")
        plt.axvline(thr, ls="--", c="grey", label="chosen")
        plt.xlabel("threshold")
        plt.legend()
        plt.tight_layout()
        plt.savefig(DEMO_PLOTS / "threshold_curve.png", dpi=150)
        plt.close()

        # 4 Feature importance
        fi = self.feature_importance(top_n=15)
        if fi is not None and len(fi):
            s = fi.set_index("feature")["importance"].iloc[::-1]
            plt.figure(figsize=(6, 5))
            s.plot.barh()
            plt.title(f"Top {len(s)} features ({chosen})")
            plt.tight_layout()
            plt.savefig(DEMO_PLOTS / "feature_importance.png", dpi=150)
            plt.close()

        saved = sorted(f.name for f in DEMO_PLOTS.glob("*.png"))
        return dict(
            files=[str(DEMO_PLOTS / f) for f in saved],
            chosen=chosen,
            f1=round(float(f1_score(y, p >= thr)), 4),
            precision=round(float(precision_score(y, p >= thr, zero_division=0)), 4),
            recall=round(float(recall_score(y, p >= thr)), 4),
            threshold=float(thr),
        )
