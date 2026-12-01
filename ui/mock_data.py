"""Sample values so the UI works before the real model files exist (Demo mode).

Nothing in this file is real model output. The UI labels it as sample data.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "amount", "transaction_hour", "transaction_type", "device_type", "new_device",
    "failed_attempts", "location_risk", "merchant_risk", "account_age_days",
    "previous_transactions", "average_transaction_amount", "transactions_last_1h",
    "international_transaction",
]

CATEGORIES = {
    "transaction_type": ["Card", "NetBanking", "UPI", "Wallet"],
    "device_type": ["Android", "Mac", "Other", "Windows", "iOS"],
}


def _s(lo, q10, q25, med, q75, q90, hi):
    return dict(min=lo, q10=q10, q25=q25, median=med, q75=q75, q90=q90, max=hi)


# Rough ranges used for the input form when train.csv is not available.
SCHEMA = {
    "amount": _s(1, 40, 120, 400, 900, 1800, 8000),
    "transaction_hour": _s(0, 2, 6, 13, 19, 22, 23),
    "failed_attempts": _s(0, 0, 0, 0, 1, 2, 4),
    "location_risk": _s(0, 0.1, 0.25, 0.5, 0.7, 0.85, 1),
    "merchant_risk": _s(0, 0.1, 0.25, 0.5, 0.7, 0.85, 1),
    "account_age_days": _s(1, 60, 200, 700, 1500, 2500, 3650),
    "previous_transactions": _s(0, 3, 12, 40, 90, 150, 300),
    "average_transaction_amount": _s(10, 80, 150, 350, 600, 900, 3000),
    "transactions_last_1h": _s(0, 0, 0, 1, 2, 4, 8),
}

DEMO_NAME = "demo_model"


def demo_proba(df: pd.DataFrame, schema: dict | None = None) -> np.ndarray:
    """A simple hand-made risk formula, only for Demo mode."""
    schema = schema or SCHEMA

    def col(name):
        s = pd.to_numeric(df[name], errors="coerce")
        return s.fillna(schema[name]["median"]).to_numpy(dtype=float)

    new_dev = pd.to_numeric(df["new_device"], errors="coerce").fillna(0).to_numpy(dtype=float)
    intl = pd.to_numeric(df["international_transaction"], errors="coerce").fillna(0).to_numpy(dtype=float)
    ratio = col("amount") / (col("average_transaction_amount") + 1.0)
    hour = col("transaction_hour")
    z = (
        -3.6
        + 1.1 * new_dev
        + 0.6 * intl
        + 0.35 * col("failed_attempts")
        + 1.6 * (col("location_risk") - 0.5)
        + 1.4 * (col("merchant_risk") - 0.5)
        + 0.9 * (hour <= 5)
        + 0.3 * np.minimum(ratio, 6)
        + 0.25 * col("transactions_last_1h")
        - 0.0003 * col("account_age_days")
    )
    return 1.0 / (1.0 + np.exp(-z))


def _metrics(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def _avg_precision(y, p):
    order = np.argsort(-p)
    ys = y[order]
    hits = np.cumsum(ys)
    prec = hits / (np.arange(len(ys)) + 1)
    return float((prec * ys).sum() / max(ys.sum(), 1))


@lru_cache(maxsize=1)
def demo_bundle() -> dict:
    """Fake out-of-fold scores for three pretend models (fixed seed)."""
    rng = np.random.default_rng(42)
    n = 4000
    y = (rng.random(n) < 0.097).astype(int)
    models = {}
    for name, (a, b) in {
        "demo_logreg": (4.0, 3.0),
        "demo_lgbm": (3.4, 3.0),
        "demo_xgb": (3.2, 3.1),
    }.items():
        p = np.where(y == 1, rng.beta(a, b, n), rng.beta(1.3, 5.0, n))
        models[name] = p
    rows = []
    for name, p in models.items():
        best = max(
            ((t, *_metrics(y, p, t)) for t in np.round(np.arange(0.05, 0.96, 0.01), 2)),
            key=lambda r: r[3],
        )
        rows.append(dict(model=name, pr_auc=_avg_precision(y, p), best_f1=best[3],
                         threshold=float(best[0]), precision=best[1], recall=best[2]))
    winner = max(rows, key=lambda r: r["best_f1"])
    return dict(y=y, oof=models, comparison=rows, winner=winner["model"],
                threshold=winner["threshold"])