import numpy as np
import pandas as pd


RAW_COLS = [
    "amount",
    "transaction_hour",
    "transaction_type",
    "device_type",
    "new_device",
    "failed_attempts",
    "location_risk",
    "merchant_risk",
    "account_age_days",
    "previous_transactions",
    "average_transaction_amount",
    "transactions_last_1h",
    "international_transaction",
]

CAT_COLS = ["transaction_type", "device_type"]

NUMERIC_COLS = [
    "amount",
    "transaction_hour",
    "new_device",
    "failed_attempts",
    "location_risk",
    "merchant_risk",
    "account_age_days",
    "previous_transactions",
    "average_transaction_amount",
    "transactions_last_1h",
    "international_transaction",
    "amount_to_avg",
    "is_night",
    "risky_combo",
    "intl_new_device",
    "amount_per_account_day",
    "combined_risk",
]

LOG_COLS = [
    "amount",
    "average_transaction_amount",
    "amount_to_avg",
    "amount_per_account_day",
]

NEW_FEATURE_COLS = [
    "amount_to_avg",
    "is_night",
    "risky_combo",
    "intl_new_device",
    "amount_per_account_day",
    "combined_risk",
]

RAW_NUMERIC_COLS = [col for col in RAW_COLS if col not in CAT_COLS]

# Train-only medians computed from train.csv (copied from outputs/medians.json)
TRAIN_MEDIANS = {
    "location_risk": 49.0,
    "merchant_risk": 50.0,
    "average_transaction_amount": 295.865,
}

_LOG_INDICES = [NUMERIC_COLS.index(col) for col in LOG_COLS]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.drop(columns=["transaction_id", "fraud"], errors="ignore")

    missing_raw = [col for col in RAW_COLS if col not in out.columns]
    if missing_raw:
        raise ValueError(f"Missing required raw columns: {missing_raw}")

    for col in RAW_NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in CAT_COLS:
        out[col] = out[col].where(out[col].notna(), "Unknown").astype(str)

    for col, median_val in TRAIN_MEDIANS.items():
        out[col] = out[col].fillna(median_val)

    # Formulas copied from scripts/08_features.py
    out["amount_to_avg"] = out["amount"] / (out["average_transaction_amount"] + 1)
    out["is_night"] = out["transaction_hour"].between(0, 5, inclusive="both").astype(int)
    out["risky_combo"] = out["new_device"] * (out["failed_attempts"] > 0).astype(int)
    out["intl_new_device"] = out["international_transaction"] * out["new_device"]
    out["amount_per_account_day"] = out["amount"] / (out["account_age_days"] + 1)
    out["combined_risk"] = out["location_risk"] + out["merchant_risk"]

    out = out.replace([np.inf, -np.inf], np.nan)
    return out[RAW_COLS + NEW_FEATURE_COLS]


def log1p_numeric_block(X):
    arr = np.array(X, dtype=float, copy=True)
    arr[:, _LOG_INDICES] = np.log1p(arr[:, _LOG_INDICES])
    return arr
