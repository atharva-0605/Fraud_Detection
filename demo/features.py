"""Same cleaning + feature steps as Stage 3 of the guide, reusable for ANY new data."""
import pandas as pd

CAT_COLS = ["transaction_type", "device_type"]


def add_features(df):
    df = df.copy()
    df["amount_to_avg"] = df["amount"] / (df["average_transaction_amount"] + 1)
    df["is_night"] = df["transaction_hour"].between(0, 5).astype(int)
    df["risky_combo"] = df["new_device"] * (df["failed_attempts"] > 0).astype(int)
    df["amount_per_account_day"] = df["amount"] / (df["account_age_days"] + 1)
    df["combined_risk"] = df["location_risk"] + df["merchant_risk"]
    return df


def prepare(df_raw, medians, feature_cols):
    """Raw transactions -> model-ready table with exactly the training columns."""
    df = df_raw.copy()
    for c in CAT_COLS:
        df[c] = df[c].fillna("Unknown")
    for c, m in medians.items():          # medians come from TRAIN only
        if c in df.columns:
            df[c] = df[c].fillna(m)
    df = add_features(df)
    df = pd.get_dummies(df, columns=CAT_COLS)
    return df.reindex(columns=feature_cols, fill_value=0).astype(float)
