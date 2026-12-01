import numpy as np
import pandas as pd


REQUIRED_COLS = [
    "amount",
    "average_transaction_amount",
    "transaction_hour",
    "new_device",
    "failed_attempts",
    "international_transaction",
    "account_age_days",
    "location_risk",
    "merchant_risk",
]

NEW_FEATURES = [
    "amount_to_avg",
    "is_night",
    "risky_combo",
    "intl_new_device",
    "amount_per_account_day",
    "combined_risk",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["amount_to_avg"] = out["amount"] / (out["average_transaction_amount"] + 1)
    out["is_night"] = out["transaction_hour"].between(0, 5, inclusive="both").astype(int)
    out["risky_combo"] = (out["new_device"] * (out["failed_attempts"] > 0).astype(int)).astype(int)
    out["intl_new_device"] = out["international_transaction"] * out["new_device"]
    out["amount_per_account_day"] = out["amount"] / (out["account_age_days"] + 1)
    out["combined_risk"] = out["location_risk"] + out["merchant_risk"]
    return out


def check_inf_nan(name: str, df: pd.DataFrame) -> None:
    nan_count = int(df.isna().sum().sum())
    num_df = df.select_dtypes(include="number")
    inf_count = int(np.isinf(num_df.to_numpy()).sum())
    print(f"{name} -> NaN count: {nan_count}, inf count: {inf_count}")


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    train = pd.read_csv("outputs/train_clean.csv")
    test = pd.read_csv("outputs/test_clean.csv")

    print("train_clean columns:", list(train.columns))
    print("test_clean columns:", list(test.columns))

    missing_train = [col for col in REQUIRED_COLS if col not in train.columns]
    missing_test = [col for col in REQUIRED_COLS if col not in test.columns]
    if missing_train or missing_test:
        print("Missing required columns in train:", missing_train)
        print("Missing required columns in test:", missing_test)
        raise SystemExit(1)

    train_feat = add_features(train)
    test_feat = add_features(test)

    train_feat.to_csv("outputs/train_feat.csv", index=False)
    test_feat.to_csv("outputs/test_feat.csv", index=False)

    print("\nNew column names:", NEW_FEATURES)
    print("\ntrain_feat describe() for new features:")
    print(train_feat[NEW_FEATURES].describe().round(4))

    print("\nInf/NaN checks:")
    check_inf_nan("outputs/train_feat.csv", train_feat)
    check_inf_nan("outputs/test_feat.csv", test_feat)


if __name__ == "__main__":
    main()
