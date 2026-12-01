import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import pandas as pd

from scripts.features import RAW_COLS, make_features


def main() -> None:
    model = joblib.load("outputs/model.joblib")
    with open("outputs/threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    test = pd.read_csv("test.csv")
    preds_df = pd.read_csv("predictions.csv")

    print("test.csv columns:", list(test.columns))
    print("predictions.csv columns:", list(preds_df.columns))
    print(f"Loaded threshold: {threshold}")

    print("\n=== Test A: Full test.csv vs predictions.csv ===")
    X_test = make_features(test)
    proba = model.predict_proba(X_test)[:, 1]
    new_labels = (proba >= threshold).astype(int)
    old_labels = preds_df["fraud"].to_numpy().astype(int)

    diff_count = int((new_labels != old_labels).sum())
    id_order_match = bool(test["transaction_id"].equals(preds_df["transaction_id"]))
    print(f"Rows differing from predictions.csv: {diff_count} / {len(test)}")
    print(f"transaction_id order unchanged: {id_order_match}")

    print("\n=== Test B: Single-row edge cases ===")
    base_row = test[RAW_COLS].iloc[[0]].copy()

    case2 = base_row.copy()
    case2["device_type"] = None
    case2["average_transaction_amount"] = None

    case3 = base_row.copy()
    case3["transaction_type"] = "Crypto"

    case4 = base_row.copy()
    case4["location_risk"] = None
    case4["merchant_risk"] = None
    case4["account_age_days"] = 0

    cases = [
        ("1. First row unchanged", base_row),
        ("2. device_type=None, average_transaction_amount=None", case2),
        ("3. transaction_type='Crypto' (unseen)", case3),
        ("4. location_risk=None, merchant_risk=None, account_age_days=0", case4),
    ]

    all_probs_valid = True
    for label, row_df in cases:
        X_one = make_features(row_df)
        p = float(model.predict_proba(X_one)[0, 1])
        decision = int(p >= threshold)
        in_range = 0.0 <= p <= 1.0
        if not in_range:
            all_probs_valid = False
        print(f"{label} -> probability: {p:.6f}, decision: {decision}, in_[0,1]: {in_range}")

    print(f"\nAll Test B probabilities in [0, 1]: {all_probs_valid}")
    print(f"Test A exact match (diff_count == 0): {diff_count == 0}")


if __name__ == "__main__":
    main()
