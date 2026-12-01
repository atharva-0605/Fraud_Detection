import numpy as np
import pandas as pd


def main() -> None:
    train_feat = pd.read_csv("outputs/train_feat.csv")
    test_feat = pd.read_csv("outputs/test_feat.csv")

    print("train_feat columns:", list(train_feat.columns))
    print("test_feat columns:", list(test_feat.columns))

    for col in ["transaction_id", "transaction_type", "device_type"]:
        if col not in train_feat.columns or col not in test_feat.columns:
            print(f"Missing required column '{col}' in train_feat or test_feat.")
            raise SystemExit(1)
    if "fraud" not in train_feat.columns:
        print("Missing required target column 'fraud' in train_feat.")
        raise SystemExit(1)

    test_ids = test_feat[["transaction_id"]]
    y_train = train_feat[["fraud"]]

    test_ids.to_csv("outputs/test_ids.csv", index=False)
    y_train.to_csv("outputs/y_train.csv", index=False)

    X_train_raw = train_feat.drop(columns=["transaction_id", "fraud"])
    X_test_raw = test_feat.drop(columns=["transaction_id"])

    cat_cols = ["transaction_type", "device_type"]
    X_train_enc = pd.get_dummies(X_train_raw, columns=cat_cols, drop_first=False, dtype=int)
    X_test_enc = pd.get_dummies(X_test_raw, columns=cat_cols, drop_first=False, dtype=int)

    for df in (X_train_enc, X_test_enc):
        bool_cols = df.select_dtypes(include="bool").columns
        if len(bool_cols) > 0:
            df[bool_cols] = df[bool_cols].astype(int)

    in_train_only = [col for col in X_train_enc.columns if col not in X_test_enc.columns]
    in_test_only = [col for col in X_test_enc.columns if col not in X_train_enc.columns]
    print("\nEncoded columns in train only:", in_train_only)
    print("Encoded columns in test only:", in_test_only)

    train_feature_cols = list(X_train_enc.columns)
    X_test_aligned = X_test_enc.reindex(columns=train_feature_cols, fill_value=0)

    X_train_enc.to_csv("outputs/X_train.csv", index=False)
    X_test_aligned.to_csv("outputs/X_test.csv", index=False)

    print("\nShapes:")
    print("X_train:", X_train_enc.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test_aligned.shape)
    print("test_ids:", test_ids.shape)

    final_features = list(X_train_enc.columns)
    print(f"\nFinal feature count: {len(final_features)}")
    print("Final feature list:", final_features)

    cols_identical = list(X_train_enc.columns) == list(X_test_aligned.columns)
    print("\nX_train and X_test columns identical and in same order:", cols_identical)

    x_train_nan = int(X_train_enc.isna().sum().sum())
    x_train_inf = int(np.isinf(X_train_enc.to_numpy()).sum())
    print(f"X_train NaN count: {x_train_nan}, inf count: {x_train_inf}")

    no_id_or_target = ("transaction_id" not in final_features) and ("fraud" not in final_features)
    print("'transaction_id' and 'fraud' excluded from feature list:", no_id_or_target)


if __name__ == "__main__":
    main()
