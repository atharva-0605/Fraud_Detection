import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    required_files = [
        "outputs/X_train.csv",
        "outputs/y_train.csv",
        "outputs/X_test.csv",
        "outputs/best_logreg_tuned.json",
        "outputs/threshold.json",
    ]
    missing = [p for p in required_files if not os.path.exists(p)]
    if missing:
        print("Missing required files:", missing)
        raise SystemExit(1)

    X_train = pd.read_csv("outputs/X_train.csv")
    y_train = pd.read_csv("outputs/y_train.csv")
    X_test = pd.read_csv("outputs/X_test.csv")

    print("X_train columns:", list(X_train.columns))
    print("y_train columns:", list(y_train.columns))
    print("X_test columns:", list(X_test.columns))

    if "fraud" not in y_train.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    with open("outputs/best_logreg_tuned.json", "r", encoding="utf-8") as f:
        best_settings = json.load(f)

    with open("outputs/threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    log_cols = best_settings.get("log_transform_cols", [])
    missing_log_train = [c for c in log_cols if c not in X_train.columns]
    missing_log_test = [c for c in log_cols if c not in X_test.columns]
    if missing_log_train or missing_log_test:
        print("Missing log_transform_cols in X_train:", missing_log_train)
        print("Missing log_transform_cols in X_test:", missing_log_test)
        raise SystemExit(1)

    X_train_tf = X_train.copy()
    X_test_tf = X_test.copy()
    for col in log_cols:
        X_train_tf[col] = np.log1p(X_train_tf[col])
        X_test_tf[col] = np.log1p(X_test_tf[col])

    y = y_train["fraud"].to_numpy()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=best_settings["C"],
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )
    pipe.fit(X_train_tf, y)

    test_proba = pipe.predict_proba(X_test_tf)[:, 1]
    np.save("outputs/test_proba.npy", test_proba)

    test_labels = (test_proba >= threshold).astype(int)
    np.save("outputs/test_labels.npy", test_labels)

    n_test = len(test_labels)
    if n_test != 2000:
        print(f"Expected 2000 test rows, got {n_test}")
        raise SystemExit(1)

    pred_fraud_count = int(test_labels.sum())
    pred_fraud_pct = pred_fraud_count / n_test * 100
    train_fraud_pct = float(y.mean() * 100)

    print(f"\nUsing C={best_settings['C']}, log_transform_cols={log_cols}, threshold={threshold}")
    print(f"Number of test rows: {n_test}")
    print(f"Predicted fraud count: {pred_fraud_count}")
    print(f"Predicted fraud percent: {pred_fraud_pct:.4f}%")
    print(f"Train fraud percent: {train_fraud_pct:.4f}%")


if __name__ == "__main__":
    main()
