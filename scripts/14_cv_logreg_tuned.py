import itertools
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


LOG_COLS = [
    "amount",
    "average_transaction_amount",
    "amount_to_avg",
    "amount_per_account_day",
]


def prepare_features(X: pd.DataFrame, log_transform: bool) -> pd.DataFrame:
    X_copy = X.copy()
    if log_transform:
        for col in LOG_COLS:
            X_copy[col] = np.log1p(X_copy[col])
    return X_copy


def main() -> None:
    X_train = pd.read_csv("outputs/X_train.csv")
    y_train = pd.read_csv("outputs/y_train.csv")

    print("X_train columns:", list(X_train.columns))
    print("y_train columns:", list(y_train.columns))

    if "fraud" not in y_train.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    missing_log_cols = [col for col in LOG_COLS if col not in X_train.columns]
    if missing_log_cols:
        print("Missing log_transform columns:", missing_log_cols)
        raise SystemExit(1)

    y = y_train["fraud"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    best_pr_auc = -1.0
    best_oof = None
    best_settings = None

    for c_val, log_flag in itertools.product([0.01, 0.1, 1.0], [False, True]):
        X_curr = prepare_features(X_train, log_flag)
        oof = np.full(len(X_curr), np.nan, dtype=float)

        for train_idx, val_idx in skf.split(X_curr, y):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            C=c_val,
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=42,
                        ),
                    ),
                ]
            )
            pipe.fit(X_curr.iloc[train_idx], y[train_idx])
            oof[val_idx] = pipe.predict_proba(X_curr.iloc[val_idx])[:, 1]

        roc_auc = roc_auc_score(y, oof)
        pr_auc = average_precision_score(y, oof)

        results.append(
            {
                "C": c_val,
                "log_transform": log_flag,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_oof = oof
            best_settings = {
                "C": c_val,
                "log_transform": log_flag,
                "log_transform_cols": LOG_COLS if log_flag else [],
                "class_weight": "balanced",
                "max_iter": 2000,
                "random_state": 42,
            }

    results_df = pd.DataFrame(results)
    print("\nGrid search results:")
    print(results_df.to_string(index=False))

    np.save("outputs/oof_logreg_tuned.npy", best_oof)
    with open("outputs/best_logreg_tuned.json", "w", encoding="utf-8") as f:
        json.dump(best_settings, f, indent=2)

    print("\nChosen configuration (highest PR-AUC):")
    print(json.dumps(best_settings, indent=2))

    X_best = prepare_features(X_train, best_settings["log_transform"])
    full_pipe = Pipeline(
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
    full_pipe.fit(X_best, y)

    coefs = pd.Series(full_pipe.named_steps["model"].coef_[0], index=X_best.columns)
    top10_idx = coefs.abs().sort_values(ascending=False).head(10).index
    print("\nTop 10 largest coefficients by |value| (full X_train fit):")
    for feat in top10_idx:
        print(f"  {feat}: {coefs[feat]:.6f}")


if __name__ == "__main__":
    main()
