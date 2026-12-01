import itertools
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    X_train = pd.read_csv("outputs/X_train.csv")
    y_train = pd.read_csv("outputs/y_train.csv")

    print("X_train columns:", list(X_train.columns))
    print("y_train columns:", list(y_train.columns))

    if "fraud" not in y_train.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    y = y_train["fraud"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    base_params = {
        "learning_rate": 0.03,
        "max_depth": 3,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5,
        "random_state": 42,
        "verbose": -1,
    }

    grid = list(itertools.product([4, 8], [150, 300], [1, 9.2828]))

    results = []
    best_pr_auc = -1.0
    best_oof = None
    best_params = None

    for num_leaves, n_estimators, scale_pos_weight in grid:
        params = {
            **base_params,
            "num_leaves": num_leaves,
            "n_estimators": n_estimators,
            "scale_pos_weight": scale_pos_weight,
        }

        oof = np.full(len(X_train), np.nan, dtype=float)
        for train_idx, val_idx in skf.split(X_train, y):
            model = LGBMClassifier(**params)
            model.fit(X_train.iloc[train_idx], y[train_idx])
            oof[val_idx] = model.predict_proba(X_train.iloc[val_idx])[:, 1]

        roc_auc = roc_auc_score(y, oof)
        pr_auc = average_precision_score(y, oof)

        results.append(
            {
                "num_leaves": num_leaves,
                "n_estimators": n_estimators,
                "scale_pos_weight": scale_pos_weight,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_oof = oof
            best_params = params

    results_df = pd.DataFrame(results)
    print("\nGrid search results:")
    print(results_df.to_string(index=False))

    np.save("outputs/oof_lgbm_reg.npy", best_oof)
    with open("outputs/best_lgbm_reg.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    print("\nChosen configuration (highest PR-AUC):")
    print(json.dumps(best_params, indent=2))

    full_model = LGBMClassifier(**best_params)
    full_model.fit(X_train, y)

    gain_values = full_model.booster_.feature_importance(importance_type="gain")
    gain_series = pd.Series(gain_values, index=X_train.columns).sort_values(ascending=False).head(10)

    print("\nTop 10 feature importances (importance_type='gain', full X_train fit):")
    for feat, val in gain_series.items():
        print(f"  {feat}: {val:.4f}")


if __name__ == "__main__":
    main()
