import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


def main() -> None:
    X_train = pd.read_csv("outputs/X_train.csv")
    y_train = pd.read_csv("outputs/y_train.csv")

    print("X_train columns:", list(X_train.columns))
    print("y_train columns:", list(y_train.columns))

    if "fraud" not in y_train.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    y = y_train["fraud"].to_numpy()
    neg_count = int((y == 0).sum())
    pos_count = int((y == 1).sum())
    scale_pos_weight = neg_count / pos_count
    print(f"\nscale_pos_weight: {scale_pos_weight:.6f} ({neg_count} / {pos_count})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.full(len(X_train), np.nan, dtype=float)

    for train_idx, val_idx in skf.split(X_train, y):
        model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
        )
        model.fit(X_train.iloc[train_idx], y[train_idx])
        oof[val_idx] = model.predict_proba(X_train.iloc[val_idx])[:, 1]

    np.save("outputs/oof_xgb.npy", oof)

    nan_count = int(np.isnan(oof).sum())
    print(f"\nOOF length: {len(oof)}, is_8000: {len(oof) == 8000}, NaN count: {nan_count}")

    roc_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)

    preds = (oof >= 0.5).astype(int)
    f1 = f1_score(y, preds)
    precision = precision_score(y, preds)
    recall = recall_score(y, preds)

    print(f"OOF ROC-AUC: {roc_auc:.6f}")
    print(f"OOF PR-AUC:  {pr_auc:.6f}")
    print(f"Threshold 0.5 -> F1: {f1:.6f}, Precision: {precision:.6f}, Recall: {recall:.6f}")


if __name__ == "__main__":
    main()
