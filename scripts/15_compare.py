import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


OOF_FILES = {
    "logreg": "outputs/oof_logreg.npy",
    "lgbm": "outputs/oof_lgbm.npy",
    "xgb": "outputs/oof_xgb.npy",
    "lgbm_reg": "outputs/oof_lgbm_reg.npy",
    "logreg_tuned": "outputs/oof_logreg_tuned.npy",
}


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    required_files = ["outputs/y_train.csv"] + list(OOF_FILES.values())
    missing_files = [path for path in required_files if not os.path.exists(path)]
    if missing_files:
        print("Missing required files:", missing_files)
        raise SystemExit(1)

    y_train = pd.read_csv("outputs/y_train.csv")
    print("y_train columns:", list(y_train.columns))

    if "fraud" not in y_train.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    y = y_train["fraud"].to_numpy()

    candidates = {name: np.load(path) for name, path in OOF_FILES.items()}
    candidates["blend_lgbm_reg_logreg_tuned"] = 0.5 * (
        candidates["lgbm_reg"] + candidates["logreg_tuned"]
    )

    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows = []

    for name, probs in candidates.items():
        roc_auc = roc_auc_score(y, probs)
        pr_auc = average_precision_score(y, probs)

        best_f1 = -1.0
        best_thresh = None
        best_prec = None
        best_rec = None

        for t in thresholds:
            preds = (probs >= t).astype(int)
            f1 = f1_score(y, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(t)
                best_prec = precision_score(y, preds, zero_division=0)
                best_rec = recall_score(y, preds, zero_division=0)

        rows.append(
            {
                "model": name,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "best_f1": best_f1,
                "best_threshold": best_thresh,
                "precision": best_prec,
                "recall": best_rec,
            }
        )

    results_df = pd.DataFrame(rows).sort_values("best_f1", ascending=False)
    print("\nModel comparison (sorted by best_f1):")
    print(results_df.to_string(index=False))

    all_fraud_f1 = f1_score(y, np.ones_like(y), zero_division=0)
    print(f"\nReference (predict all rows as fraud=1) F1: {all_fraud_f1:.6f}")

    comparison_json = [
        {
            "model": str(row["model"]),
            "pr_auc": round(float(row["pr_auc"]), 6),
            "best_f1": round(float(row["best_f1"]), 6),
            "threshold": round(float(row["best_threshold"]), 6),
            "precision": round(float(row["precision"]), 6),
            "recall": round(float(row["recall"]), 6),
        }
        for _, row in results_df.iterrows()
    ]
    with open("outputs/model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_json, f, indent=2)


if __name__ == "__main__":
    main()
