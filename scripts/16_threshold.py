import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def main() -> None:
    oof_path = "outputs/oof_logreg_tuned.npy"
    y_path = "outputs/y_train.csv"

    missing = [p for p in (oof_path, y_path) if not os.path.exists(p)]
    if missing:
        print("Missing required files:", missing)
        raise SystemExit(1)

    y_train = pd.read_csv(y_path)
    print("y_train columns:", list(y_train.columns))

    if "fraud" not in y_train.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    y = y_train["fraud"].to_numpy()
    probs = np.load(oof_path)

    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "f1": f1_score(y, preds, zero_division=0),
                "precision": precision_score(y, preds, zero_division=0),
                "recall": recall_score(y, preds, zero_division=0),
            }
        )

    df = pd.DataFrame(rows)
    top10 = df.sort_values("f1", ascending=False).head(10)
    print("\nTop 10 thresholds by F1:")
    print(top10.to_string(index=False))

    best_f1 = df["f1"].max()
    near_best = df[df["f1"] >= best_f1 - 0.005]
    chosen = near_best.sort_values(
        ["recall", "f1", "threshold"], ascending=[False, False, True]
    ).iloc[0]

    chosen_threshold = float(chosen["threshold"])
    with open("outputs/threshold.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": chosen_threshold}, f, indent=2)

    chosen_preds = (probs >= chosen_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, chosen_preds).ravel()

    print(f"\nChosen threshold (within 0.005 of best F1 {best_f1:.6f}, max recall): {chosen_threshold:.2f}")
    print(
        f"F1: {chosen['f1']:.6f}, Precision: {chosen['precision']:.6f}, Recall: {chosen['recall']:.6f}"
    )
    print(f"Confusion matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")


if __name__ == "__main__":
    main()
