import glob
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def main() -> None:
    oof_path = "outputs/oof_logreg_tuned.npy"
    y_csv_path = "outputs/y_train.csv"
    thresh_path = "outputs/threshold.json"

    missing = [p for p in (oof_path, y_csv_path, thresh_path) if not os.path.exists(p)]
    if missing:
        print("Missing required files:", missing)
        raise SystemExit(1)

    y_df = pd.read_csv(y_csv_path)
    print("y_train.csv columns:", list(y_df.columns))
    if "fraud" not in y_df.columns:
        print("Column 'fraud' not found in outputs/y_train.csv.")
        raise SystemExit(1)

    with open(thresh_path, "r", encoding="utf-8") as f:
        thresh_data = json.load(f)

    curr_thresh = thresh_data.get("threshold")
    if curr_thresh != 0.63:
        print(f"Expected threshold 0.63 in outputs/threshold.json, got {curr_thresh}")
        raise SystemExit(1)

    oof = np.load(oof_path)
    y = y_df["fraud"].to_numpy().astype(int)

    preds = (oof >= 0.63).astype(int)
    f1 = round(float(f1_score(y, preds)), 6)
    precision = round(float(precision_score(y, preds)), 6)
    recall = round(float(recall_score(y, preds)), 6)

    if (
        abs(f1 - 0.345900) > 1e-6
        or abs(precision - 0.273065) > 1e-6
        or abs(recall - 0.471722) > 1e-6
    ):
        print(
            f"Metric mismatch! Got f1={f1:.6f}, precision={precision:.6f}, recall={recall:.6f}; "
            "expected f1=0.345900, precision=0.273065, recall=0.471722."
        )
        raise SystemExit(1)

    new_thresh = {
        "winner": "logreg_tuned",
        "threshold": 0.63,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }
    with open(thresh_path, "w", encoding="utf-8") as f:
        json.dump(new_thresh, f, indent=2)

    print("\nUpdated outputs/threshold.json:")
    with open(thresh_path, "r", encoding="utf-8") as f:
        print(f.read())

    np.save("outputs/y_train.npy", y)
    y_loaded = np.load("outputs/y_train.npy")
    print(f"outputs/y_train.npy -> shape: {y_loaded.shape}, dtype: {y_loaded.dtype}, sum: {int(y_loaded.sum())}")
    if y_loaded.shape != (8000,) or int(y_loaded.sum()) != 778:
        print("Unexpected shape or sum for outputs/y_train.npy.")
        raise SystemExit(1)

    npy_files = sorted(glob.glob("outputs/*.npy"))
    print("\nExisting outputs/*.npy files:")
    for path in npy_files:
        print(" ", path.replace("\\", "/"))


if __name__ == "__main__":
    main()
