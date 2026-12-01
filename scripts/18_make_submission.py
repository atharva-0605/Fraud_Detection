import os
import numpy as np
import pandas as pd


def main() -> None:
    ids_path = "outputs/test_ids.csv"
    labels_path = "outputs/test_labels.npy"

    missing = [p for p in (ids_path, labels_path) if not os.path.exists(p)]
    if missing:
        print("Missing required files:", missing)
        raise SystemExit(1)

    test_ids = pd.read_csv(ids_path)
    print("test_ids columns:", list(test_ids.columns))

    if "transaction_id" not in test_ids.columns:
        print("Column 'transaction_id' not found in outputs/test_ids.csv.")
        raise SystemExit(1)

    test_labels = np.load(labels_path)

    print(f"test_ids rows: {len(test_ids)}")
    print(f"test_labels rows: {len(test_labels)}")

    if len(test_ids) != 2000 or len(test_labels) != 2000:
        print("Row count mismatch: expected both to have 2000 rows.")
        raise SystemExit(1)

    submission = pd.DataFrame(
        {
            "transaction_id": test_ids["transaction_id"],
            "fraud": test_labels.astype(int),
        }
    )

    submission.to_csv("predictions.csv", index=False)

    print("\npredictions.csv shape:", submission.shape)
    print("\nfraud value counts:")
    print(submission["fraud"].value_counts())
    print("\nFirst 10 rows:")
    print(submission.head(10))


if __name__ == "__main__":
    main()
