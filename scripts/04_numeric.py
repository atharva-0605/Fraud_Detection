import numpy as np
import pandas as pd


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 1000)

    train = pd.read_csv("train.csv")
    print("train columns:", list(train.columns))

    if "fraud" not in train.columns:
        print("Column 'fraud' not found in train.csv.")
        return

    numeric_cols = [
        col
        for col in train.select_dtypes(include="number").columns
        if col not in ("transaction_id", "fraud")
    ]
    print("numeric columns:", numeric_cols)

    grouped = train.groupby("fraud")[numeric_cols]
    means = grouped.mean().T
    medians = grouped.median().T

    summary = pd.DataFrame(
        {
            "mean_0": means[0],
            "mean_1": means[1],
            "median_0": medians[0],
            "median_1": medians[1],
        }
    )

    print("\nMean and median split by fraud (0 vs 1):")
    print(summary.round(4))

    rel_diff = (summary["mean_1"] - summary["mean_0"]).abs() / summary["mean_0"].abs().replace(0, np.nan)
    top5 = pd.DataFrame(
        {
            "mean_0": summary["mean_0"],
            "mean_1": summary["mean_1"],
            "rel_diff_vs_0": rel_diff,
        }
    ).sort_values("rel_diff_vs_0", ascending=False).head(5)

    print("\nTop 5 columns by relative mean difference (|mean_1 - mean_0| / |mean_0|):")
    print(top5.round(4))


if __name__ == "__main__":
    main()
