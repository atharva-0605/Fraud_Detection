import numpy as np
import pandas as pd


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 1000)

    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    print("train columns:", list(train.columns))
    print("test columns:", list(test.columns))

    numeric_cols = [
        col
        for col in test.select_dtypes(include="number").columns
        if col in train.columns and col != "transaction_id"
    ]

    num_rows = []
    flagged = []
    for col in numeric_cols:
        tr_mean = train[col].mean()
        te_mean = test[col].mean()
        tr_std = train[col].std()
        te_std = test[col].std()

        mean_rel_pct = abs(te_mean - tr_mean) / abs(tr_mean) * 100 if tr_mean != 0 else np.nan
        std_rel_pct = abs(te_std - tr_std) / abs(tr_std) * 100 if tr_std != 0 else np.nan

        is_flagged = (mean_rel_pct > 20.0) or (std_rel_pct > 20.0)
        if is_flagged:
            flagged.append(f"{col} (mean_diff={mean_rel_pct:.2f}%, std_diff={std_rel_pct:.2f}%)")

        num_rows.append(
            {
                "column": col,
                "train_mean": tr_mean,
                "test_mean": te_mean,
                "mean_rel_diff_%": mean_rel_pct,
                "train_std": tr_std,
                "test_std": te_std,
                "std_rel_diff_%": std_rel_pct,
                "flag_>20%": is_flagged,
            }
        )

    num_df = pd.DataFrame(num_rows).set_index("column")
    print("\nNumeric columns (train vs test):")
    print(num_df.round(4))

    for col in ["transaction_type", "device_type"]:
        if col not in train.columns or col not in test.columns:
            print(f"\nColumn '{col}' missing from train or test.")
            continue

        tr_pct = train[col].fillna("MISSING").value_counts(normalize=True) * 100
        te_pct = test[col].fillna("MISSING").value_counts(normalize=True) * 100
        cat_df = pd.DataFrame({"train_%": tr_pct, "test_%": te_pct}).fillna(0.0)
        cat_df["abs_diff_pp"] = (cat_df["test_%"] - cat_df["train_%"]).abs()
        cat_df["rel_diff_%"] = np.where(
            cat_df["train_%"] > 0,
            cat_df["abs_diff_pp"] / cat_df["train_%"] * 100,
            np.inf,
        )
        cat_df["flag_rel_>20%"] = cat_df["rel_diff_%"] > 20.0

        for cat_name, row in cat_df.iterrows():
            if row["flag_rel_>20%"]:
                flagged.append(f"{col}[{cat_name}] (rel_diff={row['rel_diff_%']:.2f}%, abs_diff={row['abs_diff_pp']:.2f}pp)")

        print(f"\n=== {col} percentages (train vs test) ===")
        print(cat_df.round(4))

    print("\nFlagged columns (>20% relative difference):")
    if flagged:
        for item in flagged:
            print("-", item)
    else:
        print("None")


if __name__ == "__main__":
    main()
