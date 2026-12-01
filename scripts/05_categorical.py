import pandas as pd


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    train = pd.read_csv("train.csv")
    print("train columns:", list(train.columns))

    required_cols = ["transaction_type", "device_type", "fraud"]
    missing_cols = [col for col in required_cols if col not in train.columns]
    if missing_cols:
        print("Missing required columns:", missing_cols)
        return

    for col in ["transaction_type", "device_type"]:
        series = train[col].fillna("MISSING")
        summary = (
            train.assign(**{col: series})
            .groupby(col, dropna=False)["fraud"]
            .agg(rows="count", frauds="sum", fraud_rate="mean")
            .sort_values("rows", ascending=False)
        )
        summary["fraud_rate"] = summary["fraud_rate"].round(4)
        print(f"\n=== {col} ===")
        print(summary)


if __name__ == "__main__":
    main()
