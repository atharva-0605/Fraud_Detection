import pandas as pd


def inspect_dataset(name: str, df: pd.DataFrame) -> None:
    print(f"=== {name} ===")
    print("Columns:", list(df.columns))

    missing_count = df.isna().sum()
    missing_count = missing_count[missing_count > 0]

    print("\nMissing values (columns with >= 1 missing):")
    if missing_count.empty:
        print("None")
    else:
        missing_df = pd.DataFrame(
            {
                "missing_count": missing_count,
                "missing_percent": (missing_count / len(df) * 100).round(4),
            }
        )
        print(missing_df)

    dup_rows = int(df.duplicated().sum())
    print(f"\nFully duplicated rows: {dup_rows}")

    if "transaction_id" in df.columns:
        dup_ids = int(df["transaction_id"].duplicated().sum())
        print(f"Duplicated transaction_id values: {dup_ids}")
    else:
        print("Column 'transaction_id' not found.")
    print()


def main() -> None:
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    inspect_dataset("train", train)
    inspect_dataset("test", test)


if __name__ == "__main__":
    main()
