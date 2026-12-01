import pandas as pd


def main() -> None:
    train = pd.read_csv("train.csv")
    print("train columns:", list(train.columns))

    if "fraud" not in train.columns:
        print("Column 'fraud' not found in train.csv.")
        return

    counts = train["fraud"].value_counts(dropna=False)
    total = len(train)

    count_0 = int(counts.get(0, 0))
    count_1 = int(counts.get(1, 0))
    pct_0 = count_0 / total * 100
    pct_1 = count_1 / total * 100

    print(f"\nTotal rows: {total}")
    print(f"fraud=0: {count_0} ({pct_0:.4f}%)")
    print(f"fraud=1: {count_1} ({pct_1:.4f}%)")

    if count_1 > 0:
        ratio = count_0 / count_1
        print(f"negatives/positives ratio: {ratio:.4f}")
    else:
        print("negatives/positives ratio: undefined (0 positives)")


if __name__ == "__main__":
    main()
