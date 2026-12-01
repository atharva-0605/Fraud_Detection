import json
import os
import pandas as pd


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    print("train columns:", list(train.columns))
    print("test columns:", list(test.columns))

    feature_cols = [col for col in test.columns if col in train.columns and col != "transaction_id"]
    cat_cols = list(train[feature_cols].select_dtypes(exclude="number").columns)
    num_cols = list(train[feature_cols].select_dtypes(include="number").columns)

    print("categorical feature columns:", cat_cols)
    print("numeric feature columns:", num_cols)

    medians = {col: float(train[col].median()) for col in num_cols}

    train_clean = train.copy()
    test_clean = test.copy()

    train_filled = {}
    test_filled = {}

    for col in cat_cols:
        train_filled[col] = int(train_clean[col].isna().sum())
        test_filled[col] = int(test_clean[col].isna().sum())
        train_clean[col] = train_clean[col].fillna("Unknown")
        test_clean[col] = test_clean[col].fillna("Unknown")

    for col in num_cols:
        train_filled[col] = int(train_clean[col].isna().sum())
        test_filled[col] = int(test_clean[col].isna().sum())
        train_clean[col] = train_clean[col].fillna(medians[col])
        test_clean[col] = test_clean[col].fillna(medians[col])

    with open("outputs/medians.json", "w", encoding="utf-8") as f:
        json.dump(medians, f, indent=2)

    train_clean.to_csv("outputs/train_clean.csv", index=False)
    test_clean.to_csv("outputs/test_clean.csv", index=False)

    filled_df = pd.DataFrame(
        {
            "train_filled": pd.Series(train_filled),
            "test_filled": pd.Series(test_filled),
        }
    )
    print("\nValues filled per column:")
    print(filled_df)

    print("\nSaved train medians to outputs/medians.json:")
    print(json.dumps(medians, indent=2))

    train_remaining = int(train_clean.isna().sum().sum())
    test_remaining = int(test_clean.isna().sum().sum())
    print(f"\nRemaining missing values in outputs/train_clean.csv: {train_remaining}")
    print(f"Remaining missing values in outputs/test_clean.csv: {test_remaining}")


if __name__ == "__main__":
    main()
