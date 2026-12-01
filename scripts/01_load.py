import pandas as pd


def main():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 1000)

    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    print("train shape:", train.shape)
    print("test shape:", test.shape)

    print("\ntrain columns:", list(train.columns))
    print("test columns:", list(test.columns))

    print("\ntrain dtypes:")
    print(train.dtypes)

    print("\ntrain first 5 rows:")
    print(train.head(5))

    print("\ntest first 5 rows:")
    print(test.head(5))

    in_train_not_test = [col for col in train.columns if col not in test.columns]
    in_test_not_train = [col for col in test.columns if col not in train.columns]

    print("\nColumns in train but not in test:", in_train_not_test)
    print("Columns in test but not in train:", in_test_not_train)


if __name__ == "__main__":
    main()
