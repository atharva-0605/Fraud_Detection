import pandas as pd


def status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def main() -> None:
    pred = pd.read_csv("predictions.csv")
    sample = pd.read_csv("sample_submission.csv")
    test = pd.read_csv("test.csv")

    print("predictions.csv columns:", list(pred.columns))
    print("sample_submission.csv columns:", list(sample.columns))
    print("test.csv columns:", list(test.columns))
    print()

    c1 = (len(pred) == len(sample)) and (len(pred) == len(test))
    print(
        f"1. Row counts match: {status(c1)} "
        f"(predictions={len(pred)}, sample_submission={len(sample)}, test={len(test)})"
    )

    c2 = list(pred.columns) == ["transaction_id", "fraud"]
    print(f"2. Exact columns ['transaction_id', 'fraud']: {status(c2)} (actual={list(pred.columns)})")

    if "transaction_id" in pred.columns and "transaction_id" in sample.columns:
        pred_set = set(pred["transaction_id"])
        sample_set = set(sample["transaction_id"])
        diff_count = len(pred_set ^ sample_set)
        c3 = pred_set == sample_set
        print(
            f"3. transaction_id set equals sample_submission: {status(c3)} "
            f"(pred_unique={len(pred_set)}, sample_unique={len(sample_set)}, symmetric_diff={diff_count})"
        )

        same_len_s = len(pred) == len(sample)
        matches_s = int((pred["transaction_id"] == sample["transaction_id"]).sum()) if same_len_s else 0
        c4 = same_len_s and (matches_s == len(sample))
        print(
            f"4. transaction_id order matches sample_submission: {status(c4)} "
            f"(matching_positions={matches_s}/{len(sample)})"
        )
    else:
        print("3. transaction_id set equals sample_submission: FAIL (missing transaction_id column)")
        print("4. transaction_id order matches sample_submission: FAIL (missing transaction_id column)")

    if "transaction_id" in pred.columns and "transaction_id" in test.columns:
        same_len_t = len(pred) == len(test)
        matches_t = int((pred["transaction_id"] == test["transaction_id"]).sum()) if same_len_t else 0
        c5 = same_len_t and (matches_t == len(test))
        print(
            f"5. transaction_id order matches test.csv: {status(c5)} "
            f"(matching_positions={matches_t}/{len(test)})"
        )
    else:
        print("5. transaction_id order matches test.csv: FAIL (missing transaction_id column)")

    if "transaction_id" in pred.columns:
        dup_count = int(pred["transaction_id"].duplicated().sum())
        c6 = dup_count == 0
        print(f"6. No duplicate transaction_id values: {status(c6)} (duplicates={dup_count})")
    else:
        print("6. No duplicate transaction_id values: FAIL (missing transaction_id column)")

    if "fraud" in pred.columns:
        is_int = bool(pd.api.types.is_integer_dtype(pred["fraud"]))
        unique_vals = sorted(pred["fraud"].dropna().unique().tolist())
        c7 = is_int and set(unique_vals).issubset({0, 1}) and (pred["fraud"].isna().sum() == 0)
        print(
            f"7. fraud contains only integers 0 and 1: {status(c7)} "
            f"(dtype={pred['fraud'].dtype}, unique={unique_vals})"
        )
    else:
        print("7. fraud contains only integers 0 and 1: FAIL (missing fraud column)")

    missing_per_col = {col: int(pred[col].isna().sum()) for col in pred.columns}
    total_missing = sum(missing_per_col.values())
    c8 = total_missing == 0
    print(f"8. No missing values in either column: {status(c8)} (missing={missing_per_col}, total={total_missing})")

    if "fraud" in pred.columns:
        print("\nfraud value counts:")
        print(pred["fraud"].value_counts())


if __name__ == "__main__":
    main()
