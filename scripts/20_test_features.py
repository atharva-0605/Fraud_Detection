import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from scripts.features import CAT_COLS, NUMERIC_COLS, make_features


def compare_dataset(name: str, new_df: pd.DataFrame, ref_df: pd.DataFrame) -> bool:
    print(f"=== {name} ===")
    print(f"new shape: {new_df.shape}, ref shape: {ref_df.shape}")

    nan_count = int(new_df.isna().sum().sum())
    num_only = new_df.select_dtypes(include="number")
    inf_count = int(np.isinf(num_only.to_numpy()).sum())
    print(f"NaN count: {nan_count}, inf count: {inf_count}")

    all_ok = (nan_count == 0) and (inf_count == 0)

    print("\nMax absolute difference per NUMERIC_COLS:")
    for col in NUMERIC_COLS:
        max_diff = float((new_df[col] - ref_df[col]).abs().max())
        print(f"  {col}: {max_diff:.12g}")
        if max_diff >= 1e-9 or np.isnan(max_diff):
            all_ok = False
            diff_mask = (new_df[col] - ref_df[col]).abs() >= 1e-9
            print(f"  First 5 differing rows for {col}:")
            print(pd.DataFrame({"new": new_df.loc[diff_mask, col], "ref": ref_df.loc[diff_mask, col]}).head(5))

    print("\nCategorical differing row counts:")
    for col in CAT_COLS:
        diff_mask = new_df[col].astype(str) != ref_df[col].astype(str)
        diff_count = int(diff_mask.sum())
        print(f"  {col}: {diff_count}")
        if diff_count > 0:
            all_ok = False
            print(f"  First 5 differing rows for {col}:")
            print(pd.DataFrame({"new": new_df.loc[diff_mask, col], "ref": ref_df.loc[diff_mask, col]}).head(5))

    print()
    return all_ok


def main() -> None:
    raw_train = pd.read_csv("train.csv")
    raw_test = pd.read_csv("test.csv")
    ref_train = pd.read_csv("outputs/train_feat.csv")
    ref_test = pd.read_csv("outputs/test_feat.csv")

    print("raw_train columns:", list(raw_train.columns))
    print("raw_test columns:", list(raw_test.columns))
    print("ref_train columns:", list(ref_train.columns))
    print("ref_test columns:", list(ref_test.columns))
    print()

    new_train = make_features(raw_train)
    new_test = make_features(raw_test)

    ok_train = compare_dataset("train", new_train, ref_train)
    ok_test = compare_dataset("test", new_test, ref_test)

    if not (ok_train and ok_test):
        print("COMPARISON FAILED: differences or NaN/inf detected.")
        raise SystemExit(1)

    print("ALL CHECKS PASSED: make_features matches outputs/train_feat.csv and outputs/test_feat.csv with 0 NaN/inf.")


if __name__ == "__main__":
    main()
