import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from scripts.features import CAT_COLS, NUMERIC_COLS, log1p_numeric_block, make_features


def main() -> None:
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    print("train.csv columns:", list(train.columns))
    print("test.csv columns:", list(test.columns))

    with open("outputs/best_logreg_tuned.json", "r", encoding="utf-8") as f:
        best_cfg = json.load(f)
    with open("outputs/threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    c_val = best_cfg["C"]
    print(f"\nLoaded C={c_val}, threshold={threshold}")

    y = train["fraud"].to_numpy()
    X = make_features(train)

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(log1p_numeric_block)),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipe = Pipeline(
        [
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ("scaler", StandardScaler()),
        ]
    )

    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        [
            ("prep", prep),
            (
                "clf",
                LogisticRegression(
                    C=c_val,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X, y)
    joblib.dump(pipeline, "outputs/model.joblib", compress=True)
    print("Saved pipeline to outputs/model.joblib")

    ohe = pipeline.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    print("\nOneHotEncoder categories:")
    for col, cats in zip(CAT_COLS, ohe.categories_):
        print(f"  {col}: {cats.tolist()}")

    X_test = make_features(test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    labels = (proba >= threshold).astype(int)

    old_proba = np.load("outputs/test_proba.npy")
    old_labels = np.load("outputs/test_labels.npy")

    abs_diff = np.abs(proba - old_proba)
    max_prob_diff = float(abs_diff.max())
    label_diff_mask = labels != old_labels
    label_diff_count = int(label_diff_mask.sum())

    print(f"\nRegression check:")
    print(f"  Max absolute probability difference: {max_prob_diff:.12e}")
    print(f"  Label differences count: {label_diff_count}")

    if label_diff_count != 0 or max_prob_diff >= 1e-6:
        diff_mask = label_diff_mask | (abs_diff >= 1e-6)
        diff_df = pd.DataFrame(
            {
                "transaction_id": test.loc[diff_mask, "transaction_id"],
                "old_probability": old_proba[diff_mask],
                "new_probability": proba[diff_mask],
            }
        )
        print("\nDiffering rows:")
        print(diff_df.to_string(index=False))
        raise SystemExit(1)

    print("REGRESSION CHECK PASSED.")


if __name__ == "__main__":
    main()
