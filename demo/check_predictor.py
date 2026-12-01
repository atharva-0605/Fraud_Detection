"""Proves the saved model + preprocessing reproduce the files from the main pipeline."""
import numpy as np
import pandas as pd

from demo.predictor import FraudPredictor

test = pd.read_csv("test.csv")
out, _ = FraudPredictor().predict_df(test.drop(columns=["transaction_id"]))

ids = pd.read_csv("outputs/test_ids.csv").transaction_id
print("1) row order same as test_ids.csv :", "PASS" if (test.transaction_id.values == ids.values).all() else "FAIL")

try:
    ref = np.load("outputs/test_proba.npy")
    d = float(np.abs(ref - out.fraud_probability.values).max())
    print("2) probabilities vs outputs/test_proba.npy, max diff:", d, "PASS" if d < 1e-6 else "FAIL (different model than Task 5.1?)")
except FileNotFoundError:
    print("2) outputs/test_proba.npy not found - skipped")

try:
    sub = pd.read_csv("predictions.csv")
    same = (sub.fraud.values == out.fraud.values).mean()
    print(f"3) labels equal to predictions.csv: {same:.2%}", "PASS" if same == 1 else "FAIL")
except FileNotFoundError:
    print("3) predictions.csv not found - skipped")
