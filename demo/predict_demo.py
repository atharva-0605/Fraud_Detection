"""Terminal demo:  python -m demo.predict_demo --n 5   (or --id ZD04845)"""
import argparse
import json

import pandas as pd

from demo.predictor import FraudPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3, help="how many random test rows")
ap.add_argument("--id", type=str, default=None, help="a specific transaction_id from test.csv")
args = ap.parse_args()

test = pd.read_csv("test.csv")
rows = test[test.transaction_id == args.id] if args.id else test.sample(args.n, random_state=42)
p = FraudPredictor()

for _, r in rows.iterrows():
    rec = r.drop("transaction_id").to_dict()
    rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
    print(r.transaction_id, json.dumps(p.predict_one(rec), indent=2, default=str))
