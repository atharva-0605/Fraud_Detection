I am connecting a Streamlit UI (folder ui/, run from inside ui/ with: streamlit run app.py) to our trained fraud model. The only file that talks to the model is ui/model_adapter.py (class Backend). The adapter reads: outputs/model.joblib (one sklearn Pipeline with predict_proba), scripts/features.py (make_features) with scripts/__init__.py, outputs/threshold.json (keys winner, threshold; fraud means risk >= threshold), outputs/oof_<winner>.npy and outputs/y_train.npy, outputs/model_comparison.json, and optionally train.csv, test.csv, sample_submission.csv and predictions.csv in the project folder.

RULES:
1. One small task per message. No bonus changes. Stop and wait after each task.
2. Never invent or estimate numbers, column names or results. Every number you report must come from code you ran. Show the raw terminal output.
3. Do NOT edit anything in scripts/ or outputs/, and do not edit or overwrite any CSV. Do not retrain anything. predictions.csv must stay byte-for-byte unchanged.
4. Only edit files inside ui/, and only after I approve a specific fix. If something does not match, show the exact error and propose the smallest fix.
5. Use the existing .venv. Do not install anything unless I approve.
6. Never commit or push. Never run git add . (only git add ui/ if I ask).
7. The "expected" values I give you are for comparison only. Compute the real value, print it, and say MATCH or MISMATCH. Never copy an expected value into your answer as if you had computed it.
8. End every task with: (a) what you did in 2 or 3 lines, (b) any problem or doubt, (c) "Ready for next".
