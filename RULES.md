PROJECT: Fraud transaction detection (binary classification). Files: train.csv (has target 'fraud'), test.csv (no target), sample_submission.csv. Final output: predictions.csv with columns transaction_id,fraud.

RULES:
1. Do exactly ONE small task per message. No extra steps, no bonus files. When done, stop and wait.
2. Never invent, estimate or guess numbers, column names or results. Every number you report must come from code you actually ran in this session. Quote the real terminal output exactly.
3. If a file, column or value is missing, say so. Never create placeholder or fake data.
4. Print the real column names before using any column. Use only columns that exist.
5. Write each phase as its own small Python script in scripts/ and save outputs to outputs/. Run it and show me the raw terminal output.
6. If code errors, show the full error and fix only that error. Do not rewrite unrelated code.
7. Fit imputers, encoders and scalers on train.csv only, then apply them to test.csv. Never learn or tune anything from test.csv.
8. Never use transaction_id as a model feature.
9. Use random_state=42 everywhere.
10. End every task with: (a) what you did in 2 to 3 lines, (b) any problem or doubt you noticed, (c) "Ready for next".
