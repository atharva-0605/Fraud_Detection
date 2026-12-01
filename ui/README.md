# FraudLens UI

A Streamlit dashboard for our fraud detection model.
It shows a live transaction checker, model scores, batch scoring and a model comparison.

## Run it

1. Open a terminal in the project folder and activate the venv:
   - PowerShell: `.\.venv\Scripts\Activate.ps1`
   - Command Prompt: `.venv\Scripts\activate`
2. Install the packages (first time only):
   - `python -m pip install -r requirements.txt`
   - `python -m pip install -r ui/requirements_ui.txt`
3. Go into the UI folder: `cd ui`
4. Start the app: `streamlit run app.py`
5. Open http://localhost:8501 if the browser does not open by itself.
6. Stop the app with `Ctrl + C`.

## Demo mode and Live mode

- **Demo model** (amber badge): `outputs/model.joblib` is missing, so sample numbers are shown.
- **Live model** (green badge): the real model is loaded.
- After copying new files into `outputs/`, press **Reload files** at the bottom of the page.

## Files the UI needs

In `outputs/`: `model.joblib`, `threshold.json`, `model_comparison.json`,
`oof_logreg_tuned.npy`, `y_train.npy`

In the project folder: `scripts/features.py`, `scripts/__init__.py`
(optional, for charts and checks: `train.csv`, `test.csv`, `sample_submission.csv`, `predictions.csv`)

CSV files and `y_train.npy` are shared directly and are not committed to Git.

## Files in this folder

- `app.py`: the pages and charts
- `model_adapter.py`: loads the model and gives answers to the UI
- `mock_data.py`: sample numbers for Demo mode
- `styles.css`: colors and layout
- `.streamlit/config.toml`: light theme
