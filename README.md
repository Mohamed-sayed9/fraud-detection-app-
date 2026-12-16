# Credit Card Fraud Detection — Final Project

An enhanced version of the original multi-method anomaly detection
script, now with a trained supervised model and a desktop GUI.

## Files

|File|What it is|
|-|-|
|`fraud\\\\\\\_engine.py`|All the data science: loading, feature engineering, the 5 original unsupervised methods, the new supervised models, evaluation, plots, model save/load|
|`fraud\\\\\\\_gui.py`|The desktop GUI (Tkinter) — run this to use the app|
|`requirements.txt`|Python dependencies|
|`ENHANCEMENTS.md`|Full write-up of what was added/changed and why|
|`output/`|Created automatically — charts, CSVs, and the trained model land here|

## 1\. Install dependencies

```bash
pip install -r requirements.txt
```

On Linux, Tkinter is a separate OS package, not a pip package:

```bash
sudo apt-get install python3-tk
```

## 2\. Get the dataset (optional)

The app runs out of the box with realistic **synthetic** demo data, so
you can try it immediately with no download. For the real results,
get the Kaggle dataset one of two ways:

* **Manual:** download `creditcard.csv` from
[https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and point
the GUI at it with the "Load a CSV file" option.
* **Automatic:** tick "Download real Kaggle dataset" in the GUI (needs
`pip install kagglehub` and a Kaggle account for the first login).

## 3\. Run the GUI

```bash
python fraud\\\\\\\_gui.py
```

1. **Setup \& Train tab** — pick a data source, adjust parameters if
you like (test split, contamination, SMOTE), click **Run Full
Analysis**. Progress streams into the log console; this takes a
few seconds on synthetic data and roughly 1–3 minutes on the full
284,807-row Kaggle file (One-Class SVM is the slow part).
2. **Results tab** — see Precision/Recall/F1/ROC-AUC for every method
in a table, and flip through the generated charts (ROC curves,
Precision-Recall curves, confusion matrices, feature importance,
the combined dashboard, etc).
3. **Check a Transaction tab** — score one transaction with the
trained model. Use "Fill with a random NORMAL/FRAUD example" to
pull a real row from the loaded data, or type your own values, then
click **Check Transaction**.
4. **Flagged Transactions tab** — browse what each method flagged and
export any of them to CSV.

## 4\. Run the original CLI-style pipeline (no GUI)

```python
from fraud\\\\\\\_engine import run\\\\\\\_full\\\\\\\_pipeline
run\\\\\\\_full\\\\\\\_pipeline(csv\\\\\\\_path="creditcard.csv", outdir="output")
```

This reproduces everything the GUI does (including the trained model
`output/fraud\\\\\\\_model.joblib`) without opening a window — handy for
batch runs or notebooks.

## Streamlit web app (proposal deliverable)

```bash
streamlit run streamlit_app.py
```

* **Sidebar** — train / retrain the whole pipeline on synthetic data or your own `creditcard.csv`.
* **Model Comparison** — all 10 methods on the held-out test set, plus every chart (ROC, PR, confusion matrices, execution time & complexity, EDA, feature importance).
* **Single Transaction** — type values or load a legit / fraud example, get a risk score.
* **Batch Scoring** — upload a CSV, score every row, download the result.

## Models compared (10)

| Type | Models |
|---|---|
| Supervised ML | Logistic Regression, Random Forest, XGBoost |
| Deep learning (PyTorch) | MLP, Autoencoder |
| Anomaly detection | Z-Score, IQR, Mahalanobis, Isolation Forest, One-Class SVM |

Data is split into stratified train / validation / test sets; thresholds and the best model are chosen on validation, and all reported numbers come from the untouched test set. See `ENHANCEMENTS.md` section 12.
