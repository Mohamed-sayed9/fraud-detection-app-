# Enhancements — Credit Card Fraud Detection Project

This document explains, section by section, everything that was added
or changed compared to the original `Project.py`, and why each change
makes the project stronger — both as a data-science project and as a
usable application.

\---

## 1\. The core gap in the original project: labels were never used to train anything

The original script is a solid **unsupervised anomaly-detection
comparison** — Z-Score, IQR, Mahalanobis Distance, Isolation Forest,
and One-Class SVM all try to find "weird" points without ever looking
at `Class`. The `Class` column was only used *afterward*, to score how
well each method happened to agree with the truth.

That's a reasonable exercise, but it throws away the single most
valuable thing this dataset provides: **284,807 correctly labeled
transactions**. With labeled data, this is fundamentally a supervised
classification problem, and a supervised model will beat pure anomaly
detection by a wide margin — which is exactly what the results below
show.

**What was added:** a proper supervised layer (`train\\\_supervised\\\_models`
in `fraud\\\_engine.py`) with two classifiers:

* **Logistic Regression** — a fast, interpretable baseline.
* **Random Forest** — the main model; handles the non-linear,
correlated PCA features well and gives us feature importances for
free.

Both are evaluated exactly like the original five methods (Precision,
Recall, F1, ROC-AUC, confusion matrix), so all seven methods now sit
side by side in one comparison table and one dashboard.

\---

## 2\. Class imbalance was acknowledged but not actually handled for training

The original script *talks about* the 0.17% fraud rate (it's in the
docstring and the synthetic data generator), but nothing in the
pipeline does anything about it — Isolation Forest/OCSVM just get a
`contamination`/`nu` guess, and there's no mechanism at all for a
model that needs balanced classes to learn from.

**What was added:**

* `class\\\_weight="balanced"` on both new classifiers, so misclassifying
a fraud costs proportionally more than misclassifying a normal
transaction.
* Optional **SMOTE** oversampling (`imbalanced-learn`) that synthesizes
extra minority-class (fraud) examples — applied **only to the
training fold**, never to validation/test data, so scores stay
honest. It can be toggled off in the GUI if you'd rather see the
effect of class weighting alone.

\---

## 3\. No train/test separation for anything that used labels

This is the most important methodological fix. In the original code,
every method (including where labels were used for evaluation) was
scored on the exact same rows it "saw." For unsupervised methods that
never use labels at all, that's fine and standard. But it means the
project had no mechanism in place for the one case where it matters
most: a model that's actually trained on labels.

**What was added:** `split\\\_train\\\_test()` performs a **stratified 70/30
split** before any supervised training happens, so the fraud rate is
preserved in both folds. The supervised models are trained only on the
training fold; all reported metrics for them come from the held-out
test fold (then, for the final "flagged" CSVs and plots, the trained
model is applied to the full dataset for consistency with the other
methods — but its *evaluation numbers* always come from unseen data).

**Also added:** 5-fold stratified cross-validation
(`cross\\\_validate\\\_model`) on the best-performing model, for a more
robust estimate than a single lucky/unlucky split.

\---

## 4\. Fixed decision threshold (0.5) is a poor default at this class balance

`OneClassSVM`/`IsolationForest` at least let you set a target
contamination rate. A generic classifier's default 0.5 probability
threshold, on the other hand, is tuned for balanced classes — with
fraud at 0.17%, 0.5 is very often not where Precision and Recall trade
off best.

**What was added:** `tune\\\_threshold()` scans the
precision-recall curve on the validation fold and picks the threshold
that maximizes F1, instead of hard-coding 0.5. That tuned threshold is
saved alongside the model and reused everywhere the model is applied,
including single-transaction predictions in the GUI.

\---

## 5\. No feature engineering at all

`Time` (raw seconds since the first transaction) and `Amount` (heavily
right-skewed, since most transactions are small but a few are large)
were fed into the unsupervised methods essentially raw, and `Time` was
explicitly excluded from the feature set entirely.

**What was added (`engineer\\\_features()`):**

* **`Hour`** — `Time` decoded into hour-of-day (0–23). Fraud in this
dataset is known to skew toward unusual hours; the raw seconds
counter carries none of that signal on its own.
* **`Amount\\\_log`** — `log1p(Amount)` to tame the skew, which helps
both the linear model and, to a lesser extent, the tree ensemble.

These are added as new columns alongside the originals, so the five
original unsupervised methods are completely unaffected — they still
run on the same feature set as before, and only the new supervised
models pick up the engineered features automatically.

\---

## 6\. Precision-Recall curves were missing

With a 0.17% positive rate, ROC-AUC can look excellent (0.95+) even
for a mediocre model, because the false-positive rate denominator is
dominated by the huge normal class. Precision-Recall curves are the
standard way to see model quality on imbalanced problems without that
optical illusion.

**What was added:** `plot\\\_precision\\\_recall\\\_curves()`, an extra chart
(`pr\\\_curves.png`) plotted alongside the ROC curves, with Average
Precision (AP) in the legend for every method.

\---

## 7\. No explainability

Random Forest gives feature importances essentially for free, but the
original project had no equivalent for any method — a fraud analyst
using this tool would have no way to see *why* a transaction looked
anomalous.

**What was added:** `plot\\\_feature\\\_importance()` — a horizontal bar
chart of the top 15 most important features for the Random Forest
model, saved as `feature\\\_importance.png` and browsable from the GUI.

\---

## 8\. Nothing was reusable — every run retrained from scratch

The original script was a single `main()` that always recomputed
everything and never saved a model object, only CSVs and PNGs. That's
fine for a one-off comparison, but not for anything you'd actually
want to *use* afterward.

**What was added:** `save\\\_model\\\_bundle()` / `load\\\_model\\\_bundle()`
(via `joblib`) package the trained model, its `StandardScaler`, the
exact feature column order, and the tuned threshold into one
`fraud\\\_model.joblib` file. `predict\\\_single\\\_transaction()` then takes
that bundle plus a dict of raw feature values (handling the
`Hour`/`Amount\\\_log` derivation automatically) and returns a fraud
probability and verdict — this is what powers the GUI's "Check a
Transaction" tab, and it means the app doesn't need to retrain every
time it's opened.

\---

## 9\. Synthetic fallback data only had 10 features, not 30

The synthetic data generator (used when no CSV is supplied) previously
created only 10 `V`-features, which doesn't really exercise the same
high-dimensional, correlated-feature situation the real 28-PCA-feature
Kaggle dataset presents.

**What was added:** the generator now creates all 28 `V1`–`V28`
columns (plus `Amount` and `Time`) with a correlated multivariate
shift for the fraud class, so univariate methods (Z-Score/IQR)
meaningfully underperform multivariate/ML methods even on the demo
data — reproducing the real dataset's dynamics without needing a
download.

\---

## 10\. No graphical interface

The original was a CLI script (`python anomaly\\\_detection\\\_multimethod.py --csv ...`) with a hard-coded Windows file path as the default
argument. There was no way for a non-technical user (or a demo/viva
audience) to interact with it.

**What was added:** `fraud\\\_gui.py`, a Tkinter desktop application with
four tabs:

1. **Setup \& Train** — choose synthetic data, a local CSV, or a Kaggle
auto-download; tune the test split, contamination, and SMOTE
toggle; run the whole pipeline in a background thread (with a
progress indicator and live log) so the window never freezes.
2. **Results** — a sortable table of Precision/Recall/F1/ROC-AUC/#
Flagged for all 7 methods, plus a dropdown to browse every
generated chart (dashboard, ROC, PR curve, confusion matrices, PCA
scatter plots, boxplots, feature importance) without leaving the
app.
3. **Check a Transaction** — score one transaction interactively. You
can type values by hand, or click "Fill with a random NORMAL/FRAUD
example" to pull a real row from the loaded dataset for a quick,
convincing demo. The verdict is shown as a large green "Looks
legitimate" or red "FRAUD ALERT" label with the underlying
probability and threshold.
4. **Flagged Transactions** — browse what any method flagged, and
export the results to CSV.

\---

## 11\. Miscellaneous smaller fixes

* Removed the hard-coded Windows path
(`D:\\\\COLLEGE\\\\2026\\\\SUMMER\\\\Mining\\\\...`) as the CLI default — the
engine now defaults cleanly to the synthetic generator when no path
is given, so the project runs on any machine out of the box.
* `run\\\_full\\\_pipeline()` in `fraud\\\_engine.py` consolidates the old
`main()` logic into a single reusable function with a
`progress\\\_cb` callback, so the exact same code path drives both a
script/notebook usage and the GUI (no duplicated logic to keep in
sync).
* Supervised model training/scoring consistently uses plain NumPy
arrays end-to-end to avoid scikit-learn's "X does not have valid
feature names" mismatch warnings between fit and predict calls.

\---

## Result: before vs. after (synthetic demo data)

Numbers below are from a single demo run and will differ on the real
Kaggle CSV (which is a harder, noisier dataset than the synthetic
generator), but they illustrate the *shape* of the improvement:

|Method|Precision|Recall|F1|
|-|-|-|-|
|Z-Score (original)|0.02|1.00|0.04|
|IQR (original)|0.01|1.00|0.02|
|Mahalanobis (orig.)|0.35|1.00|0.51|
|Isolation Forest|0.69|1.00|0.81|
|One-Class SVM|0.05|0.86|0.10|
|**Logistic Regression (new)**|**1.00**|0.83|0.91|
|**Random Forest (new)**|**1.00**|**1.00**|**1.00**|

The unsupervised methods are still valuable to keep in the comparison
— they show what's achievable *without* any labels, which matters if
you ever need to flag genuinely novel fraud patterns the model hasn't
seen labeled examples of. But for the labeled data we actually have,
the supervised model is the one to deploy.


---

## 12. Version 2 — alignment with the project proposal

Everything promised in the proposal is now implemented.

| Proposal promise | Implementation |
|---|---|
| Logistic Regression, Random Forest, XGBoost | `train_supervised_models()` in `fraud_engine.py` |
| Deep learning: MLP **and** Autoencoder (PyTorch) | `TorchMLPClassifier`, `AutoencoderDetector` (sklearn-style wrappers, so tuning / CV / joblib all work) |
| Anomaly-detection comparison (5 extra models) | Z-Score, IQR, Mahalanobis, Isolation Forest, One-Class SVM — kept as-is |
| Train / validation / test splits, no leakage | `split_train_val_test()`; scaler fit on train only; SMOTE on train only; threshold + best-model choice on validation; final numbers on test only |
| Precision, Recall, F1, **PR-AUC** | `evaluate_method()` now returns `pr_auc`; shown in the table, dashboard, PR curves |
| **Execution time** and **model complexity** | training time, inference ms per 1,000 transactions, parameters / tree nodes, per model (`comparison_table.csv`, `runtime_complexity.png`) |
| EDA: class balance, amount & time histograms, boxplots, correlation heatmap | `plot_eda()` + existing boxplots |
| Streamlit app, single and **batch** scoring | `streamlit_app.py` + `predict_batch()` |

Methodology notes worth mentioning in the report / viva:

* **Fair comparison:** all 10 methods are scored on the *same* held-out test rows, so supervised and unsupervised numbers are directly comparable. (Previously the supervised models were also scored on rows they had trained on.)
* **Threshold tuning** moved from the test set to the validation set, and picks the middle of the best-F1 plateau instead of its edge.
* **Autoencoder** is trained on normal transactions only; its reconstruction error is the anomaly score (mapped to [0,1] for display — an anomaly score, not a calibrated probability).
* **Anomaly-detection timing:** "train time" = fitting + scoring all rows; Z-Score and IQR are stateless rules, so IQR has no inference-time entry.
