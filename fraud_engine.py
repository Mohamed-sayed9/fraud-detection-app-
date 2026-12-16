"""
fraud_engine.py
================
Core engine for the Credit Card Fraud Detection project.

This module is the enhanced backend behind the original
`anomaly_detection_multimethod.py` script. It keeps the five original
unsupervised anomaly-detection methods (Z-Score, IQR, Mahalanobis,
Isolation Forest, One-Class SVM) and adds a proper SUPERVISED layer on
top, since the dataset actually ships with ground-truth fraud labels
(`Class`), which the original script only used for *scoring* methods
after the fact rather than for *training* a model.

See ENHANCEMENTS.md (shipped alongside this file) for the full
before/after rationale. In short, this module adds:

  1. Feature engineering  (Hour-of-day from Time, log-scaled Amount)
  2. A proper stratified train/test split (no leakage for the
     supervised model — unsupervised methods still fit on all rows,
     which is standard practice since they never see labels)
  3. Two supervised classifiers: Logistic Regression (baseline) and
     Random Forest (main model), both with class-weighting
  4. Optional SMOTE oversampling of the minority (fraud) class,
     applied ONLY to the training fold
  5. Decision-threshold tuning via the precision/recall curve instead
     of a hard-coded 0.5 cutoff
  6. Stratified k-fold cross-validation for a robustness estimate
  7. Model persistence (joblib) so a trained model can be reused by
     the GUI without retraining every time
  8. A single-transaction prediction helper for the GUI's "Check a
     Transaction" tab
  9. A couple of extra plots: Precision-Recall curve and Random
     Forest feature importance

All of the original functions are kept with the same names/signatures
so nothing that depended on them breaks.

v2 — aligned with the project proposal:
  * 5 supervised / deep-learning models: Logistic Regression, Random
    Forest, XGBoost, MLP (PyTorch) and Autoencoder (PyTorch), plus the 5
    unsupervised detectors = 10 methods compared
  * Stratified TRAIN / VALIDATION / TEST split; threshold + best model are
    chosen on validation, scaler is fit on train only, and every method is
    scored on the same untouched test rows
  * PR-AUC, training time, inference time and model size in the table
  * Full EDA charts (class balance, Amount/Time histograms, correlation)
  * predict_batch() for CSV scoring (used by streamlit_app.py)
"""

from __future__ import annotations

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import EmpiricalCovariance
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_curve, roc_auc_score, precision_recall_fscore_support, confusion_matrix,
    precision_recall_curve, average_precision_score,
)

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
_UNSUP_MODELS = {}   # fitted unsupervised models, kept for size / timing reports


# ----------------------------------------------------------------------
# 1. DATA LOADING  (unchanged from the original project)
# ----------------------------------------------------------------------
def download_from_kaggle() -> str | None:
    """Auto-download the real Kaggle 'Credit Card Fraud Detection' dataset
    via kagglehub. Requires `pip install kagglehub` and a Kaggle account
    (kagglehub will prompt for API credentials / open a browser login on
    first use, then caches the dataset locally after that)."""
    try:
        import kagglehub
    except ImportError:
        print("kagglehub is not installed. Run: pip install kagglehub")
        return None

    try:
        print("Downloading dataset from Kaggle via kagglehub (first run may prompt for login)...")
        dataset_dir = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        csv_path = os.path.join(dataset_dir, "creditcard.csv")
        if os.path.exists(csv_path):
            print(f"Downloaded -> {csv_path}")
            return csv_path
        for f in os.listdir(dataset_dir):
            if f.lower().endswith(".csv"):
                found = os.path.join(dataset_dir, f)
                print(f"Downloaded -> {found}")
                return found
        print("Download succeeded but no CSV file was found inside it.")
        return None
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        print("Falling back to synthetic data. You can also download manually from:")
        print("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        return None


def load_data(csv_path: str | None, use_kaggle: bool = False) -> pd.DataFrame:
    if csv_path and os.path.exists(csv_path):
        print(f"Loading real dataset from: {csv_path}")
        return pd.read_csv(csv_path)

    if use_kaggle:
        downloaded_path = download_from_kaggle()
        if downloaded_path:
            return pd.read_csv(downloaded_path)

    print("No CSV found — generating synthetic demo data (realistic 0.17% fraud rate).")
    return generate_synthetic_data()


def generate_synthetic_data(n_normal: int = 50000, n_fraud: int = 90, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Mimics the real Kaggle dataset's structure (28 PCA-style V-features
    + Amount + Time) AND its severe class imbalance (~0.17% fraud), which
    is what makes evaluation interesting. Used only as a stand-in when no
    real CSV is supplied, so the app is runnable out of the box."""
    rng = np.random.default_rng(seed)

    n_features = 28  # mirrors the real dataset's V1..V28
    normal = pd.DataFrame(
        rng.normal(0, 1, size=(n_normal, n_features)),
        columns=[f"V{i+1}" for i in range(n_features)],
    )
    normal["Amount"] = rng.gamma(2.0, 40, n_normal)
    normal["Time"] = rng.integers(0, 172800, n_normal)
    normal["Class"] = 0

    # Correlated shift for fraud: not just marginal shifts, but a
    # rotated/correlated shift so univariate z-score alone won't
    # catch everything (this is what makes Mahalanobis/IsolationForest/
    # the supervised model meaningfully better in the comparison).
    shift = rng.normal(2.2, 0.8, n_features) * rng.choice([1, -1], n_features)
    fraud = pd.DataFrame(
        rng.normal(shift, 1.3, size=(n_fraud, n_features)),
        columns=[f"V{i+1}" for i in range(n_features)],
    )
    fraud["Amount"] = rng.gamma(3.0, 250, n_fraud)
    fraud["Time"] = rng.integers(0, 172800, n_fraud)
    fraud["Class"] = 1

    df = pd.concat([normal, fraud], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------
# 2. FEATURE ENGINEERING  (NEW)
# ----------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds two engineered features on top of the raw columns:

    - Hour: time-of-day (0-23) derived from the `Time` column (seconds
      elapsed since the first transaction). Fraud in this dataset is
      known to cluster at unusual hours, and the raw `Time` counter by
      itself carries no such signal — the model needs it decoded.
    - Amount_log: log1p(Amount). Transaction amount is extremely
      right-skewed (a few huge outlier amounts dominate the raw scale),
      so tree/linear models both benefit from a log transform.

    Both are added as new columns; the original Amount/Time columns are
    left untouched so the unsupervised methods keep working exactly as
    before.
    """
    df = df.copy()
    if "Time" in df.columns:
        df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)
    if "Amount" in df.columns:
        df["Amount_log"] = np.log1p(df["Amount"])
    return df


# ----------------------------------------------------------------------
# 3. PREPROCESSING  (kept, feature_cols now naturally include the new
#    engineered columns since they're numeric and not excluded)
# ----------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    df = df.dropna().copy()
    exclude = {"Class", "Time"}
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(df[feature_cols]), columns=feature_cols, index=df.index)
    return df, feature_cols, X_scaled, scaler


# ----------------------------------------------------------------------
# 4. UNSUPERVISED DETECTION METHODS  (unchanged from the original)
#    Each returns (score: higher = more anomalous, pred: bool Series)
# ----------------------------------------------------------------------
def method_zscore(X_scaled: pd.DataFrame, threshold: float = 3.0):
    max_abs_z = X_scaled.abs().max(axis=1)
    pred = max_abs_z > threshold
    return max_abs_z, pred


def method_iqr(df: pd.DataFrame, feature_cols: list, k: float = 1.5):
    score = pd.Series(0.0, index=df.index)
    outside_any = pd.Series(False, index=df.index)
    for col in feature_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - k * iqr, q3 + k * iqr
        dist_below = (lower - df[col]).clip(lower=0) / iqr
        dist_above = (df[col] - upper).clip(lower=0) / iqr
        col_score = np.maximum(dist_below, dist_above)
        score = np.maximum(score, col_score)
        outside_any |= (df[col] < lower) | (df[col] > upper)
    return score, outside_any


def method_mahalanobis(X_scaled: pd.DataFrame, threshold_percentile: float = 99.5):
    cov = EmpiricalCovariance().fit(X_scaled.values)
    _UNSUP_MODELS["Mahalanobis"] = cov
    dist = cov.mahalanobis(X_scaled.values)
    dist = pd.Series(dist, index=X_scaled.index)
    cutoff = np.percentile(dist, threshold_percentile)
    pred = dist > cutoff
    return dist, pred


def method_isolation_forest(X_scaled: pd.DataFrame, contamination: float = 0.0025):
    model = IsolationForest(contamination=contamination, random_state=RANDOM_STATE, n_estimators=200)
    model.fit(X_scaled.values)
    _UNSUP_MODELS["Isolation Forest"] = model
    score = -model.decision_function(X_scaled.values)
    pred = model.predict(X_scaled.values) == -1
    return pd.Series(score, index=X_scaled.index), pd.Series(pred, index=X_scaled.index)


def method_one_class_svm(X_scaled: pd.DataFrame, nu: float = 0.0025, subsample: int = 5000):
    n = len(X_scaled)
    if n > subsample:
        idx = X_scaled.sample(n=subsample, random_state=RANDOM_STATE).index
        train_X = X_scaled.loc[idx]
    else:
        train_X = X_scaled

    model = OneClassSVM(kernel="rbf", nu=nu, gamma="scale")
    model.fit(train_X.values)
    _UNSUP_MODELS["One-Class SVM"] = model
    score = -model.decision_function(X_scaled.values)
    pred = model.predict(X_scaled.values) == -1
    return pd.Series(score, index=X_scaled.index), pd.Series(pred, index=X_scaled.index)


# ----------------------------------------------------------------------
# 5. SUPERVISED DETECTION  (NEW)
# ----------------------------------------------------------------------
def split_train_test(X_scaled: pd.DataFrame, y: pd.Series, test_size: float = 0.3):
    """Stratified split so the tiny fraud class is represented
    proportionally in both train and test folds."""
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


def split_train_val_test(X, y, val_size: float = 0.15, test_size: float = 0.15):
    """Stratified TRAIN / VALIDATION / TEST split (as promised in the
    project proposal).

      train       -> fit the models (SMOTE is applied to this fold only)
      validation  -> tune the decision threshold + pick the best model
      test        -> touched ONCE at the very end for the reported metrics
    """
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    rel_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ----------------------------------------------------------------------
# 5b. DEEP LEARNING MODELS (NEW) — PyTorch, wrapped to behave like
#     scikit-learn classifiers (fit / predict_proba / clone-able) so
#     threshold tuning, cross-validation and joblib saving all just work.
# ----------------------------------------------------------------------
def _require_torch():
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for the deep-learning models: pip install torch")


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Multi-Layer Perceptron (supervised deep learning).

    Input -> Dense(h1)+ReLU+Dropout -> Dense(h2)+ReLU+Dropout -> 1 logit.
    Trained with class-weighted binary cross-entropy (pos_weight), so it
    still pays attention to the rare fraud class even without SMOTE.
    """

    def __init__(self, hidden=(64, 32), epochs: int = 15, batch_size: int = 512,
                 lr: float = 1e-3, dropout: float = 0.2, random_state: int = RANDOM_STATE):
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.dropout = dropout
        self.random_state = random_state

    def fit(self, X, y):
        _require_torch()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        layers, d_in = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(self.dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, 1))
        self.net_ = nn.Sequential(*layers)

        n_pos = max(float(y.sum()), 1.0)
        n_neg = max(float(len(y) - y.sum()), 1.0)
        pos_weight = torch.tensor([min(n_neg / n_pos, 100.0)], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)

        Xt, yt = torch.from_numpy(X), torch.from_numpy(y).unsqueeze(1)
        self.net_.train()
        for _ in range(self.epochs):
            perm = rng.permutation(len(X))
            for i in range(0, len(X), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        self.net_.eval()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            p = torch.sigmoid(self.net_(X)).squeeze(1).numpy()
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class AutoencoderDetector(BaseEstimator, ClassifierMixin):
    """Autoencoder (deep learning, semi-supervised anomaly detection).

    Trained ONLY on normal transactions: it learns to compress and
    rebuild "normal" behaviour, so a fraudulent transaction rebuilds
    badly. The reconstruction error is the anomaly score.

    `predict_proba` maps the error to [0, 1) with err / (err + scale),
    where `scale` is the 99th-percentile training error of normal rows.
    That is a monotone anomaly score, NOT a calibrated probability —
    the decision threshold is tuned on the validation fold like for
    every other model.
    """

    def __init__(self, hidden: int = 16, bottleneck: int = 8, epochs: int = 20,
                 batch_size: int = 512, lr: float = 1e-3, random_state: int = RANDOM_STATE):
        self.hidden = hidden
        self.bottleneck = bottleneck
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state

    def fit(self, X, y):
        _require_torch()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        normal = X[y == 0]                      # learn from NORMAL rows only
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        d = X.shape[1]
        self.net_ = nn.Sequential(
            nn.Linear(d, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.bottleneck), nn.ReLU(),     # bottleneck
            nn.Linear(self.bottleneck, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, d),
        )
        loss_fn = nn.MSELoss()
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        Xt = torch.from_numpy(normal)
        self.net_.train()
        for _ in range(self.epochs):
            perm = rng.permutation(len(normal))
            for i in range(0, len(normal), self.batch_size):
                batch = Xt[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(self.net_(batch), batch)
                loss.backward()
                opt.step()
        self.net_.eval()
        self.scale_ = float(max(np.percentile(self.reconstruction_error(normal), 99), 1e-6))
        self.classes_ = np.array([0, 1])
        return self

    def reconstruction_error(self, X):
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            rec = self.net_(X)
        return ((rec - X) ** 2).mean(dim=1).numpy()

    def predict_proba(self, X):
        err = self.reconstruction_error(X)
        p = err / (err + self.scale_)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ----------------------------------------------------------------------
# 5c. SUPERVISED + DEEP LEARNING TRAINING  (5 models)
# ----------------------------------------------------------------------
MODEL_TYPES = {
    "Logistic Regression": "Supervised ML",
    "Random Forest": "Supervised ML",
    "XGBoost": "Supervised ML",
    "MLP (Neural Network)": "Deep Learning",
    "Autoencoder": "Deep Learning",
    "Z-Score": "Anomaly Detection",
    "IQR": "Anomaly Detection",
    "Mahalanobis": "Anomaly Detection",
    "Isolation Forest": "Anomaly Detection",
    "One-Class SVM": "Anomaly Detection",
}


def train_supervised_models(X_train, y_train, use_smote: bool = True,
                            return_times: bool = False, progress_cb=None):
    """Trains the five supervised / deep-learning models from the proposal:

        Logistic Regression (baseline), Random Forest, XGBoost,
        MLP (neural network) and Autoencoder.

    All of them see the TRAINING fold only. Imbalance is handled with
    class weights (LR / RF / MLP / XGBoost) and, optionally, SMOTE on the
    training fold only. The Autoencoder always trains on normal rows
    only (SMOTE's synthetic frauds are ignored by it by design).

    Models whose library is missing (xgboost / torch) are skipped with a
    message instead of crashing the whole pipeline.
    """
    def log(msg):
        if progress_cb:
            progress_cb(msg)

    X_train_arr = X_train.values if hasattr(X_train, "values") else np.asarray(X_train)
    y_train_arr = y_train.values if hasattr(y_train, "values") else np.asarray(y_train)

    if use_smote and SMOTE_AVAILABLE:
        n_fraud_train = int((y_train_arr == 1).sum())
        k_neighbors = max(1, min(5, n_fraud_train - 1)) if n_fraud_train > 1 else 1
        sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
        X_fit, y_fit = sm.fit_resample(X_train_arr, y_train_arr)
    else:
        X_fit, y_fit = X_train_arr, y_train_arr

    n_pos = max(int((y_fit == 1).sum()), 1)
    n_neg = int((y_fit == 0).sum())

    builders = {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=None, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1),
    }
    if XGB_AVAILABLE:
        builders["XGBoost"] = lambda: XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=n_neg / n_pos,
            eval_metric="aucpr", tree_method="hist", n_jobs=-1,
            random_state=RANDOM_STATE, verbosity=0)
    else:
        log("  [skip] XGBoost not installed -> pip install xgboost")
    if TORCH_AVAILABLE:
        builders["MLP (Neural Network)"] = lambda: TorchMLPClassifier()
        builders["Autoencoder"] = lambda: AutoencoderDetector()
    else:
        log("  [skip] MLP / Autoencoder need PyTorch -> pip install torch")

    models, times = {}, {}
    for name, build in builders.items():
        log(f"  Training {name}...")
        model = build()
        t0 = time.perf_counter()
        model.fit(X_fit, y_fit)
        times[name] = time.perf_counter() - t0
        models[name] = model

    return (models, times) if return_times else models


def model_complexity(model):
    """Returns (numeric_value, human_readable_string) describing how big
    a trained model is — parameters for linear / neural models, number
    of trees (and nodes) for tree ensembles."""
    if isinstance(model, LogisticRegression):
        n = int(model.coef_.size + model.intercept_.size)
        return n, f"{n:,} parameters"
    if isinstance(model, RandomForestClassifier):
        nodes = int(sum(e.tree_.node_count for e in model.estimators_))
        return nodes, f"{len(model.estimators_)} trees / {nodes:,} nodes"
    if XGB_AVAILABLE and isinstance(model, XGBClassifier):
        dump = model.get_booster().get_dump()
        nodes = int(sum(len(t.strip().split("\n")) for t in dump))
        return nodes, f"{len(dump)} trees / {nodes:,} nodes"
    if TORCH_AVAILABLE and hasattr(model, "net_"):
        n = int(sum(p.numel() for p in model.net_.parameters()))
        return n, f"{n:,} parameters"
    return 0, "n/a"


def time_inference(model, X, repeats: int = 3) -> float:
    """Milliseconds needed to score 1,000 transactions (best of N runs)."""
    X = np.asarray(X)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(X)
        best = min(best, time.perf_counter() - t0)
    return best / max(len(X), 1) * 1000.0 * 1000.0


def tune_threshold(model, X_val, y_val) -> float:
    """Picks the probability threshold that maximizes F1 on the
    precision/recall curve, instead of blindly using 0.5 — with
    fraud this rare, 0.5 is rarely the right cutoff."""
    proba = model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, proba)
    f1_scores = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) != 0,
    )
    if len(thresholds) == 0:
        return 0.5
    # Several thresholds often tie for the best F1 (a plateau). Take the
    # MIDDLE of that plateau rather than its edge: more robust on unseen data.
    best = f1_scores[:-1].max()
    plateau = np.where(f1_scores[:-1] >= best - 1e-9)[0]
    return float(thresholds[plateau[len(plateau) // 2]])


def cross_validate_model(model, X, y, cv: int = 5, n_jobs: int = 1):
    """Stratified k-fold CV for a more robust performance estimate than
    a single train/test split. Returns mean +/- std for each metric."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["precision", "recall", "f1", "roc_auc"]
    scores = cross_validate(model, X, y, cv=skf, scoring=scoring, n_jobs=n_jobs)
    summary = {}
    for metric in scoring:
        vals = scores[f"test_{metric}"]
        summary[metric] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return summary


# ----------------------------------------------------------------------
# 6. EVALUATION  (unchanged)
# ----------------------------------------------------------------------
def evaluate_method(y_true, score, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, score)
    except ValueError:
        auc = np.nan
    try:
        pr_auc = average_precision_score(y_true, score)
    except ValueError:
        pr_auc = np.nan
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    anomaly_rate = float(np.asarray(pred).mean())
    return {
        "precision": precision, "recall": recall, "f1": f1, "roc_auc": auc,
        "pr_auc": pr_auc, "anomaly_rate": anomaly_rate, "confusion_matrix": cm,
    }


# ----------------------------------------------------------------------
# 7. MODEL PERSISTENCE  (NEW) — lets the GUI train once, reuse forever
# ----------------------------------------------------------------------
def save_model_bundle(path: str, model, scaler: StandardScaler, feature_cols: list,
                       threshold: float, metrics: dict | None = None, name: str | None = None):
    bundle = {
        "name": name,
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "threshold": threshold,
        "metrics": metrics or {},
    }
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: str):
    return joblib.load(path)


def predict_single_transaction(bundle: dict, input_row: dict):
    """Scores one transaction (given as a dict of {feature_name: value})
    using a saved model bundle. Missing engineered features (Hour /
    Amount_log) are derived automatically if Amount/Time are present.
    Returns (probability, is_fraud, threshold_used)."""
    row = dict(input_row)
    if "Amount" in row and "Amount_log" not in row:
        row["Amount_log"] = float(np.log1p(row["Amount"]))
    if "Time" in row and "Hour" not in row:
        row["Hour"] = int((row["Time"] // 3600) % 24)

    feature_cols = bundle["feature_cols"]
    values = [row.get(c, 0.0) for c in feature_cols]
    X = pd.DataFrame([values], columns=feature_cols)
    X_scaled = bundle["scaler"].transform(X)

    proba = bundle["model"].predict_proba(X_scaled)[0, 1]
    threshold = bundle["threshold"]
    is_fraud = proba >= threshold
    return float(proba), bool(is_fraud), float(threshold)


def predict_batch(bundle: dict, df: pd.DataFrame):
    """Scores a whole DataFrame of transactions (e.g. an uploaded CSV)
    with a saved model bundle. Hour / Amount_log are derived when Time /
    Amount exist; any feature column the file lacks is filled with 0 and
    reported back. Returns (scored_df, missing_columns) where scored_df
    is the input plus `Fraud_Probability` and `Prediction` columns."""
    work = engineer_features(df)
    feature_cols = bundle["feature_cols"]
    missing = [c for c in feature_cols if c not in work.columns]
    for c in missing:
        work[c] = 0.0
    X = work[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X_scaled = bundle["scaler"].transform(X)
    proba = bundle["model"].predict_proba(X_scaled)[:, 1]
    out = df.copy()
    out["Fraud_Probability"] = proba
    out["Prediction"] = np.where(proba >= bundle["threshold"], "FRAUD", "Legit")
    return out, missing


# ----------------------------------------------------------------------
# 8. VISUALIZATION  (originals kept, a few new plots added)
# ----------------------------------------------------------------------
def plot_boxplots(df, feature_cols, is_anomaly, out_path):
    n_cols = min(len(feature_cols), 8)
    cols = feature_cols[:n_cols]
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]
    plot_df = df[cols].copy()
    plot_df["Anomaly"] = np.where(is_anomaly, "Anomaly", "Normal")
    for ax, col in zip(axes, cols):
        sns.boxplot(data=plot_df, x="Anomaly", y=col, ax=ax, hue="Anomaly",
                    palette={"Normal": "#4C72B0", "Anomaly": "#C44E52"}, legend=False)
        ax.set_title(col, fontsize=10)
    fig.suptitle("Z-Score Method: Feature Distributions (Normal vs Anomaly)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pca_truth(X_scaled, y_true, out_path):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled.values)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(coords[y_true == 0, 0], coords[y_true == 0, 1], s=8, alpha=0.4, color="#4C72B0", label="Normal")
    ax.scatter(coords[y_true == 1, 0], coords[y_true == 1, 1], s=30, alpha=0.9, color="#C44E52", label="Fraud (true)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    ax.set_title("PCA Projection — Ground Truth Labels")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return pca, coords


def plot_pca_methods(coords, results, out_path):
    methods = list(results.keys())
    n = len(methods)
    ncols = min(n, 5)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, m in zip(axes.ravel(), methods):
        ax.axis("on")
        pred = np.asarray(results[m]["pred"]).astype(bool)
        ax.scatter(coords[~pred, 0], coords[~pred, 1], s=6, alpha=0.3, color="#4C72B0")
        ax.scatter(coords[pred, 0], coords[pred, 1], s=20, alpha=0.85, color="#C44E52")
        ax.set_title(m, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Flagged Anomalies by Method (PCA space, test set)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curves(y_true, results, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, res in results.items():
        try:
            fpr, tpr, _ = roc_curve(y_true, res["score"])
            ax.plot(fpr, tpr, label=f"{method} (AUC={res['metrics']['roc_auc']:.3f})", linewidth=2)
        except ValueError:
            continue
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Methods")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_precision_recall_curves(y_true, results, out_path):
    """NEW — for a dataset this imbalanced, PR curves are more
    informative than ROC curves (ROC-AUC can look great even for a
    weak model when negatives vastly outnumber positives)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, res in results.items():
        try:
            precision, recall, _ = precision_recall_curve(y_true, res["score"])
            ap = average_precision_score(y_true, res["score"])
            ax.plot(recall, precision, label=f"{method} (AP={ap:.3f})", linewidth=2)
        except ValueError:
            continue
    baseline = np.mean(y_true)
    ax.axhline(baseline, linestyle="--", color="gray", label=f"Random (AP={baseline:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves — All Methods")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_feature_importance(model, feature_cols, out_path, top_n: int = 15, title: str = "Random Forest"):
    """NEW — shows which features the Random Forest relies on most,
    giving investigators an explainability hook the original project
    lacked entirely."""
    if not hasattr(model, "feature_importances_"):
        return None
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(7, 6))
    importances.iloc[::-1].plot(kind="barh", ax=ax, color="#55A868")
    ax.set_title(f"{title} — Top Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_metrics_comparison(results, out_path):
    rows = []
    for method, res in results.items():
        m = res["metrics"]
        rows.append({"Method": method, "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"]})
    comp = pd.DataFrame(rows).set_index("Method")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    comp.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 by Method")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrices(results, out_path):
    methods = list(results.keys())
    n = len(methods)
    ncols = min(n, 5)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, m in zip(axes.ravel(), methods):
        ax.axis("on")
        cm = results[m]["metrics"]["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred Normal", "Pred Fraud"], yticklabels=["True Normal", "True Fraud"])
        ax.set_title(m, fontsize=10)
    fig.suptitle("Confusion Matrices by Method (test set)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dashboard(y_true, coords, results, out_path):
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)

    ax1 = fig.add_subplot(gs[0, 0])
    for method, res in results.items():
        try:
            fpr, tpr, _ = roc_curve(y_true, res["score"])
            ax1.plot(fpr, tpr, label=f"{method} ({res['metrics']['roc_auc']:.2f})", linewidth=1.8)
        except ValueError:
            continue
    ax1.plot([0, 1], [0, 1], "--", color="gray")
    ax1.set_title("ROC Curves", fontsize=11)
    ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR")
    ax1.legend(fontsize=7, loc="lower right")

    ax2 = fig.add_subplot(gs[0, 1])
    rows = [{"Method": m, "Precision": r["metrics"]["precision"], "Recall": r["metrics"]["recall"],
             "F1": r["metrics"]["f1"]} for m, r in results.items()]
    comp = pd.DataFrame(rows).set_index("Method")
    comp.plot(kind="bar", ax=ax2, color=["#4C72B0", "#DD8452", "#55A868"], legend=True)
    ax2.set_title("Precision / Recall / F1", fontsize=11)
    ax2.set_ylim(0, 1.25)
    ax2.legend(fontsize=7, ncol=3, loc="upper center")
    ax2.set_xlabel("")
    plt.setp(ax2.get_xticklabels(), rotation=40, ha="right", fontsize=7)

    ax3 = fig.add_subplot(gs[0, 2])
    auc_df = pd.DataFrame({
        "ROC-AUC": {m: r["metrics"]["roc_auc"] for m, r in results.items()},
        "PR-AUC": {m: r["metrics"]["pr_auc"] for m, r in results.items()},
    }).sort_values("PR-AUC")
    auc_df.plot(kind="barh", ax=ax3, color=["#8172B2", "#CCB974"])
    ax3.set_title("ROC-AUC / PR-AUC Ranking", fontsize=11)
    ax3.set_xlim(0, 1)
    ax3.legend(fontsize=7)

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(coords[y_true == 0, 0], coords[y_true == 0, 1], s=6, alpha=0.3, color="#4C72B0")
    ax4.scatter(coords[y_true == 1, 0], coords[y_true == 1, 1], s=20, alpha=0.9, color="#C44E52")
    ax4.set_title("Ground Truth (PCA)", fontsize=11)
    ax4.set_xticks([]); ax4.set_yticks([])

    best_method = max(results, key=lambda m: results[m]["metrics"]["f1"])
    ax5 = fig.add_subplot(gs[1, 1])
    pred = np.asarray(results[best_method]["pred"])
    ax5.scatter(coords[~pred, 0], coords[~pred, 1], s=6, alpha=0.3, color="#4C72B0")
    ax5.scatter(coords[pred, 0], coords[pred, 1], s=20, alpha=0.9, color="#C44E52")
    ax5.set_title(f"Best Method: {best_method} (PCA)", fontsize=11)
    ax5.set_xticks([]); ax5.set_yticks([])

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    table_str = comp.round(3).to_string()
    ax6.text(0, 0.9, "Summary Table", fontsize=11, fontweight="bold", va="top")
    ax6.text(0, 0.75, table_str, fontsize=8, family="monospace", va="top")

    fig.suptitle("Credit Card Fraud Detection — Method Comparison Dashboard", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_eda(df, outdir):
    """Exploratory Data Analysis charts promised in the proposal:
    class balance, Amount / Time histograms, correlation heatmap."""
    paths = {}
    has_y = "Class" in df.columns
    palette = {0: "#4C72B0", 1: "#C44E52"}

    if has_y:
        counts = df["Class"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        bars = ax.bar(["Normal", "Fraud"], [counts.get(0, 0), counts.get(1, 0)],
                      color=[palette[0], palette[1]])
        ax.set_yscale("log")
        ax.set_ylabel("Transactions (log scale)")
        rate = counts.get(1, 0) / counts.sum()
        ax.set_title(f"Class Balance — fraud = {rate:.3%}")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}",
                    ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        p = os.path.join(outdir, "eda_class_balance.png")
        fig.savefig(p, dpi=150); plt.close(fig); paths["eda_class_balance"] = p

    if "Amount" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, col, ttl in zip(axes, ["Amount", "Amount_log"], ["Amount (raw)", "log(1 + Amount)"]):
            data = df[col] if col in df.columns else np.log1p(df["Amount"])
            if has_y:
                for cls, name in [(0, "Normal"), (1, "Fraud")]:
                    ax.hist(data[df["Class"] == cls], bins=50, alpha=0.6, density=True,
                            color=palette[cls], label=name)
                ax.legend()
            else:
                ax.hist(data, bins=50, color=palette[0])
            ax.set_title(ttl); ax.set_ylabel("Density")
        fig.suptitle("Transaction Amount Distribution")
        fig.tight_layout()
        p = os.path.join(outdir, "eda_amount_hist.png")
        fig.savefig(p, dpi=150); plt.close(fig); paths["eda_amount"] = p

    if "Time" in df.columns:
        hour = df["Hour"] if "Hour" in df.columns else ((df["Time"] // 3600) % 24)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, data, ttl, bins in [(axes[0], df["Time"] / 3600.0, "Hours since first transaction", 48),
                                    (axes[1], hour, "Hour of day", 24)]:
            if has_y:
                for cls, name in [(0, "Normal"), (1, "Fraud")]:
                    ax.hist(data[df["Class"] == cls], bins=bins, alpha=0.6, density=True,
                            color=palette[cls], label=name)
                ax.legend()
            else:
                ax.hist(data, bins=bins, color=palette[0])
            ax.set_title(ttl); ax.set_ylabel("Density")
        fig.suptitle("Transaction Time Distribution")
        fig.tight_layout()
        p = os.path.join(outdir, "eda_time_hist.png")
        fig.savefig(p, dpi=150); plt.close(fig); paths["eda_time"] = p

    num = df.select_dtypes(include=[np.number])
    if num.shape[1] >= 2:
        corr = num.corr()
        fig, ax = plt.subplots(figsize=(11, 9))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                    square=True, linewidths=0.2, cbar_kws={"shrink": 0.7}, ax=ax)
        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()
        p = os.path.join(outdir, "eda_correlation.png")
        fig.savefig(p, dpi=150); plt.close(fig); paths["eda_correlation"] = p
    return paths


def plot_runtime_comparison(comp_df, out_path):
    """Training time, inference time and model size side by side
    (log scale: the methods differ by orders of magnitude)."""
    d = comp_df.set_index("Method")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, col, ttl, color in [
        (axes[0], "Train_Time_s", "Training / fitting time (s)", "#4C72B0"),
        (axes[1], "Inference_ms_per_1k", "Inference time (ms per 1,000 tx)", "#DD8452"),
        (axes[2], "Complexity_Value", "Model size (parameters or tree nodes)", "#55A868"),
    ]:
        vals = d[col].astype(float).replace(0, np.nan).dropna()
        vals.sort_values().plot(kind="barh", ax=ax, color=color)
        ax.set_xscale("log")
        ax.set_title(ttl, fontsize=11)
        ax.set_ylabel("")
    fig.suptitle("Execution Time & Model Complexity", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ----------------------------------------------------------------------
# 9. FULL PIPELINE  (used by both the CLI and the GUI)
# ----------------------------------------------------------------------
def _time_ms_per_1k(fn, X, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(X)
        best = min(best, time.perf_counter() - t0)
    return best / max(len(X), 1) * 1_000_000.0


def run_full_pipeline(csv_path: str | None = None, use_kaggle: bool = False,
                      z: float = 3.0, iqr_k: float = 1.5, mahal_pct: float = 99.5,
                      contamination: float = 0.0025, test_size: float = 0.15,
                      val_size: float = 0.15, use_smote: bool = True,
                      outdir: str = "output", progress_cb=None, run_cv: bool = True):
    """Runs the entire pipeline:

      load -> feature engineering -> EDA plots -> preprocessing
      -> 5 unsupervised anomaly detectors
      -> stratified TRAIN / VALIDATION / TEST split
      -> 5 supervised / deep-learning models (LR, RF, XGBoost, MLP, Autoencoder)
         (threshold + best model chosen on VALIDATION, scaler fit on TRAIN only)
      -> ALL 10 methods evaluated on the SAME held-out TEST rows
         (Precision, Recall, F1, ROC-AUC, PR-AUC, train time, inference
          time, model size)
      -> plots, comparison table, best-model bundle saved to disk.

    `progress_cb(str)` receives status strings so a GUI can show them."""

    def log(msg):
        print(msg)
        if progress_cb:
            progress_cb(msg)

    os.makedirs(outdir, exist_ok=True)

    log("Loading data...")
    df = load_data(csv_path, use_kaggle=use_kaggle)
    log(f"Dataset shape: {df.shape}")

    log("Engineering features (Hour, Amount_log)...")
    df = engineer_features(df)

    df, feature_cols, X_scaled, scaler_full = preprocess(df)
    has_labels = "Class" in df.columns
    y_true = df["Class"].astype(int) if has_labels else None
    if has_labels:
        log(f"True fraud rate: {y_true.mean():.4%} ({y_true.sum()} / {len(y_true)})")

    plot_paths = {}
    log("Generating EDA charts (class balance, histograms, correlation)...")
    plot_paths.update(plot_eda(df, outdir))

    # ------------------------------------------------------------------
    # 5 unsupervised anomaly detectors (fit on all rows, never see labels)
    # ------------------------------------------------------------------
    results, meta = {}, {}
    F = len(feature_cols)

    def run_unsup(name, fn, *args):
        log(f"Running {name}...")
        t0 = time.perf_counter()
        score, pred = fn(*args)
        results[name] = {"score": score, "pred": pred}
        meta[name] = {"train_time": time.perf_counter() - t0, "type": MODEL_TYPES[name]}

    run_unsup("Z-Score", method_zscore, X_scaled, z)
    run_unsup("IQR", method_iqr, df, feature_cols, iqr_k)
    run_unsup("Mahalanobis", method_mahalanobis, X_scaled, mahal_pct)
    run_unsup("Isolation Forest", method_isolation_forest, X_scaled, contamination)
    run_unsup("One-Class SVM", method_one_class_svm, X_scaled, contamination)

    meta["Z-Score"].update(complexity=(2 * F, f"{2 * F} stats (mean/std)"),
                           infer_fn=lambda a: np.abs(a).max(axis=1))
    meta["IQR"].update(complexity=(2 * F, f"{2 * F} quartiles"), infer_fn=None)
    cov = _UNSUP_MODELS.get("Mahalanobis")
    meta["Mahalanobis"].update(complexity=(F * F, f"{F * F:,} covariance entries"),
                               infer_fn=cov.mahalanobis if cov is not None else None)
    iso = _UNSUP_MODELS.get("Isolation Forest")
    if iso is not None:
        nodes = int(sum(e.tree_.node_count for e in iso.estimators_))
        meta["Isolation Forest"].update(complexity=(nodes, f"{len(iso.estimators_)} trees / {nodes:,} nodes"),
                                        infer_fn=iso.decision_function)
    svm = _UNSUP_MODELS.get("One-Class SVM")
    if svm is not None:
        n_sv = int(svm.support_vectors_.shape[0])
        meta["One-Class SVM"].update(complexity=(n_sv * F, f"{n_sv:,} support vectors"),
                                     infer_fn=svm.decision_function)

    # ------------------------------------------------------------------
    # Supervised + deep learning (train / validation / test)
    # ------------------------------------------------------------------
    model_bundle_path, cv_summary, best_name = None, None, None
    test_idx, split_info, models = None, None, {}
    can_supervise = has_labels and int(y_true.sum()) >= 10

    if has_labels and not can_supervise:
        log("Fewer than 10 fraud rows: skipping supervised models (not enough to split).")

    if can_supervise:
        log("Splitting data: stratified TRAIN / VALIDATION / TEST...")
        X_raw = df[feature_cols]
        Xtr_raw, Xva_raw, Xte_raw, y_train, y_val, y_test = split_train_val_test(
            X_raw, y_true, val_size=val_size, test_size=test_size)
        split_info = {"train": len(Xtr_raw), "val": len(Xva_raw), "test": len(Xte_raw),
                      "fraud_train": int(y_train.sum()), "fraud_val": int(y_val.sum()),
                      "fraud_test": int(y_test.sum())}
        log(f"  train={split_info['train']:,} (fraud {split_info['fraud_train']})  "
            f"val={split_info['val']:,} (fraud {split_info['fraud_val']})  "
            f"test={split_info['test']:,} (fraud {split_info['fraud_test']})")

        # scaler is fit on the TRAINING rows only -> no leakage from val/test
        sup_scaler = StandardScaler().fit(Xtr_raw)

        def scale(X):
            return pd.DataFrame(sup_scaler.transform(X), columns=feature_cols, index=X.index)

        X_train, X_val, X_test, X_all = scale(Xtr_raw), scale(Xva_raw), scale(Xte_raw), scale(X_raw)
        test_idx = X_test.index

        log(f"Training 5 supervised / deep-learning models (SMOTE={'on' if (use_smote and SMOTE_AVAILABLE) else 'off'})...")
        models, fit_times = train_supervised_models(
            X_train, y_train, use_smote=use_smote, return_times=True, progress_cb=log)

        best_key, best_model, best_thr = None, None, 0.5
        for name, model in models.items():
            thr = tune_threshold(model, X_val.values, y_val)       # threshold from VALIDATION
            val_proba = model.predict_proba(X_val.values)[:, 1]
            val_f1 = precision_recall_fscore_support(
                y_val, val_proba >= thr, average="binary", zero_division=0)[2]
            val_ap = average_precision_score(y_val, val_proba)
            full_proba = model.predict_proba(X_all.values)[:, 1]
            results[name] = {
                "score": pd.Series(full_proba, index=X_all.index),
                "pred": pd.Series(full_proba >= thr, index=X_all.index),
                "threshold": thr, "val_f1": float(val_f1), "val_ap": float(val_ap),
            }
            meta[name] = {
                "train_time": fit_times[name], "type": MODEL_TYPES[name],
                "complexity": model_complexity(model),
                "infer_fn": None,
                "infer_ms": time_inference(model, X_test.values),
            }
            log(f"  {name}: threshold={thr:.3f}  validation F1={val_f1:.3f}  PR-AUC={val_ap:.3f}")
            if best_key is None or (val_f1, val_ap) > best_key:
                best_key, best_name, best_model, best_thr = (val_f1, val_ap), name, model, thr

        log(f"Best model on VALIDATION data: {best_name}")

        if run_cv:
            log(f"Cross-validating {best_name} (5-fold, train+validation rows only)...")
            try:
                X_trval = pd.concat([X_train, X_val])
                y_trval = pd.concat([y_train, y_val])
                cv_summary = cross_validate_model(best_model, X_trval.values, y_trval.values, cv=5, n_jobs=1)
            except Exception as e:   # CV is a bonus; never kill the run for it
                log(f"  (cross-validation skipped: {e})")

        model_bundle_path = os.path.join(outdir, "fraud_model.joblib")
        # (metrics for the bundle are attached after test evaluation below)

    # ------------------------------------------------------------------
    # Evaluation: every method on the SAME held-out test rows
    # ------------------------------------------------------------------
    eval_results, comparison_df, coords = {}, None, None
    if has_labels:
        eval_idx = test_idx if test_idx is not None else df.index
        y_eval = y_true.loc[eval_idx]
        log(f"Evaluating all methods on {len(eval_idx):,} {'held-out TEST' if test_idx is not None else ''} rows...")

        X_eval_unsup = X_scaled.loc[eval_idx].values
        rows = []
        for method, res in results.items():
            sc, pr = res["score"].loc[eval_idx], res["pred"].loc[eval_idx]
            m = evaluate_method(y_eval, sc, pr)
            res["metrics"] = m
            eval_results[method] = {"score": sc, "pred": pr, "metrics": m}

            mt = meta[method]
            infer_ms = mt.get("infer_ms")
            if infer_ms is None and mt.get("infer_fn") is not None:
                infer_ms = _time_ms_per_1k(mt["infer_fn"], X_eval_unsup)
            cval, cstr = mt.get("complexity", (0, "n/a"))
            rows.append({
                "Method": method, "Type": mt["type"],
                "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                "ROC_AUC": m["roc_auc"], "PR_AUC": m["pr_auc"],
                "Train_Time_s": mt["train_time"],
                "Inference_ms_per_1k": np.nan if infer_ms is None else infer_ms,
                "Complexity": cstr, "Complexity_Value": cval,
                "Num_Flagged": int(np.asarray(pr).sum()), "Test_Rows": len(eval_idx),
                "Anomaly_Rate": m["anomaly_rate"],
            })
        comparison_df = pd.DataFrame(rows)
        comp_path = os.path.join(outdir, "comparison_table.csv")
        comparison_df.to_csv(comp_path, index=False)
        plot_paths["comparison_table"] = comp_path
        log(f"Saved comparison table -> {comp_path}")

        if model_bundle_path:
            best_metrics = {k: v for k, v in results[best_name]["metrics"].items()}
            best_metrics["evaluated_on"] = "held-out test set"
            save_model_bundle(model_bundle_path, models[best_name], sup_scaler, feature_cols,
                              results[best_name]["threshold"], metrics=best_metrics, name=best_name)
            log(f"Saved best model ({best_name}) -> {model_bundle_path}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    log("Generating plots...")
    plot_paths["boxplots"] = plot_boxplots(df, feature_cols, results["Z-Score"]["pred"],
                                           os.path.join(outdir, "boxplots.png"))
    if has_labels:
        pca, coords_all = plot_pca_truth(X_scaled, y_true.values, os.path.join(outdir, "pca_scatter_truth.png"))
        plot_paths["pca_truth"] = os.path.join(outdir, "pca_scatter_truth.png")
        pos = X_scaled.index.get_indexer(eval_idx)
        coords = coords_all[pos]
        y_ev = y_eval.values
        plot_paths["pca_methods"] = plot_pca_methods(coords, eval_results, os.path.join(outdir, "pca_scatter_methods.png"))
        plot_paths["roc"] = plot_roc_curves(y_ev, eval_results, os.path.join(outdir, "roc_curves.png"))
        plot_paths["pr_curve"] = plot_precision_recall_curves(y_ev, eval_results, os.path.join(outdir, "pr_curves.png"))
        plot_paths["metrics"] = plot_metrics_comparison(eval_results, os.path.join(outdir, "metrics_comparison.png"))
        plot_paths["confusion"] = plot_confusion_matrices(eval_results, os.path.join(outdir, "confusion_matrices.png"))
        plot_paths["dashboard"] = plot_dashboard(y_ev, coords, eval_results, os.path.join(outdir, "dashboard.png"))
        plot_paths["runtime"] = plot_runtime_comparison(comparison_df, os.path.join(outdir, "runtime_complexity.png"))
        for key, mname, fname in [("feature_importance", "Random Forest", "feature_importance.png"),
                                  ("feature_importance_xgb", "XGBoost", "feature_importance_xgboost.png")]:
            mdl = models.get(mname)
            if mdl is not None and hasattr(mdl, "feature_importances_"):
                p = plot_feature_importance(mdl, feature_cols, os.path.join(outdir, fname), title=mname)
                if p:
                    plot_paths[key] = p

    for method, res in results.items():
        flagged = df[np.asarray(res["pred"]).astype(bool)].copy()
        safe_name = (method.lower().replace(" ", "_").replace("-", "_")
                     .replace("(", "").replace(")", ""))
        flagged.to_csv(os.path.join(outdir, f"flagged_{safe_name}.csv"), index=False)

    if has_labels and test_idx is not None:
        # small held-out sample (all test frauds + 300 normal rows) used by the
        # Streamlit app / GUI as ready-made demo transactions
        te = df.loc[test_idx]
        sample = pd.concat([te[te["Class"] == 1], te[te["Class"] == 0].head(300)])
        sample.sample(frac=1, random_state=RANDOM_STATE).to_csv(
            os.path.join(outdir, "sample_transactions.csv"), index=False)

    log("Pipeline complete.")

    return {
        "df": df,
        "feature_cols": feature_cols,
        "X_scaled": X_scaled,
        "scaler": scaler_full,
        "y_true": y_true,
        "results": results,
        "eval_results": eval_results,
        "comparison_df": comparison_df,
        "split_info": split_info,
        "best_model_name": best_name,
        "plot_paths": plot_paths,
        "model_bundle_path": model_bundle_path,
        "cv_summary": cv_summary,
        "outdir": outdir,
    }
