"""
streamlit_app.py — Web deployment of the Intelligent Credit Card Fraud
Detection System (the "Streamlit web app" promised in the proposal).

Run:   streamlit run streamlit_app.py

Tabs
  1. Model Comparison   - all 10 methods on the held-out test set + charts
  2. Single Transaction - score one transaction (type values or load a sample)
  3. Batch Scoring      - upload a CSV, score every row, download the result
The sidebar can train / retrain the whole pipeline (synthetic or your CSV).
"""
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fraud_engine as engine

OUTDIR = "output"
MODEL_PATH = os.path.join(OUTDIR, "fraud_model.joblib")
SAMPLE_PATH = os.path.join(OUTDIR, "sample_transactions.csv")
COMP_PATH = os.path.join(OUTDIR, "comparison_table.csv")

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="🛡️", layout="wide")


# ----------------------------------------------------------------------
# cached loaders (re-read automatically when the files change on disk)
# ----------------------------------------------------------------------
@st.cache_resource
def load_bundle(path: str, mtime: float):
    return engine.load_model_bundle(path)


@st.cache_data
def load_csv(path: str, mtime: float):
    return pd.read_csv(path)


def get_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_bundle(MODEL_PATH, os.path.getmtime(MODEL_PATH))


def get_csv(path):
    if not os.path.exists(path):
        return None
    return load_csv(path, os.path.getmtime(path))


# ----------------------------------------------------------------------
# sidebar: model status + (re)training
# ----------------------------------------------------------------------
bundle = get_bundle()
st.sidebar.title("🛡️ Fraud Detection")
if bundle is not None:
    st.sidebar.success(f"Model loaded: **{bundle.get('name') or 'best model'}**")
    st.sidebar.caption(f"Decision threshold: {bundle['threshold']:.3f}")
else:
    st.sidebar.warning("No trained model yet. Train one below.")

with st.sidebar.expander("⚙️ Train / retrain", expanded=bundle is None):
    source = st.radio("Data source", ["Synthetic demo data", "Upload creditcard.csv"])
    train_file = st.file_uploader("Training CSV", type="csv") if source.startswith("Upload") else None
    use_smote = st.checkbox("Use SMOTE", value=engine.SMOTE_AVAILABLE, disabled=not engine.SMOTE_AVAILABLE)
    run_cv = st.checkbox("Run 5-fold cross-validation", value=False)
    if st.button("▶ Run full pipeline", width="stretch"):
        csv_path = None
        if train_file is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
            tmp.write(train_file.getbuffer())
            tmp.close()
            csv_path = tmp.name
        with st.status("Training 10 methods...", expanded=True) as status:
            engine.run_full_pipeline(csv_path=csv_path, use_smote=use_smote, run_cv=run_cv,
                                     outdir=OUTDIR, progress_cb=lambda m: st.write(m))
            status.update(label="Done ✓", state="complete")
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()

st.title("Intelligent Credit Card Fraud Detection System")
st.caption("FinTech & Cybersecurity · supervised ML, deep learning and anomaly detection compared on a held-out test set")

tab_compare, tab_single, tab_batch = st.tabs(["📊 Model Comparison", "🔍 Single Transaction", "📦 Batch Scoring"])


# ----------------------------------------------------------------------
# TAB 1 — comparison
# ----------------------------------------------------------------------
with tab_compare:
    comp = get_csv(COMP_PATH)
    if comp is None:
        st.info("Train the pipeline from the sidebar to see the comparison.")
    else:
        best = comp.sort_values(["F1", "PR_AUC"], ascending=False).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best F1 (test)", f"{best['F1']:.3f}", best["Method"])
        c2.metric("Precision", f"{best['Precision']:.3f}")
        c3.metric("Recall", f"{best['Recall']:.3f}")
        c4.metric("PR-AUC", f"{best['PR_AUC']:.3f}")

        types = st.multiselect("Method type", sorted(comp["Type"].unique()), default=sorted(comp["Type"].unique()))
        view = comp[comp["Type"].isin(types)].drop(columns=["Complexity_Value", "Test_Rows", "Anomaly_Rate"])
        st.dataframe(view.round(4), width="stretch", hide_index=True)
        st.caption("All methods are scored on the same held-out test rows. For anomaly-detection methods, "
                   "train time = fitting + scoring all rows.")

        charts = {
            "Dashboard": "dashboard.png", "ROC curves": "roc_curves.png",
            "Precision–Recall curves": "pr_curves.png", "Confusion matrices": "confusion_matrices.png",
            "Execution time & complexity": "runtime_complexity.png",
            "Feature importance (Random Forest)": "feature_importance.png",
            "Feature importance (XGBoost)": "feature_importance_xgboost.png",
            "EDA — class balance": "eda_class_balance.png", "EDA — amount": "eda_amount_hist.png",
            "EDA — time": "eda_time_hist.png", "EDA — correlation": "eda_correlation.png",
            "PCA — flagged by method": "pca_scatter_methods.png",
        }
        available = {k: v for k, v in charts.items() if os.path.exists(os.path.join(OUTDIR, v))}
        if available:
            choice = st.selectbox("Chart", list(available))
            st.image(os.path.join(OUTDIR, available[choice]), width="stretch")


# ----------------------------------------------------------------------
# TAB 2 — single transaction
# ----------------------------------------------------------------------
with tab_single:
    if bundle is None:
        st.info("Train a model first (sidebar).")
    else:
        feature_cols = bundle["feature_cols"]
        raw_inputs = [c for c in feature_cols if c not in ("Hour", "Amount_log")]
        if "Time" not in raw_inputs:
            raw_inputs.append("Time")
        sample = get_csv(SAMPLE_PATH)

        def fill(kind):
            if sample is None or "Class" not in sample.columns:
                return
            rows = sample[sample["Class"] == kind]
            if len(rows):
                row = rows.sample(1).iloc[0]
                for c in raw_inputs:
                    st.session_state[f"in_{c}"] = float(row.get(c, 0.0))

        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Fill with a LEGIT example", on_click=fill, args=(0,), disabled=sample is None)
        b2.button("Fill with a FRAUD example", on_click=fill, args=(1,), disabled=sample is None)

        top = st.columns(2)
        for c, col in zip(["Amount", "Time"], top):
            col.number_input(f"{c}" + (" (seconds since first transaction)" if c == "Time" else ""),
                             key=f"in_{c}", value=st.session_state.get(f"in_{c}", 0.0), format="%.4f")
        with st.expander("PCA features V1–V28", expanded=False):
            vcols = [c for c in raw_inputs if c not in ("Amount", "Time")]
            grid = st.columns(4)
            for i, c in enumerate(vcols):
                grid[i % 4].number_input(c, key=f"in_{c}", value=st.session_state.get(f"in_{c}", 0.0), format="%.4f")

        if st.button("Check transaction", type="primary"):
            row = {c: float(st.session_state.get(f"in_{c}", 0.0)) for c in raw_inputs}
            proba, is_fraud, thr = engine.predict_single_transaction(bundle, row)
            if is_fraud:
                st.error(f"🚨 FRAUD ALERT — risk score {proba:.1%} (threshold {thr:.1%})")
            else:
                st.success(f"✅ Looks legitimate — risk score {proba:.1%} (threshold {thr:.1%})")
            st.progress(min(max(proba, 0.0), 1.0))
            if bundle.get("name") == "Autoencoder":
                st.caption("The Autoencoder's score is an anomaly score in [0, 1], not a calibrated probability.")


# ----------------------------------------------------------------------
# TAB 3 — batch scoring
# ----------------------------------------------------------------------
with tab_batch:
    if bundle is None:
        st.info("Train a model first (sidebar).")
    else:
        up = st.file_uploader("Upload a CSV of transactions (same columns as creditcard.csv)", type="csv", key="batch_up")
        use_sample = st.checkbox("…or use the built-in held-out sample", value=False, disabled=get_csv(SAMPLE_PATH) is None)
        data = pd.read_csv(up) if up is not None else (get_csv(SAMPLE_PATH) if use_sample else None)

        if data is not None:
            scored, missing = engine.predict_batch(bundle, data)
            if missing:
                st.warning(f"Columns missing from the file were filled with 0: {', '.join(missing)}")
            n_fraud = int((scored["Prediction"] == "FRAUD").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions scored", f"{len(scored):,}")
            m2.metric("Flagged as fraud", f"{n_fraud:,}")
            m3.metric("Flag rate", f"{n_fraud / max(len(scored), 1):.2%}")

            if "Class" in scored.columns and scored["Class"].nunique() > 1:
                y = scored["Class"].astype(int)
                p = (scored["Prediction"] == "FRAUD").astype(int)
                tp = int(((y == 1) & (p == 1)).sum())
                prec = tp / max(int(p.sum()), 1)
                rec = tp / max(int(y.sum()), 1)
                st.info(f"File contains true labels → Precision {prec:.3f} · Recall {rec:.3f}")

            fig, ax = plt.subplots(figsize=(8, 3))
            ax.hist(scored["Fraud_Probability"], bins=40, color="#4C72B0")
            ax.axvline(bundle["threshold"], color="#C44E52", linestyle="--", label="decision threshold")
            ax.set_yscale("log"); ax.set_xlabel("Risk score"); ax.set_ylabel("Transactions (log)")
            ax.legend()
            st.pyplot(fig)

            st.subheader("Highest-risk transactions")
            show = scored.sort_values("Fraud_Probability", ascending=False).head(25)
            st.dataframe(show, width="stretch")
            st.download_button("⬇ Download all scored transactions (CSV)",
                               scored.to_csv(index=False).encode(), "scored_transactions.csv", "text/csv")
