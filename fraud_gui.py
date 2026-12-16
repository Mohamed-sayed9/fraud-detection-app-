"""
fraud_gui.py
============
Desktop GUI for the Credit Card Fraud Detection project (Tkinter).

Run with:   python fraud_gui.py

Tabs:
  1. Setup & Train   — choose a data source, set parameters, run the
                        full pipeline (threaded so the UI never freezes)
  2. Results          — sortable metrics table + a picker for every
                        generated chart (ROC, PR curve, confusion
                        matrices, feature importance, dashboard, ...)
  3. Check a Transaction — score a single transaction with the trained
                        model: type values in, load a row from the
                        loaded dataset, or grab a random test-set row
  4. Flagged Transactions — browse / export what each method flagged

This file only orchestrates the UI; all the actual data science lives
in fraud_engine.py.
"""

import os
import sys
import threading
import queue
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

import fraud_engine as engine

APP_TITLE = "Credit Card Fraud Detection — Desktop App"
DEFAULT_OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


class FraudDetectionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x760")
        self.minsize(1000, 650)

        self.pipeline_result = None   # dict returned by run_full_pipeline
        self.model_bundle = None      # loaded joblib bundle for predictions
        self.log_queue = queue.Queue()
        self.current_plot_image = None  # keep a ref so it isn't garbage collected

        self._build_style()
        self._build_layout()
        self.after(150, self._poll_log_queue)

    # ------------------------------------------------------------------
    # STYLE
    # ------------------------------------------------------------------
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", font=("Segoe UI", 10), foreground="#555555")
        style.configure("Fraud.TLabel", font=("Segoe UI", 20, "bold"), foreground="#C0392B")
        style.configure("Safe.TLabel", font=("Segoe UI", 20, "bold"), foreground="#27AE60")
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(12, 6))

    def _build_layout(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=6, pady=6)

        self.tab_setup = ttk.Frame(notebook)
        self.tab_results = ttk.Frame(notebook)
        self.tab_predict = ttk.Frame(notebook)
        self.tab_flagged = ttk.Frame(notebook)

        notebook.add(self.tab_setup, text="  1. Setup & Train  ")
        notebook.add(self.tab_results, text="  2. Results  ")
        notebook.add(self.tab_predict, text="  3. Check a Transaction  ")
        notebook.add(self.tab_flagged, text="  4. Flagged Transactions  ")

        self._build_setup_tab()
        self._build_results_tab()
        self._build_predict_tab()
        self._build_flagged_tab()

    # ==================================================================
    # TAB 1 — SETUP & TRAIN
    # ==================================================================
    def _build_setup_tab(self):
        frame = self.tab_setup
        ttk.Label(frame, text="Load Data & Train Models", style="Header.TLabel").pack(anchor="w", padx=16, pady=(14, 2))
        ttk.Label(frame, text="Run the 5 unsupervised methods plus the supervised Random Forest / "
                              "Logistic Regression models, evaluate everything, and save a reusable model.",
                  style="SubHeader.TLabel").pack(anchor="w", padx=16, pady=(0, 12))

        # --- data source ---
        src_box = ttk.LabelFrame(frame, text="Data Source")
        src_box.pack(fill="x", padx=16, pady=6)

        self.data_source = tk.StringVar(value="synthetic")
        ttk.Radiobutton(src_box, text="Use synthetic demo data (no file needed)",
                         variable=self.data_source, value="synthetic").grid(row=0, column=0, sticky="w", padx=10, pady=4, columnspan=3)
        ttk.Radiobutton(src_box, text="Load a CSV file:", variable=self.data_source,
                         value="csv").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.csv_path_var = tk.StringVar()
        ttk.Entry(src_box, textvariable=self.csv_path_var, width=60).grid(row=1, column=1, sticky="we", padx=4)
        ttk.Button(src_box, text="Browse...", command=self._browse_csv).grid(row=1, column=2, padx=6)
        ttk.Radiobutton(src_box, text="Download real Kaggle dataset (mlg-ulb/creditcardfraud)",
                         variable=self.data_source, value="kaggle").grid(row=2, column=0, sticky="w", padx=10, pady=4, columnspan=3)
        src_box.columnconfigure(1, weight=1)

        # --- parameters ---
        params_box = ttk.LabelFrame(frame, text="Parameters")
        params_box.pack(fill="x", padx=16, pady=6)

        ttk.Label(params_box, text="Test split fraction:").grid(row=0, column=0, sticky="w", padx=10, pady=6)
        self.test_size_var = tk.DoubleVar(value=0.15)
        ttk.Spinbox(params_box, from_=0.1, to=0.4, increment=0.05, textvariable=self.test_size_var, width=8).grid(row=0, column=1, sticky="w")

        ttk.Label(params_box, text="Validation split fraction:").grid(row=1, column=0, sticky="w", padx=10, pady=6)
        self.val_size_var = tk.DoubleVar(value=0.15)
        ttk.Spinbox(params_box, from_=0.1, to=0.3, increment=0.05, textvariable=self.val_size_var, width=8).grid(row=1, column=1, sticky="w")

        ttk.Label(params_box, text="Contamination (unsupervised methods):").grid(row=0, column=2, sticky="w", padx=10, pady=6)
        self.contamination_var = tk.DoubleVar(value=0.0025)
        ttk.Spinbox(params_box, from_=0.0005, to=0.05, increment=0.0005, textvariable=self.contamination_var, width=8, format="%.4f").grid(row=0, column=3, sticky="w")

        self.smote_var = tk.BooleanVar(value=engine.SMOTE_AVAILABLE)
        smote_check = ttk.Checkbutton(params_box, text="Use SMOTE oversampling for training the supervised models",
                                       variable=self.smote_var)
        smote_check.grid(row=2, column=0, columnspan=3, sticky="w", padx=10, pady=6)
        if not engine.SMOTE_AVAILABLE:
            smote_check.state(["disabled"])
            ttk.Label(params_box, text="(imbalanced-learn not installed — using class_weight='balanced' only)",
                      style="SubHeader.TLabel").grid(row=3, column=0, columnspan=3, sticky="w", padx=10)

        # --- run controls ---
        run_box = ttk.Frame(frame)
        run_box.pack(fill="x", padx=16, pady=10)
        self.run_button = ttk.Button(run_box, text="▶ Run Full Analysis", command=self._on_run_clicked)
        self.run_button.pack(side="left")
        self.progress = ttk.Progressbar(run_box, mode="indeterminate", length=250)
        self.progress.pack(side="left", padx=12)
        self.status_label = ttk.Label(run_box, text="Idle.", style="SubHeader.TLabel")
        self.status_label.pack(side="left", padx=8)

        # --- log console ---
        log_box = ttk.LabelFrame(frame, text="Log")
        log_box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.log_text = tk.Text(log_box, height=14, bg="#111318", fg="#D8E0F0", font=("Consolas", 9))
        self.log_text.pack(fill="both", expand=True, padx=6, pady=6)
        self.log_text.configure(state="disabled")

    def _browse_csv(self):
        path = filedialog.askopenfilename(title="Select creditcard.csv", filetypes=[("CSV files", "*.csv")])
        if path:
            self.csv_path_var.set(path)
            self.data_source.set("csv")

    def _log(self, msg):
        self.log_queue.put(msg)

    def _poll_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(150, self._poll_log_queue)

    def _on_run_clicked(self):
        # IMPORTANT: read all Tk variables here, on the main thread. Tk
        # variables are not thread-safe to access from a background
        # thread, so the worker thread only ever sees plain Python
        # values captured up front.
        source = self.data_source.get()
        csv_path = self.csv_path_var.get().strip() if source == "csv" else None
        use_kaggle = source == "kaggle"
        contamination = float(self.contamination_var.get())
        test_size = float(self.test_size_var.get())
        val_size = float(self.val_size_var.get())
        use_smote = bool(self.smote_var.get())

        self.run_button.state(["disabled"])
        self.progress.start(12)
        self.status_label.configure(text="Running...")
        thread = threading.Thread(
            target=self._run_pipeline_thread,
            args=(csv_path, use_kaggle, contamination, test_size, val_size, use_smote),
            daemon=True,
        )
        thread.start()

    def _run_pipeline_thread(self, csv_path, use_kaggle, contamination, test_size, val_size, use_smote):
        try:
            result = engine.run_full_pipeline(
                csv_path=csv_path if csv_path else None,
                use_kaggle=use_kaggle,
                contamination=contamination,
                test_size=test_size,
                val_size=val_size,
                use_smote=use_smote,
                outdir=DEFAULT_OUTDIR,
                progress_cb=self._log,
            )
            self.pipeline_result = result
            if result.get("model_bundle_path") and os.path.exists(result["model_bundle_path"]):
                self.model_bundle = engine.load_model_bundle(result["model_bundle_path"])

            self.after(0, self._on_pipeline_done, None)
        except Exception as e:
            self.after(0, self._on_pipeline_done, e)

    def _on_pipeline_done(self, error):
        self.progress.stop()
        self.run_button.state(["!disabled"])
        if error:
            self.status_label.configure(text="Failed.")
            messagebox.showerror("Pipeline error", str(error))
            return
        self.status_label.configure(text="Done ✓")
        self._populate_results_table()
        self._populate_plot_picker()
        self._populate_flagged_picker()
        self._populate_predict_feature_fields()
        messagebox.showinfo("Analysis complete", "Training and evaluation finished.\nSee the Results tab.")

    # ==================================================================
    # TAB 2 — RESULTS
    # ==================================================================
    def _build_results_tab(self):
        frame = self.tab_results
        ttk.Label(frame, text="Method Comparison", style="Header.TLabel").pack(anchor="w", padx=16, pady=(14, 2))
        ttk.Label(frame, text="All 10 methods scored on the SAME held-out test rows. Supervised / deep-learning "
                              "models were trained on the train split, tuned on the validation split.",
                  style="SubHeader.TLabel").pack(anchor="w", padx=16, pady=(0, 10))

        columns = ("method", "type", "precision", "recall", "f1", "auc", "prauc",
                   "train", "infer", "size", "flagged")
        self.results_tree = ttk.Treeview(frame, columns=columns, show="headings", height=11)
        headers = {"method": "Method", "type": "Type", "precision": "Precision", "recall": "Recall",
                   "f1": "F1", "auc": "ROC-AUC", "prauc": "PR-AUC", "train": "Train (s)",
                   "infer": "Infer (ms/1k)", "size": "Model size", "flagged": "# Flagged (test)"}
        widths = {"method": 150, "type": 120, "precision": 70, "recall": 65, "f1": 60, "auc": 70,
                  "prauc": 70, "train": 70, "infer": 90, "size": 180, "flagged": 100}
        for c in columns:
            self.results_tree.heading(c, text=headers[c])
            self.results_tree.column(c, width=widths[c], anchor="center")
        self.results_tree.column("method", anchor="w")
        self.results_tree.column("size", anchor="w")
        self.results_tree.pack(fill="x", padx=16, pady=6)

        # plot viewer
        viewer_box = ttk.LabelFrame(frame, text="Charts")
        viewer_box.pack(fill="both", expand=True, padx=16, pady=10)

        picker_row = ttk.Frame(viewer_box)
        picker_row.pack(fill="x", padx=8, pady=6)
        ttk.Label(picker_row, text="Chart:").pack(side="left")
        self.plot_picker = ttk.Combobox(picker_row, state="readonly", width=40)
        self.plot_picker.pack(side="left", padx=8)
        self.plot_picker.bind("<<ComboboxSelected>>", lambda e: self._show_selected_plot())
        ttk.Button(picker_row, text="Open output folder", command=self._open_output_folder).pack(side="right")

        self.plot_canvas_label = ttk.Label(viewer_box)
        self.plot_canvas_label.pack(fill="both", expand=True, padx=8, pady=8)

    def _populate_results_table(self):
        for row in self.results_tree.get_children():
            self.results_tree.delete(row)
        comp = self.pipeline_result.get("comparison_df")
        if comp is None:
            return
        for _, r in comp.iterrows():
            infer = "—" if pd.isna(r["Inference_ms_per_1k"]) else f"{r['Inference_ms_per_1k']:.2f}"
            self.results_tree.insert("", "end", values=(
                r["Method"], r["Type"], f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
                f"{r['F1']:.3f}", f"{r['ROC_AUC']:.3f}", f"{r['PR_AUC']:.3f}",
                f"{r['Train_Time_s']:.2f}", infer, r["Complexity"], int(r["Num_Flagged"]),
            ))

    def _populate_plot_picker(self):
        plot_paths = self.pipeline_result.get("plot_paths", {})
        nice_names = {
            "dashboard": "Dashboard (summary)",
            "roc": "ROC Curves",
            "pr_curve": "Precision-Recall Curves",
            "metrics": "Precision/Recall/F1 Bar Chart",
            "confusion": "Confusion Matrices",
            "pca_truth": "PCA — Ground Truth",
            "pca_methods": "PCA — Flagged by Method",
            "boxplots": "Feature Boxplots (Normal vs Anomaly)",
            "feature_importance": "Random Forest Feature Importance",
            "feature_importance_xgb": "XGBoost Feature Importance",
            "runtime": "Execution Time & Model Complexity",
            "eda_class_balance": "EDA — Class Balance",
            "eda_amount": "EDA — Amount Histograms",
            "eda_time": "EDA — Time / Hour Histograms",
            "eda_correlation": "EDA — Correlation Heatmap",
        }
        self.plot_lookup = {}
        options = []
        for key, path in plot_paths.items():
            if key == "comparison_table" or not isinstance(path, str) or not path.endswith(".png"):
                continue
            label = nice_names.get(key, key)
            options.append(label)
            self.plot_lookup[label] = path
        self.plot_picker["values"] = options
        if options:
            default = "Dashboard (summary)" if "Dashboard (summary)" in options else options[0]
            self.plot_picker.set(default)
            self._show_selected_plot()

    def _show_selected_plot(self):
        label = self.plot_picker.get()
        path = self.plot_lookup.get(label)
        if not path or not os.path.exists(path):
            return
        img = Image.open(path)
        max_w, max_h = 1080, 560
        ratio = min(max_w / img.width, max_h / img.height, 1.0)
        img = img.resize((int(img.width * ratio), int(img.height * ratio)))
        self.current_plot_image = ImageTk.PhotoImage(img)
        self.plot_canvas_label.configure(image=self.current_plot_image)

    def _open_output_folder(self):
        outdir = self.pipeline_result["outdir"] if self.pipeline_result else DEFAULT_OUTDIR
        try:
            if sys.platform.startswith("win"):
                os.startfile(outdir)
            elif sys.platform == "darwin":
                os.system(f'open "{outdir}"')
            else:
                os.system(f'xdg-open "{outdir}"')
        except Exception:
            messagebox.showinfo("Output folder", outdir)

    # ==================================================================
    # TAB 3 — CHECK A TRANSACTION
    # ==================================================================
    def _build_predict_tab(self):
        frame = self.tab_predict
        ttk.Label(frame, text="Check a Single Transaction", style="Header.TLabel").pack(anchor="w", padx=16, pady=(14, 2))
        ttk.Label(frame, text="Uses the trained supervised model (Random Forest or Logistic Regression, "
                              "whichever scored higher). Fill in values manually, or auto-fill from the "
                              "loaded dataset for a quick demo.",
                  style="SubHeader.TLabel").pack(anchor="w", padx=16, pady=(0, 10))

        controls = ttk.Frame(frame)
        controls.pack(fill="x", padx=16, pady=6)
        ttk.Button(controls, text="Fill with a random NORMAL example", command=lambda: self._autofill(fraud=False)).pack(side="left", padx=4)
        ttk.Button(controls, text="Fill with a random FRAUD example", command=lambda: self._autofill(fraud=True)).pack(side="left", padx=4)
        ttk.Button(controls, text="Clear fields", command=self._clear_fields).pack(side="left", padx=4)

        # scrollable form for the feature entries
        form_container = ttk.LabelFrame(frame, text="Transaction Features")
        form_container.pack(fill="both", expand=True, padx=16, pady=8)

        canvas = tk.Canvas(form_container, borderwidth=0, highlightthickness=0, height=340)
        scrollbar = ttk.Scrollbar(form_container, orient="vertical", command=canvas.yview)
        self.form_inner = ttk.Frame(canvas)
        self.form_inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.form_inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        scrollbar.pack(side="right", fill="y")

        self.feature_entries = {}  # name -> tk.StringVar
        self._render_predict_placeholder()

        # result area
        result_box = ttk.Frame(frame)
        result_box.pack(fill="x", padx=16, pady=10)
        ttk.Button(result_box, text="🔍 Check Transaction", command=self._on_predict_clicked).pack(side="left")
        self.predict_verdict_label = ttk.Label(result_box, text="", style="Safe.TLabel")
        self.predict_verdict_label.pack(side="left", padx=20)
        self.predict_detail_label = ttk.Label(result_box, text="", style="SubHeader.TLabel")
        self.predict_detail_label.pack(side="left", padx=8)

    def _render_predict_placeholder(self):
        for w in self.form_inner.winfo_children():
            w.destroy()
        ttk.Label(self.form_inner, text="Run the analysis on the Setup & Train tab first — the feature "
                                         "list depends on the loaded dataset.",
                  style="SubHeader.TLabel").pack(anchor="w", padx=8, pady=8)

    def _populate_predict_feature_fields(self):
        for w in self.form_inner.winfo_children():
            w.destroy()
        self.feature_entries = {}

        raw_cols = ["Amount", "Time"] + [c for c in self.pipeline_result["feature_cols"]
                                          if c not in ("Amount_log", "Hour")]
        # dedupe preserving order
        seen = set()
        ordered = []
        for c in raw_cols:
            if c not in seen:
                ordered.append(c)
                seen.add(c)

        n_cols_per_row = 4
        for i, col in enumerate(ordered):
            r, c = divmod(i, n_cols_per_row)
            ttk.Label(self.form_inner, text=col + ":").grid(row=r, column=c * 2, sticky="e", padx=6, pady=3)
            var = tk.StringVar(value="0.0")
            ttk.Entry(self.form_inner, textvariable=var, width=12).grid(row=r, column=c * 2 + 1, sticky="w", padx=4, pady=3)
            self.feature_entries[col] = var

    def _autofill(self, fraud: bool):
        if self.pipeline_result is None:
            messagebox.showwarning("No data", "Run the analysis first (Setup & Train tab).")
            return
        df = self.pipeline_result["df"]
        if "Class" not in df.columns:
            messagebox.showwarning("No labels", "Loaded dataset has no ground-truth labels to sample from.")
            return
        subset = df[df["Class"] == (1 if fraud else 0)]
        if subset.empty:
            messagebox.showwarning("No examples", "No examples of that class found.")
            return
        row = subset.sample(1, random_state=random.randint(0, 100000)).iloc[0]
        for col, var in self.feature_entries.items():
            if col in row.index:
                var.set(f"{row[col]:.4f}")

    def _clear_fields(self):
        for var in self.feature_entries.values():
            var.set("0.0")

    def _on_predict_clicked(self):
        if self.model_bundle is None:
            messagebox.showwarning("No model", "Run the analysis first (Setup & Train tab) to train a model.")
            return
        try:
            input_row = {col: float(var.get()) for col, var in self.feature_entries.items()}
        except ValueError:
            messagebox.showerror("Invalid input", "All fields must be numeric.")
            return

        proba, is_fraud, threshold = engine.predict_single_transaction(self.model_bundle, input_row)
        if is_fraud:
            self.predict_verdict_label.configure(text="⚠ FRAUD ALERT", style="Fraud.TLabel")
        else:
            self.predict_verdict_label.configure(text="✓ Looks legitimate", style="Safe.TLabel")
        self.predict_detail_label.configure(
            text=f"Fraud probability: {proba:.2%}   (decision threshold: {threshold:.2%})"
        )

    # ==================================================================
    # TAB 4 — FLAGGED TRANSACTIONS
    # ==================================================================
    def _build_flagged_tab(self):
        frame = self.tab_flagged
        ttk.Label(frame, text="Flagged Transactions", style="Header.TLabel").pack(anchor="w", padx=16, pady=(14, 2))
        ttk.Label(frame, text="Browse what each method flagged as anomalous / fraudulent, and export to CSV.",
                  style="SubHeader.TLabel").pack(anchor="w", padx=16, pady=(0, 10))

        controls = ttk.Frame(frame)
        controls.pack(fill="x", padx=16, pady=6)
        ttk.Label(controls, text="Method:").pack(side="left")
        self.flagged_picker = ttk.Combobox(controls, state="readonly", width=30)
        self.flagged_picker.pack(side="left", padx=8)
        self.flagged_picker.bind("<<ComboboxSelected>>", lambda e: self._show_flagged_table())
        ttk.Button(controls, text="Export shown rows to CSV...", command=self._export_flagged).pack(side="left", padx=10)

        table_box = ttk.Frame(frame)
        table_box.pack(fill="both", expand=True, padx=16, pady=8)
        self.flagged_tree = ttk.Treeview(table_box, show="headings")
        vsb = ttk.Scrollbar(table_box, orient="vertical", command=self.flagged_tree.yview)
        hsb = ttk.Scrollbar(table_box, orient="horizontal", command=self.flagged_tree.xview)
        self.flagged_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.flagged_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        table_box.rowconfigure(0, weight=1)
        table_box.columnconfigure(0, weight=1)

    def _populate_flagged_picker(self):
        methods = list(self.pipeline_result["results"].keys())
        self.flagged_picker["values"] = methods
        if methods:
            self.flagged_picker.set(methods[0])
            self._show_flagged_table()

    def _show_flagged_table(self):
        method = self.flagged_picker.get()
        if not method:
            return
        df = self.pipeline_result["df"]
        pred = np.asarray(self.pipeline_result["results"][method]["pred"])
        flagged = df[pred].copy()
        self._flagged_current_df = flagged

        display_cols = [c for c in ["Time", "Hour", "Amount", "Amount_log", "Class"] if c in flagged.columns]
        display_cols += [c for c in flagged.columns if c not in display_cols][:6]
        display_cols = display_cols[:10]

        self.flagged_tree.delete(*self.flagged_tree.get_children())
        self.flagged_tree["columns"] = display_cols
        for c in display_cols:
            self.flagged_tree.heading(c, text=c)
            self.flagged_tree.column(c, width=100, anchor="center")

        for _, row in flagged.head(500).iterrows():
            values = [f"{row[c]:.3f}" if isinstance(row[c], (float, np.floating)) else row[c] for c in display_cols]
            self.flagged_tree.insert("", "end", values=values)

    def _export_flagged(self):
        if not hasattr(self, "_flagged_current_df") or self._flagged_current_df is None:
            messagebox.showwarning("Nothing to export", "Select a method first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if path:
            self._flagged_current_df.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved -> {path}")


def main():
    app = FraudDetectionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
