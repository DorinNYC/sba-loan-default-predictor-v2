# SBA 7(a) Loan Default Predictor — v2

An interactive **Streamlit** dashboard for analyzing and predicting SBA 7(a) small business loan defaults, built on a pre-trained XGBoost pipeline (ROC-AUC ~0.956) with an incremental warm-start update workflow for post-2020 data.

## 🚀 Live Demo
> Deploy to [Streamlit Cloud](https://streamlit.io/cloud) — see *Deployment* below.

---

## 📊 Features

| Tab | What it does |
|-----|-------------|
| **Portfolio Overview** | Loan volume, approval trends, default rate over time |
| **Geographic Risk** | State-level choropleth maps — default rate by count & dollar volume |
| **ML Models** | Load pre-trained PKL **or** train XGBoost from scratch; ROC curve, confusion matrix, threshold optimizer |
| **Feature Importance** | Bar chart from the Colab-trained booster (`feature_importances_`) |
| **Incremental Update** | Warm-start XGBoost on post-2020 data without retraining from scratch |

---

## 🧠 Model Performance

### v1 — Trained on FY2010–2019 (Colab)

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9556** |
| Precision (Default) | 0.479 |
| Recall (Default) | 0.863 |
| F1 (Default) | 0.616 |

- Algorithm: `XGBClassifier(n_estimators=200, max_depth=6, lr=0.1, scale_pos_weight=11)`
- Preprocessing: `TargetEncoder(cv=5)` on 9 categorical features + 15 numeric passthrough
- Default rate in training data: ~8.5%

### v2 — Warm-start updated on FY2020–Present

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9682** ↑ |
| Precision (Default) | 0.410 |
| Recall (Default) | 0.730 |
| F1 (Default) | 0.530 |

- 373,981 new rows · Default rate: **1.51%** (COVID support programs / PPP suppressed defaults)
- Added 400 warm-start rounds on top of 300 existing trees → 700 total trees
- TargetEncoder **kept frozen** — only XGBoost grows new trees to correct residuals

> **Note:** `.pkl` files are not committed (too large). Upload via sidebar uploader at runtime.

---

## ⚙️ sklearn Cross-Version Compatibility

The PKL was saved with **scikit-learn 1.6.1** (Colab) but runs on **1.9.x** locally.
v2 includes a `CompatPipeline` shim that:

1. Injects `_RemainderColsList` stub so the PKL loads without `AttributeError`
2. Extracts the **original** fitted `TargetEncoder` from `ct.transformers_[0]`
3. Uses `ct.feature_names_in_` for the **exact 24-column passthrough order** (critical — wrong order → AUC 0.62)
4. Bypasses the broken `ColumnTransformer` `FunctionTransformer(remainder=[])` entirely

---

## 🖥️ Local Setup

```bash
# 1. Clone
git clone https://github.com/DorinNYC/sba-loan-default-predictor-v2.git
cd sba-loan-default-predictor-v2

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

Open **http://localhost:8501**, then upload your CSV + PKL via the sidebar.

---

## 🔄 Incremental Warm-Start Update (CLI)

```bash
python update_model.py \
  --old-pkl  sba_loan_xgboost_pipeline.pkl \
  --new-csv  foia-7a-fy2020-present-asof-260331.csv \
  --rounds   100 \
  --out-pkl  sba_loan_pipeline_v2_updated.pkl
```

**What it does:**
1. Loads old PKL via `CompatPipeline` shim
2. Engineers features from new CSV (same 24-feature schema)
3. Transforms with the **frozen** original `TargetEncoder`
4. Warm-starts XGBoost: `fit(X_new, y_new, xgb_model=booster)` — new trees build on top of old
5. Evaluates on held-out 20% split
6. Saves updated pipeline

---

## ☁️ Streamlit Cloud Deployment

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Set **Main file path:** `app.py`
4. Deploy — the app will prompt for CSV & PKL uploads in the sidebar

> ⚠️ Streamlit Cloud has ~1 GB RAM. The app is memory-optimized (dtype downcasting, lazy geographic maps, `gc.collect()` after each major step).

---

## 📁 Repository Structure

```
sba-loan-default-predictor-v2/
├── app.py                       # Main Streamlit app (v2)
├── update_model.py              # CLI incremental warm-start updater
├── colab_training_reference.py  # Original Colab training pipeline (reference)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📦 Data Sources

- [SBA FOIA 7(a) Loan Data](https://data.sba.gov/dataset/7-a-504-foia) — public domain, U.S. Small Business Administration

---

## 🏷️ Changelog

### v2.1 (2026-06-18) — Warm-start update
- ✅ `update_model.py` — production-ready CLI incremental updater
- ✅ Warm-start on FY2020–Present (373,981 rows) → ROC-AUC **0.9682**
- ✅ 700-tree booster (300 original + 400 warm-start rounds)

### v2.0 (2026-06-18) — CompatPipeline + memory optimization
- ✅ PKL-first mode — load Colab model, skip retraining
- ✅ `CompatPipeline` shim for sklearn 1.6→1.9 cross-version loading
- ✅ `ct.feature_names_in_`-based passthrough ordering (fixes AUC 0.62 → 0.9556)
- ✅ Memory optimizations: `float32` dtype on CSV load, lazy geographic maps, `gc.collect()`
- ✅ Incremental warm-start update tab (XGBoost native `xgb_model=` param)
- ✅ WebGL ROC curves via `go.Scattergl`

### v1.0
- Basic Streamlit app with full retraining on every run
