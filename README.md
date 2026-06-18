# SBA 7(a) Loan Default Predictor — v2

An interactive **Streamlit** dashboard for analyzing and predicting SBA 7(a) small business loan defaults, built on a pre-trained XGBoost pipeline (ROC-AUC ~0.956).

## 🚀 Live Demo
> Deploy to [Streamlit Cloud](https://streamlit.io/cloud) — see *Deployment* below.

---

## 📊 Features

| Tab | What it does |
|-----|-------------|
| **Portfolio Overview** | Loan volume, approval trends, default rate over time |
| **Geographic Risk** | State-level choropleth maps — default rate by count & dollar volume |
| **ML Models** | Load pre-trained PKL **or** train XGBoost from scratch; ROC curve, confusion matrix, threshold optimizer |
| **Feature Importance** | SHAP-style bar chart from the Colab-trained booster |
| **Incremental Update** | Warm-start XGBoost on post-2020 data without retraining from scratch |

---

## 🧠 Model

The model (`sba_loan_xgboost_pipeline.pkl`) was trained in Google Colab on **SBA 7(a) FOIA data FY2010–FY2019**:

- **Algorithm:** XGBoost (`n_estimators=200, max_depth=6, lr=0.1, scale_pos_weight=11`)
- **Preprocessing:** `TargetEncoder(cv=5)` on 9 categorical features + 15 numeric passthrough
- **Held-out test performance:**
  - ROC-AUC: **0.9556**
  - Precision (Default): 0.479 · Recall (Default): 0.863 · F1: 0.616

> **Note:** The `.pkl` file is not committed (too large). Upload it via the sidebar uploader when running the app.

---

## ⚙️ sklearn Cross-Version Compatibility

The PKL was saved with **scikit-learn 1.6.1** (Colab) but runs on **1.9.x** locally.  
v2 includes a `CompatPipeline` shim that:
1. Injects `_RemainderColsList` so the PKL can load without `AttributeError`
2. Extracts the original `TargetEncoder` and `XGBClassifier` from the loaded pipeline
3. Uses `ct.feature_names_in_` for the exact 24-column passthrough order
4. Bypasses the broken `ColumnTransformer` entirely — preserving all Colab-trained encodings

---

## 🖥️ Local Setup

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/sba-loan-default-predictor-v2.git
cd sba-loan-default-predictor-v2

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

Then open **http://localhost:8501**.

Upload your SBA 7(a) FOIA CSV (FY2010–FY2019) and `sba_loan_xgboost_pipeline.pkl` via the sidebar.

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
├── app.py                      # Main Streamlit app (v2)
├── colab_training_reference.py # Original Colab training pipeline (reference only)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📦 Data Sources

- [SBA FOIA 7(a) Loan Data](https://data.sba.gov/dataset/7-a-504-foia) — public domain, U.S. Small Business Administration

---

## 🏷️ Changelog

### v2 (2026-06-18)
- ✅ PKL-first mode — load Colab model, skip retraining
- ✅ `CompatPipeline` shim for sklearn 1.6→1.9 cross-version loading
- ✅ `ct.feature_names_in_`-based passthrough ordering (fixes ROC-AUC regression)
- ✅ Memory optimizations: `float32` dtype on CSV load, lazy geographic maps, `gc.collect()`
- ✅ Incremental warm-start update tab (XGBoost native `xgb_model=` param)
- ✅ WebGL ROC curves via `go.Scattergl`

### v1
- Basic Streamlit app with full retraining on every run
