# -*- coding: utf-8 -*-
"""
SBA 7(a) Loan Default Predictor — Streamlit App
Memory-optimized: pre-trained PKL-first · dtype downcasting · gc.collect()
"""

import gc
import io
import joblib
import traceback
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from xgboost import XGBClassifier

# ─────────────────────────────────────────────────────────────────────────────
# sklearn version compatibility shim
# PKL saved with sklearn 1.6.x uses _RemainderColsList internally.
# sklearn 1.7+ renamed/removed it. Inject a stub so joblib.load() succeeds.
# ─────────────────────────────────────────────────────────────────────────────
import sklearn.compose._column_transformer as _sct

if not hasattr(_sct, "_RemainderColsList"):
    class _RemainderColsList(list):
        """Compatibility stub for PKL files saved with sklearn ≤ 1.6.x."""
        def __init__(self, items=None, future_dtype=None):
            super().__init__(items or [])

    _sct._RemainderColsList = _RemainderColsList
    # Also expose on the public compose namespace (some pickle paths use it)
    import sklearn.compose as _sc
    _sc._RemainderColsList = _RemainderColsList

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SBA 7(a) Loan Default Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #eef2ff, #f5f3ff, #ede9fe);
        color: #1e1b4b;
    }

    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.75);
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(124,58,237,0.15);
    }

    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.85);
        border: 1px solid rgba(124,58,237,0.18);
        border-radius: 12px;
        padding: 16px;
        backdrop-filter: blur(8px);
        box-shadow: 0 2px 12px rgba(124,58,237,0.07);
    }

    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #6d28d9;
        border-left: 4px solid #7c3aed;
        padding-left: 12px;
        margin: 28px 0 16px 0;
    }

    .hero-banner {
        background: linear-gradient(90deg, rgba(124,58,237,0.12), rgba(59,130,246,0.12));
        border: 1px solid rgba(124,58,237,0.3);
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 28px;
        text-align: center;
    }
    .hero-banner h1 { font-size: 2.4rem; font-weight: 700; color: #3b0764; margin: 0; }
    .hero-banner p  { font-size: 1.05rem; color: #6d28d9; margin: 8px 0 0; }

    .memory-badge {
        display: inline-block;
        background: linear-gradient(90deg, #059669, #10b981);
        color: white;
        font-weight: 700;
        font-size: 0.72rem;
        padding: 2px 10px;
        border-radius: 20px;
        margin-left: 8px;
        vertical-align: middle;
    }

    .pkl-loaded-banner {
        background: linear-gradient(90deg, rgba(5,150,105,0.12), rgba(16,185,129,0.08));
        border: 1px solid rgba(5,150,105,0.35);
        border-radius: 12px;
        padding: 14px 20px;
        margin-bottom: 16px;
        font-weight: 600;
        color: #065f46;
    }

    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.7);
        border: 2px dashed rgba(124,58,237,0.4);
        border-radius: 12px;
        padding: 8px;
    }

    .stButton > button {
        background: linear-gradient(90deg, #7c3aed, #3b82f6);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 10px 28px;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.6);
        border-radius: 10px;
        gap: 4px;
        padding: 4px;
        border: 1px solid rgba(124,58,237,0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #6d28d9;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #7c3aed, #3b82f6) !important;
        color: white !important;
    }

    [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
    hr { border-color: rgba(124,58,237,0.15); }
    .stAlert { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Hero Banner
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <h1>🏦 SBA 7(a) Loan Default Predictor</h1>
        <p>Pre-trained XGBoost pipeline · Portfolio Risk Analytics · Memory-Optimized</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
PIF_STATUSES        = ["P I F", "CLSLN"]
DEFAULT_STATUSES    = ["CHGOFF", "LIQUID", "PURCH(NOT C/O)"]
NON_PERFORMING      = ["DELINQ", "PSTDUE", "DEFERD"]
OUTSTANDING_STATUSES= ["CURR", "COMMIT", "SOLDNC"]

NAICS_MAP = {
    "11": "Agriculture, Forestry, Fishing & Hunting",
    "21": "Mining, Quarrying, Oil & Gas Extraction",
    "22": "Utilities",
    "23": "Construction",
    "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing",
    "42": "Wholesale Trade",
    "44": "Retail Trade",  "45": "Retail Trade",
    "48": "Transportation & Warehousing", "49": "Transportation & Warehousing",
    "51": "Information",
    "52": "Finance & Insurance",
    "53": "Real Estate, Rental & Leasing",
    "54": "Professional, Scientific & Technical Services",
    "55": "Management of Companies & Enterprises",
    "56": "Admin, Support & Waste Management",
    "61": "Educational Services",
    "62": "Health Care & Social Assistance",
    "71": "Arts, Entertainment & Recreation",
    "72": "Accommodation & Food Services",
    "81": "Other Services (except Public Admin)",
    "92": "Public Administration",
}

NUMERIC_FEATURES    = [
    "grossapproval", "sbaguaranteedapproval", "initialinterestrate",
    "terminmonths", "loan_age_days", "disbursement_delay_days",
    "jobssupported", "sba_guarantee_pct", "capital_per_job",
    "approvalfy", "approval_month",
]
CATEGORICAL_FEATURES = [
    "naics_sector", "projectstate", "projectcounty", "processingmethod",
    "subprogram", "fixedorvariableinterestind", "businesstype",
    "businessage", "soldsecmrktind",
]
PASSTHROUGH_FEATURES = ["collateralind", "revolverstatus", "is_out_of_state_lender", "is_franchise"]

# Columns to drop immediately on load — text / redundant / leakage
EARLY_DROP_COLS = [
    "borrname", "borrstreet", "borrcity", "borrzip",
    "bankname",  "bankstreet",  "bankcity",  "bankzip",
    "bankfdicnumber", "bankncuanumber",
    "naicsdescription", "franchisename",
    "program", "locationid", "sbadistrictoffice", "congressionaldistrict",
]

# Columns only needed for the ML feature matrix (dropped in EDA path)
ML_DROP_COLS = [
    "asofdate", "approvaldate", "firstdisbursementdate",
    "loanstatus", "paidinfulldate", "chargeoffdate", "grosschargeoffamount",
    "borrstate",
    "bankstate",
    "naicscode", "franchisecode",
    "portfolio_category",
]

# dtype spec — avoids pandas allocating object for numeric columns
CSV_DTYPE_SPEC = {
    "grossapproval":          "float32",
    "sbaguaranteedapproval":  "float32",
    "grosschargeoffamount":   "float32",
    "initialinterestrate":    "float32",
    "terminmonths":           "float32",
    "jobssupported":          "float32",
    "approvalfy":             "int16",
    "collateralind":          "int8",
    "revolverstatus":         "int8",
}

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Navigation & File Upload
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 Data Source")
    uploaded_file = st.file_uploader(
        "Upload SBA 7(a) CSV file",
        type=["csv"],
        help="Upload the FOIA 7(a) dataset (e.g. foia-7a-fy2010-fy2019-asof-260331.csv)",
    )

    st.markdown("---")
    st.markdown("### 🤖 Pre-trained Model")
    uploaded_pkl = st.file_uploader(
        "Load pre-trained pipeline (.pkl)",
        type=["pkl"],
        key="main_pkl_uploader",
        help="Upload sba_loan_xgboost_pipeline.pkl saved from Colab. Skips re-training — saves ~800 MB RAM.",
    )
    if uploaded_pkl is not None:
        st.markdown(
            "<div style='color:#065f46; font-size:0.82rem; font-weight:600;'>"
            "✅ PKL loaded — re-training disabled</div>",
            unsafe_allow_html=True,
        )

    if uploaded_pkl is None:
        st.markdown("---")
        st.markdown("### ⚙️ Training Options")
        st.caption("_(Only used when no pre-trained PKL is uploaded)_")
        run_xgb   = st.checkbox("Train XGBoost (base)", value=True)
        run_tuned = st.checkbox("Train Tuned XGBoost", value=False)
        st.caption("⚠️ Tuned XGBoost runs RandomizedSearchCV — may take several minutes.")
    else:
        run_xgb   = False
        run_tuned = False

    st.markdown("---")
    st.markdown(
        "<small style='color:#9ca3af'>SBA FY2010–FY2019 · XGBoost · Memory-Optimized</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Cached Data Functions — memory-optimized
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False, max_entries=1)
def load_and_clean(file_bytes: bytes) -> pd.DataFrame:
    """
    Load CSV with dtype pre-specification, drop text columns immediately,
    deduplicate, filter cancelled loans, parse dates.
    Memory: ~40% smaller than a plain pd.read_csv.
    """
    df = pd.read_csv(
        io.BytesIO(file_bytes),
        low_memory=False,
        dtype={k: v for k, v in CSV_DTYPE_SPEC.items()},
    )

    # ── Drop high-cardinality text columns immediately (saves ~40% RAM) ───────
    drop_now = [c for c in EARLY_DROP_COLS if c in df.columns]
    df.drop(columns=drop_now, inplace=True)

    # ── Deduplication ─────────────────────────────────────────────────────────
    df.drop_duplicates(inplace=True)
    core = ["borrstate", "bankstate", "approvaldate", "grossapproval"]
    core_avail = [c for c in core if c in df.columns]
    if core_avail:
        df.sort_values("asofdate", inplace=True)
        df.drop_duplicates(subset=core_avail, keep="last", inplace=True)

    # ── Filter cancelled loans ─────────────────────────────────────────────────
    df = df[df["loanstatus"] != "CANCLD"].copy()

    # ── Parse dates ───────────────────────────────────────────────────────────
    for col in ["asofdate", "approvaldate", "firstdisbursementdate", "paidinfulldate", "chargeoffdate"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ── Downcast remaining object-numeric columns ──────────────────────────────
    for col in ["terminmonths", "jobssupported"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    return df


@st.cache_data(show_spinner=False, max_entries=1)
def build_portfolio_summary(_df: pd.DataFrame):
    """Aggregate portfolio-level metrics from only 2 columns."""
    cols = ["loanstatus", "grossapproval"]
    sub  = _df[cols]  # no .copy() — read-only ops only

    is_pif = sub["loanstatus"].isin(PIF_STATUSES)
    is_def = sub["loanstatus"].isin(DEFAULT_STATUSES)
    is_out = sub["loanstatus"].isin(OUTSTANDING_STATUSES)
    is_np  = sub["loanstatus"].isin(NON_PERFORMING)

    totals = {
        "Paid in Full":   (sub.loc[is_pif, "grossapproval"].sum(), is_pif.sum()),
        "Default":        (sub.loc[is_def, "grossapproval"].sum(), is_def.sum()),
        "Non Performing": (sub.loc[is_np,  "grossapproval"].sum(), is_np.sum()),
        "Outstanding":    (sub.loc[is_out, "grossapproval"].sum(), is_out.sum()),
    }
    overall = sub["grossapproval"].sum()

    rows = []
    for name, (amt, cnt) in totals.items():
        rows.append({"Category": name, "Loan Count": cnt,
                     "Total Amount ($)": amt, "% of Portfolio": amt / overall * 100})
    rows.append({"Category": "Total", "Loan Count": len(sub),
                 "Total Amount ($)": overall, "% of Portfolio": 100.0})

    summary = pd.DataFrame(rows).set_index("Category")
    return summary, totals, overall


@st.cache_data(show_spinner=False, max_entries=1)
def build_sector_summary(_df: pd.DataFrame):
    """
    Compute sector default rates.
    Uses only 3 columns — no full DataFrame copy.
    """
    sub = _df[["loanstatus", "naicscode", "grossapproval"]].copy()

    sub["is_default"] = np.nan
    sub.loc[sub["loanstatus"].isin(DEFAULT_STATUSES + NON_PERFORMING), "is_default"] = 1
    sub.loc[sub["loanstatus"].isin(PIF_STATUSES + OUTSTANDING_STATUSES), "is_default"] = 0

    sub["naics_sector"] = (
        sub["naicscode"].fillna(0).astype(int).astype(str).str[:2].replace("0", "Unknown")
    )
    sub["Sector_Description"] = sub["naics_sector"].map(NAICS_MAP)
    sub = sub.dropna(subset=["Sector_Description"])

    sector_totals   = sub.groupby("Sector_Description")["grossapproval"].sum().reset_index(name="Total_Volume_USD")
    sector_defaults = sub[sub["is_default"] == 1].groupby("Sector_Description")["grossapproval"].sum().reset_index(name="Default_Volume_USD")
    sector_df = pd.merge(sector_totals, sector_defaults, on="Sector_Description", how="left").fillna(0)
    sector_df["Default_Rate_Dollar_%"] = (sector_df["Default_Volume_USD"] / sector_df["Total_Volume_USD"]) * 100
    sector_df = sector_df.sort_values("Default_Rate_Dollar_%", ascending=True).reset_index(drop=True)

    del sub
    gc.collect()
    return sector_df


@st.cache_data(show_spinner=False, max_entries=1)
def build_state_summary(_df: pd.DataFrame):
    """State-level pivot — uses only 3 columns."""
    sub = _df[["loanstatus", "projectstate", "grossapproval"]].copy()

    def _cat(s):
        if s in PIF_STATUSES:         return "Paid in Full"
        if s in DEFAULT_STATUSES:     return "Default"
        if s in NON_PERFORMING:       return "Non Performing"
        if s in OUTSTANDING_STATUSES: return "Outstanding"
        return "Unknown"

    sub["portfolio_category"] = sub["loanstatus"].apply(_cat)

    pivot = sub.groupby(["projectstate", "portfolio_category"]).agg(
        Loan_Count=("grossapproval", "count"),
        Total_Amount_USD=("grossapproval", "sum"),
    ).unstack(fill_value=0)
    pivot.columns = [f"{c[1]}_{c[0]}" for c in pivot.columns]

    state_cnt = sub.groupby("projectstate")["grossapproval"].count()
    state_amt = sub.groupby("projectstate")["grossapproval"].sum()

    for cat in ["Paid in Full", "Default", "Non Performing", "Outstanding"]:
        pivot[f"{cat}_Count_%"]  = (pivot.get(f"{cat}_Loan_Count",    0) / state_cnt) * 100
        pivot[f"{cat}_Dollar_%"] = (pivot.get(f"{cat}_Total_Amount_USD", 0) / state_amt) * 100

    pivot["Total_State_Loans"]      = state_cnt
    pivot["Total_State_Amount_USD"] = state_amt

    del sub
    gc.collect()
    return pivot.sort_values("Default_Dollar_%", ascending=False).reset_index()


@st.cache_data(show_spinner=False, max_entries=1)
def engineer_features(_df: pd.DataFrame):
    """
    Build X, y for ML. Works on a minimal column subset.
    Calls gc.collect() after intermediate frames.
    """
    needed = (
        ["asofdate", "approvaldate", "firstdisbursementdate",
         "loanstatus", "paidinfulldate", "chargeoffdate", "grosschargeoffamount",
         "borrstate", "bankstate", "naicscode", "franchisecode",
         "grossapproval", "sbaguaranteedapproval", "initialinterestrate",
         "terminmonths", "jobssupported", "approvalfy",
         "collateralind", "revolverstatus", "soldsecmrktind",
         "businesstype", "businessage", "processingmethod", "subprogram",
         "fixedorvariableinterestind", "naics_sector",
         "projectstate", "projectcounty",
        ]
    )
    avail = [c for c in needed if c in _df.columns]
    df2   = _df[avail].copy()

    # Engineered features
    df2["loan_age_days"]           = (df2["asofdate"] - df2["firstdisbursementdate"]).dt.days
    df2["disbursement_delay_days"] = (df2["firstdisbursementdate"] - df2["approvaldate"]).dt.days
    df2["approval_month"]          = df2["approvaldate"].dt.month
    df2["sba_guarantee_pct"]       = df2["sbaguaranteedapproval"] / df2["grossapproval"]
    df2["capital_per_job"]         = df2["grossapproval"] / (df2["jobssupported"].fillna(0) + 1)

    if "naics_sector" not in df2.columns:
        df2["naics_sector"] = (
            df2["naicscode"].fillna(0).astype(int).astype(str).str[:2].replace("0", "Unknown")
        )

    df2["is_out_of_state_lender"] = (
        (df2.get("bankstate", pd.Series(dtype=str)) != df2.get("borrstate", df2.get("projectstate", pd.Series(dtype=str))))
        .astype("int8")
    )
    df2["is_franchise"] = df2.get("franchisecode", pd.Series(dtype=object)).notna().astype("int8")

    # Target
    df2["is_default"] = np.nan
    df2.loc[df2["loanstatus"].isin(DEFAULT_STATUSES + NON_PERFORMING), "is_default"] = 1
    df2.loc[df2["loanstatus"].isin(PIF_STATUSES + OUTSTANDING_STATUSES), "is_default"] = 0
    df2 = df2.dropna(subset=["is_default"])

    drop = [c for c in ML_DROP_COLS if c in df2.columns]
    X    = df2.drop(columns=drop)

    # Impute
    for col in ["loan_age_days", "disbursement_delay_days"]:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].median())
    X["soldsecmrktind"] = X.get("soldsecmrktind", pd.Series("N", index=X.index)).fillna("N")
    X["businesstype"]   = X["businesstype"].fillna("Unknown") if "businesstype" in X.columns else "Unknown"
    X["businessage"]    = X["businessage"].fillna("Unknown")  if "businessage"  in X.columns else "Unknown"

    y = X.pop("is_default").astype(int)

    del df2
    gc.collect()

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# Cached ML Functions
# ─────────────────────────────────────────────────────────────────────────────

def _build_preprocessor():
    return ColumnTransformer(
        transformers=[("cat", TargetEncoder(cv=5), CATEGORICAL_FEATURES)],
        remainder="passthrough",
    )


# ─────────────────────────────────────────────────────────────────────────────
# CompatPipeline — fixes sklearn 1.6.x PKL on 1.9.x runtime
#
# Root cause (confirmed by diagnostic):
#   remainder='passthrough' in Colab →1.6.1 was stored as a FunctionTransformer
#   with _RemainderColsList([]) — the list is EMPTY after cross-version loading.
#   So the FunctionTransformer receives 0 columns → only 9 TE features reach XGBoost.
#
# Fix:
#   ct.feature_names_in_ holds the EXACT 24-column training order.
#   passthrough = feature_names_in_ minus cat_cols, in that order.
#   Apply original Colab TargetEncoder directly, stack with passthrough.
# ─────────────────────────────────────────────────────────────────────────────

class _CompatPreprocessor:
    """
    Applies the original fitted TargetEncoder + passthrough using the
    EXACT column order from ct.feature_names_in_ (stored during Colab training).
    Bypasses the broken ColumnTransformer entirely.
    """
    def __init__(self, te, cat_cols, training_feature_names):
        self.te            = te
        self.cat_cols      = list(cat_cols)
        cat_set            = set(cat_cols)
        # passthrough = training cols minus categorical, preserving training order
        self.pass_cols     = [c for c in training_feature_names if c not in cat_set]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        # 1. TargetEncoder → 9 cols (original Colab encodings, unchanged)
        X_cat = self.te.transform(X[self.cat_cols])
        if hasattr(X_cat, "to_numpy"):
            X_cat = X_cat.to_numpy()          # handle pandas output in newer sklearn
        X_cat = X_cat.astype(np.float64)

        # 2. Passthrough → 15 cols in exact training order (from feature_names_in_)
        X_pass = X[self.pass_cols].to_numpy(dtype=np.float64)

        result = np.hstack([X_cat, X_pass])   # shape: (n, 24)
        return result


class CompatPipeline:
    """
    Thin wrapper around a PKL pipeline that bypasses the broken ColumnTransformer.
    Exposes predict / predict_proba / named_steps so the rest of the app needs
    zero changes — it behaves identically to a regular sklearn Pipeline.
    """
    def __init__(self, raw_pipeline):
        ct                    = raw_pipeline.named_steps["preprocessor"]
        _, te, cat_cols       = ct.transformers_[0]  # ('cat', fitted_TE, col_names)
        # feature_names_in_: 24-col training order stored by sklearn during fit
        training_cols         = list(getattr(ct, "feature_names_in_", []))
        self._pre             = _CompatPreprocessor(te, cat_cols, training_cols)
        self._clf             = raw_pipeline.named_steps["classifier"]
        self._raw             = raw_pipeline          # for download / booster access
        # dict-like named_steps that the rest of the app already uses
        self.named_steps      = {"preprocessor": self._pre, "classifier": self._clf}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._clf.predict(self._pre.transform(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._clf.predict_proba(self._pre.transform(X))


@st.cache_resource(show_spinner=False)
def load_pkl(pkl_bytes: bytes) -> CompatPipeline:
    """
    Load the pre-trained pipeline and wrap it in CompatPipeline.
    Cached so it runs only once per session.
    """
    raw = joblib.load(io.BytesIO(pkl_bytes))
    return CompatPipeline(raw)



@st.cache_resource(show_spinner=False)
def train_xgb(_X_train, _y_train):
    pipe = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=11, random_state=42, n_jobs=-1,
        )),
    ])
    pipe.fit(_X_train, _y_train)
    return pipe


@st.cache_resource(show_spinner=False)
def train_tuned_xgb(_X_train, _y_train):
    base = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("classifier", XGBClassifier(scale_pos_weight=11, random_state=42, n_jobs=-1)),
    ])
    params = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [4, 6, 8],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 0.9],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9],
    }
    search = RandomizedSearchCV(base, params, n_iter=10, scoring="roc_auc",
                                cv=3, random_state=42, n_jobs=-1)
    search.fit(_X_train, _y_train)
    return search.best_estimator_, search.best_params_, search.best_score_


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_class_metrics(report: dict, metric: str) -> float:
    for key in [1, 1.0, "1", "1.0", True]:
        if key in report and metric in report[key]:
            return report[key][metric]
    return 0.0


def show_model_results(label: str, pipeline, X_test, y_test, color: str):
    y_pred     = pipeline.predict(X_test)
    y_probs    = pipeline.predict_proba(X_test)[:, 1]
    auc        = roc_auc_score(y_test, y_probs)
    y_test_int = y_test.astype(int)
    report     = classification_report(y_test_int, y_pred.astype(int), output_dict=True)
    cm         = confusion_matrix(y_test_int, y_pred.astype(int))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC",             f"{auc:.4f}")
    c2.metric("Precision (Default)", f"{_get_class_metrics(report, 'precision'):.3f}")
    c3.metric("Recall (Default)",    f"{_get_class_metrics(report, 'recall'):.3f}")
    c4.metric("F1 (Default)",        f"{_get_class_metrics(report, 'f1-score'):.3f}")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Confusion Matrix**")
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Not Default", "Default"],
            y=["Not Default", "Default"],
            color_continuous_scale=color,
            text_auto=True,
        )
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_b:
        st.markdown("**ROC Curve**")
        fpr, tpr, _ = roc_curve(y_test, y_probs)
        fig_roc = go.Figure()
        # Scattergl = WebGL — faster for large arrays
        fig_roc.add_trace(go.Scattergl(
            x=fpr, y=tpr, mode="lines",
            name=f"{label} (AUC={auc:.4f})",
            line=dict(color="#a78bfa", width=2.5),
            fill="tozeroy", fillcolor="rgba(124,58,237,0.15)",
        ))
        fig_roc.add_trace(go.Scattergl(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="gray", dash="dash"), showlegend=False,
        ))
        fig_roc.update_layout(
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with st.expander("📋 Full Classification Report"):
        st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

    return y_probs


def show_threshold_analysis(y_test, y_probs):
    fpr, tpr, thresholds = roc_curve(y_test, y_probs)
    gmeans = np.sqrt(tpr * (1 - fpr))
    best_idx = np.argmax(gmeans)
    optimal_threshold = thresholds[best_idx]

    st.info(f"**Mathematically optimal threshold (G-Mean): `{optimal_threshold:.4f}`**")

    custom_preds = (y_probs >= optimal_threshold).astype(int)
    y_test_int   = np.array(y_test).astype(int)
    report = classification_report(y_test_int, custom_preds, output_dict=True)
    cm     = confusion_matrix(y_test_int, custom_preds)

    c1, c2, c3 = st.columns(3)
    c1.metric("Precision (Default)", f"{_get_class_metrics(report, 'precision'):.3f}")
    c2.metric("Recall (Default)",    f"{_get_class_metrics(report, 'recall'):.3f}")
    c3.metric("F1 (Default)",        f"{_get_class_metrics(report, 'f1-score'):.3f}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Custom Threshold Confusion Matrix**")
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Not Default", "Default"], y=["Not Default", "Default"],
            color_continuous_scale="Purp", text_auto=True,
        )
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_b:
        st.markdown("**G-Mean by Threshold**")
        fig_g = go.Figure()
        fig_g.add_trace(go.Scattergl(
            x=thresholds, y=gmeans, mode="lines",
            line=dict(color="#34d399", width=2),
        ))
        fig_g.add_vline(
            x=optimal_threshold, line_dash="dash", line_color="#f472b6",
            annotation_text=f"Optimal: {optimal_threshold:.3f}",
            annotation_font_color="#f472b6",
        )
        fig_g.update_layout(
            xaxis_title="Threshold", yaxis_title="G-Mean",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_g, use_container_width=True)

    return optimal_threshold


def show_feature_importance(pipeline_or_model, source_label: str = ""):
    """Extract and plot feature importance from either a Pipeline or a raw XGBClassifier."""
    try:
        if hasattr(pipeline_or_model, "named_steps"):
            clf = pipeline_or_model.named_steps["classifier"]
        else:
            clf = pipeline_or_model

        importances = clf.feature_importances_
        all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + PASSTHROUGH_FEATURES

        # Trim or pad if lengths differ (e.g. pipeline fitted on slightly different column set)
        n = min(len(importances), len(all_features))
        importance_df = pd.DataFrame({
            "Feature":    all_features[:n],
            "Importance": importances[:n],
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            importance_df,
            x="Importance", y="Feature",
            orientation="h",
            title=f"<b>XGBoost Feature Importance (Gain){' — ' + source_label if source_label else ''}</b>",
            labels={"Importance": "Relative Importance (Gain)", "Feature": "Loan Feature"},
            color="Importance",
            color_continuous_scale="Viridis",
            height=700,
        )
        fig_imp.update_layout(
            title_x=0.5, title_font_size=18,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", showlegend=False,
            margin=dict(l=220, r=20, t=60, b=40),
            yaxis={"categoryorder": "array", "categoryarray": importance_df["Feature"].tolist()},
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        with st.expander("📋 Raw Importance Scores"):
            st.dataframe(
                importance_df.sort_values("Importance", ascending=False).reset_index(drop=True),
                use_container_width=True,
            )
    except Exception as e:
        st.warning(f"Could not extract feature importances: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Main App Flow
# ─────────────────────────────────────────────────────────────────────────────
try:
    if uploaded_file is None and uploaded_pkl is None:
        st.markdown(
            """
            <div style='text-align:center; padding: 60px 20px;'>
                <div style='font-size:4rem'>📤</div>
                <h3 style='color:#a78bfa; margin-top:12px'>Get Started</h3>
                <p style='color:#9ca3af'>Upload the <strong>SBA 7(a) CSV</strong> for portfolio analytics.</p>
                <p style='color:#9ca3af'>Also upload the <strong>pre-trained .pkl</strong> to skip re-training and save ~800 MB RAM.</p>
                <p style='color:#6b7280; font-size:0.85rem'>Expected CSV: <code>foia-7a-fy2010-fy2019-asof-*.csv</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.stop()

    # ── PKL-only mode (no CSV) ─────────────────────────────────────────────────
    if uploaded_file is None and uploaded_pkl is not None:
        st.markdown(
            """
            <div class="pkl-loaded-banner">
            ✅ Pre-trained model loaded. Upload the CSV to enable portfolio analytics and model evaluation.
            </div>
            """,
            unsafe_allow_html=True,
        )
        pkl_bytes = uploaded_pkl.read()
        loaded_pipeline = load_pkl(pkl_bytes)
        st.success("Pipeline loaded successfully. Upload CSV to evaluate on held-out data.")
        st.stop()

    # ── Load CSV ───────────────────────────────────────────────────────────────
    with st.spinner("🔄 Loading and cleaning data…"):
        file_bytes = uploaded_file.read()
        df_clean   = load_and_clean(file_bytes)
        # Free the raw bytes immediately — cache holds the processed DataFrame
        del file_bytes
        gc.collect()

    st.success(f"✅ Data loaded: **{len(df_clean):,} loans** after deduplication and filtering.")

    # ── Load PKL if provided ───────────────────────────────────────────────────
    loaded_pipeline = None
    if uploaded_pkl is not None:
        with st.spinner("Loading pre-trained pipeline…"):
            pkl_bytes = uploaded_pkl.read()
            loaded_pipeline = load_pkl(pkl_bytes)
            del pkl_bytes
            gc.collect()
        st.markdown(
            """
            <div class="pkl-loaded-banner">
            🤖 Pre-trained XGBoost pipeline loaded — <strong>re-training skipped</strong>.
            Feature importance and model evaluation use the Colab-trained booster.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ─────────────────────────────────────────────────────────────────────────────
    # TABS
    # ─────────────────────────────────────────────────────────────────────────────
    tab_portfolio, tab_geo, tab_model, tab_features, tab_update = st.tabs([
        "📊 Portfolio Overview",
        "🗺️ Geographic Risk",
        "🤖 ML Models",
        "📈 Feature Importance",
        "🔄 Model Update",
    ])

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 1 — Portfolio Overview
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_portfolio:
        st.markdown('<div class="section-header">Portfolio Summary (FY2010–FY2019)</div>', unsafe_allow_html=True)

        summary, totals, overall = build_portfolio_summary(df_clean)

        kpi_cols = st.columns(4)
        for col, (name, (amt, cnt)) in zip(kpi_cols, totals.items()):
            col.metric(
                label=name,
                value=f"${amt/1e9:.2f}B",
                delta=f"{cnt:,} loans",
                delta_color="off",
            )

        st.markdown("---")
        col_left, col_right = st.columns([1.1, 1])

        with col_left:
            st.markdown("**Portfolio Breakdown Table**")
            fmt_summary = summary.copy()
            fmt_summary["Total Amount ($)"] = fmt_summary["Total Amount ($)"].apply("${:,.0f}".format)
            fmt_summary["% of Portfolio"]   = fmt_summary["% of Portfolio"].apply("{:.2f}%".format)
            fmt_summary["Loan Count"]       = fmt_summary["Loan Count"].apply("{:,}".format)
            st.dataframe(fmt_summary, use_container_width=True)

        with col_right:
            st.markdown("**Dollar Volume by Status**")
            labels     = list(totals.keys())
            sizes      = [v[0] for v in totals.values()]
            pie_colors = ["#4ade80", "#f87171", "#fb923c", "#facc15"]

            fig_pie = go.Figure(go.Pie(
                labels=labels, values=sizes,
                marker=dict(colors=pie_colors, line=dict(color="#1e1b4b", width=2)),
                textinfo="percent+label",
                pull=[0, 0.1, 0.1, 0],
                hole=0.35,
            ))
            fig_pie.update_layout(
                title="SBA 7(a) Portfolio Breakdown",
                paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Sector chart — computed from only 3 columns, cached
        st.markdown('<div class="section-header">Default Rates by Industry Sector</div>', unsafe_allow_html=True)

        sector_df = build_sector_summary(df_clean)

        fig_sector = px.bar(
            sector_df,
            x="Default_Rate_Dollar_%", y="Sector_Description",
            orientation="h",
            title="<b>Dollar Volume Default Rate by Industry Sector</b>",
            labels={"Sector_Description": "Industry Sector", "Default_Rate_Dollar_%": "Default Rate (%)"},
            color="Default_Rate_Dollar_%",
            color_continuous_scale="YlOrRd",
        )
        fig_sector.update_layout(
            title_x=0.5, title_font_size=18,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            yaxis={"categoryorder": "array", "categoryarray": sector_df["Sector_Description"].tolist()},
            coloraxis_showscale=False,
            margin=dict(l=340, r=20, t=60, b=40),
            height=650,
        )
        st.plotly_chart(fig_sector, use_container_width=True)


    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 2 — Geographic Risk (lazy — click to load)
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_geo:
        st.markdown('<div class="section-header">State-Level Default Risk</div>', unsafe_allow_html=True)

        if "geo_computed" not in st.session_state:
            st.session_state["geo_computed"] = False

        if not st.session_state["geo_computed"]:
            st.info("Geographic pivot aggregates ~540K rows across all states. Click below when ready.")
            if st.button("🗺️ Build Geographic Risk Maps", key="btn_geo"):
                st.session_state["geo_computed"] = True
                st.rerun()
        
        if st.session_state["geo_computed"]:
            with st.spinner("Building state-level analysis…"):
                state_data = build_state_summary(df_clean)

            fig_geo = make_subplots(
                rows=1, cols=2,
                specs=[[{"type": "choropleth"}, {"type": "choropleth"}]],
                subplot_titles=("<b>Count Default Rate</b>", "<b>Dollar Default Rate</b>"),
            )
            for col_idx, metric, cbar_x in [
                (1, "Default_Count_%",  0.44),
                (2, "Default_Dollar_%", 1.02),
            ]:
                fig_geo.add_trace(
                    go.Choropleth(
                        locations=state_data["projectstate"],
                        z=state_data[metric],
                        locationmode="USA-states",
                        colorscale="Reds",
                        colorbar_x=cbar_x,
                        colorbar_title="Rate %",
                    ),
                    row=1, col=col_idx,
                )
            fig_geo.update_geos(scope="usa")
            fig_geo.update_layout(
                title_text="<b>SBA Portfolio: Frequency vs. Severity by State</b>",
                title_font_size=18, title_x=0.5,
                paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                height=520,
            )
            st.plotly_chart(fig_geo, use_container_width=True)

            st.markdown('<div class="section-header">Top 10 Highest Default Rate States</div>', unsafe_allow_html=True)
            disp_cols = ["projectstate", "Default_Count_%", "Default_Dollar_%",
                         "Total_State_Loans", "Total_State_Amount_USD"]
            disp = state_data[disp_cols].head(10).rename(columns={
                "projectstate":         "State",
                "Default_Count_%":      "Count Default %",
                "Default_Dollar_%":     "Dollar Default %",
                "Total_State_Loans":    "Total Loans",
                "Total_State_Amount_USD": "Total Volume ($)",
            })
            disp["Count Default %"]  = disp["Count Default %"].round(2)
            disp["Dollar Default %"] = disp["Dollar Default %"].round(2)
            disp["Total Volume ($)"] = disp["Total Volume ($)"].apply("${:,.0f}".format)
            st.dataframe(disp.set_index("State"), use_container_width=True)


    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 3 — ML Models
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_model:
        st.markdown('<div class="section-header">Machine Learning Pipeline</div>', unsafe_allow_html=True)

        # ── PKL path ──────────────────────────────────────────────────────────
        if loaded_pipeline is not None:
            st.markdown(
                """
                <div class="pkl-loaded-banner">
                🤖 Using pre-trained Colab pipeline. Upload CSV to evaluate it on a held-out test set.
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.spinner("🔧 Engineering features for evaluation…"):
                X, y = engineer_features(df_clean)

            st.info(
                f"**Feature matrix:** {X.shape[0]:,} rows × {X.shape[1]} columns | "
                f"**Default rate:** {y.mean()*100:.2f}%"
            )

            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42
            )
            del X, y
            gc.collect()

            # loaded_pipeline is a CompatPipeline — uses original Colab TargetEncoder
            # directly, so encodings are identical to what XGBoost was trained on.
            st.session_state["working_pipeline"] = loaded_pipeline

            st.markdown("---")
            st.markdown("### ⚡ Pre-trained XGBoost — Held-out Evaluation")
            pkl_probs = show_model_results("Pre-trained XGBoost", loaded_pipeline, X_test, y_test, "Blues")

            st.markdown("---")
            st.markdown("### 🎯 Optimal Decision Threshold")
            show_threshold_analysis(y_test, pkl_probs)

            del X_test, y_test, pkl_probs
            gc.collect()

        # ── Training path (no PKL) ─────────────────────────────────────────────
        else:
            with st.spinner("🔧 Engineering features…"):
                X, y = engineer_features(df_clean)

            st.info(
                f"**Feature matrix:** {X.shape[0]:,} rows × {X.shape[1]} columns | "
                f"**Default rate:** {y.mean()*100:.2f}%"
            )

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42
            )
            # Free the full X, y — only keep split subsets
            del X, y
            gc.collect()

            best_probs_for_threshold  = None
            best_pipeline_for_download = None

            # ── XGBoost (base) ──────────────────────────────────────────────
            if run_xgb:
                st.markdown("---")
                st.markdown("### ⚡ XGBoost (Base)")
                with st.spinner("Training XGBoost (200 rounds, lr=0.1)…"):
                    xgb_pipeline = train_xgb(X_train, y_train)
                xgb_probs = show_model_results("XGBoost", xgb_pipeline, X_test, y_test, "Blues")
                best_probs_for_threshold  = xgb_probs
                best_pipeline_for_download = xgb_pipeline

            # ── Tuned XGBoost ───────────────────────────────────────────────
            if run_tuned:
                st.markdown("---")
                st.markdown("### 🔬 Tuned XGBoost (RandomizedSearchCV)")
                with st.spinner("Running hyperparameter search…"):
                    tuned_pipe, best_params, best_cv_score = train_tuned_xgb(X_train, y_train)
                st.success(f"Best CV ROC-AUC: **{best_cv_score:.4f}**")
                with st.expander("Best Hyperparameters"):
                    st.json({k.replace("classifier__", ""): v for k, v in best_params.items()})
                tuned_probs = show_model_results("Tuned XGBoost", tuned_pipe, X_test, y_test, "Purp")
                best_probs_for_threshold  = tuned_probs
                best_pipeline_for_download = tuned_pipe

            # ── Threshold ───────────────────────────────────────────────────
            if best_probs_for_threshold is not None:
                st.markdown("---")
                st.markdown("### 🎯 Optimal Decision Threshold")
                show_threshold_analysis(y_test, best_probs_for_threshold)

            # ── Download ────────────────────────────────────────────────────
            if best_pipeline_for_download is not None:
                st.markdown("---")
                st.markdown("### 💾 Save Model")
                buffer = io.BytesIO()
                joblib.dump(best_pipeline_for_download, buffer)
                buffer.seek(0)
                st.download_button(
                    label="⬇️ Download Trained Pipeline (.pkl)",
                    data=buffer,
                    file_name="sba_loan_xgboost_pipeline.pkl",
                    mime="application/octet-stream",
                )

            if not run_xgb and not run_tuned:
                st.warning("Upload a pre-trained .pkl in the sidebar, or enable a model above.")

            # Free split data after ML tab renders
            del X_train, X_test, y_train, y_test
            gc.collect()


    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 4 — Feature Importance
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_features:
        st.markdown('<div class="section-header">XGBoost Feature Importance</div>', unsafe_allow_html=True)

        if loaded_pipeline is not None:
            # ── PKL path — no retraining ──────────────────────────────────
            st.success("✅ Using pre-trained Colab model — zero re-training required.")
            show_feature_importance(loaded_pipeline, source_label="Pre-trained Colab Pipeline")

        elif run_xgb:
            # ── Reuse cached trained pipeline from Tab 3 ──────────────────
            with st.spinner("Engineering features for feature importance…"):
                _X, _y = engineer_features(df_clean)
                _Xtr, _, _ytr, _ = train_test_split(_X, _y, test_size=0.2, stratify=_y, random_state=42)
                del _X, _y
                gc.collect()
                xgb_pipe = train_xgb(_Xtr, _ytr)
                del _Xtr, _ytr
                gc.collect()

            show_feature_importance(xgb_pipe, source_label="Freshly Trained XGBoost")

        else:
            st.warning(
                "Upload a pre-trained .pkl in the sidebar **or** enable **Train XGBoost (base)** "
                "to see feature importance."
            )


    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 5 — Incremental Model Update
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_update:
        st.markdown('<div class="section-header">Incremental Model Update — Production Mode</div>', unsafe_allow_html=True)

        st.info(
            """
            **Why incremental updates?** The post-2020 economy (COVID, rate hikes, PPP distortions) created
            fundamentally different credit dynamics. Rather than retraining from scratch on millions of
            combined rows, XGBoost's native warm-start lets new trees *build on top of* your existing
            2010–2019 model — preserving historical patterns while adapting to modern risk signals.

            The **TargetEncoder is kept frozen** (fitted on 2010–2019 data). Only the XGBoost booster grows new trees.
            """
        )

        # If main PKL is already loaded, pre-fill step 1
        # Use working_pipeline from session_state (corrected version with fresh preprocessor)
        prefilled_pipeline = st.session_state.get("working_pipeline", loaded_pipeline)

        col_up1, col_up2 = st.columns(2)
        with col_up1:
            st.markdown("##### ① Load Existing Pipeline")
            if prefilled_pipeline is not None:
                st.success("✅ Using the pre-trained pipeline already loaded in the sidebar.")
                uploaded_update_pkl = None
            else:
                uploaded_update_pkl = st.file_uploader(
                    "Upload trained pipeline (.pkl)",
                    type=["pkl"],
                    key="update_pkl_uploader",
                    help="Download from the ML Models tab after training.",
                )

        with col_up2:
            st.markdown("##### ② Upload New Data")
            uploaded_new_csv = st.file_uploader(
                "Upload new CSV (FY2020–Present)",
                type=["csv"],
                key="new_csv_uploader",
                help="FOIA 7(a) dataset for post-2019 fiscal years.",
            )

        pipeline_ready = prefilled_pipeline is not None or uploaded_update_pkl is not None

        if pipeline_ready and uploaded_new_csv is not None:
            st.markdown("##### ③ Configure Update")
            cfg1, cfg2 = st.columns(2)
            with cfg1:
                n_new_rounds = st.slider(
                    "Additional boosting rounds",
                    min_value=10, max_value=300, value=50, step=10,
                    help="New trees to grow on top of the existing booster.",
                )
            with cfg2:
                holdout_pct = st.slider(
                    "Holdout % for evaluation",
                    min_value=10, max_value=30, value=20, step=5,
                ) / 100

            if st.button("🚀 Run Incremental Update", type="primary"):
                try:
                    # 1. Resolve pipeline
                    with st.spinner("Loading pipeline…"):
                        if prefilled_pipeline is not None:
                            existing_pipeline = prefilled_pipeline
                        else:
                            pkl_bytes2 = uploaded_update_pkl.read()
                            existing_pipeline = joblib.load(io.BytesIO(pkl_bytes2))
                            del pkl_bytes2
                            gc.collect()

                    if ("preprocessor" not in existing_pipeline.named_steps or
                            "classifier" not in existing_pipeline.named_steps):
                        st.error("Uploaded .pkl missing expected steps: preprocessor, classifier.")
                        st.stop()

                    # 2. Load & engineer new data
                    with st.spinner("Loading and engineering new data…"):
                        new_csv_bytes = uploaded_new_csv.read()
                        df_new_raw    = load_and_clean(new_csv_bytes)
                        del new_csv_bytes
                        gc.collect()
                        X_new, y_new = engineer_features(df_new_raw)
                        del df_new_raw
                        gc.collect()

                    st.info(
                        f"New data: **{len(X_new):,} rows** · "
                        f"Default rate: **{y_new.mean()*100:.2f}%** · "
                        f"Features: **{X_new.shape[1]}**"
                    )

                    # 3. Split
                    X_new_tr, X_new_te, y_new_tr, y_new_te = train_test_split(
                        X_new, y_new, test_size=holdout_pct, stratify=y_new, random_state=42
                    )
                    del X_new, y_new
                    gc.collect()

                    # 4. Benchmark BEFORE
                    with st.spinner("Benchmarking existing model on new holdout…"):
                        y_probs_before = existing_pipeline.predict_proba(X_new_te)[:, 1]
                        auc_before     = roc_auc_score(y_new_te, y_probs_before)

                    # 5. Incremental update
                    with st.spinner(f"Growing {n_new_rounds} new trees on new data…"):
                        preprocessor = existing_pipeline.named_steps["preprocessor"]
                        xgb_clf      = existing_pipeline.named_steps["classifier"]
                        X_new_tr_t   = preprocessor.transform(X_new_tr)
                        X_new_te_t   = preprocessor.transform(X_new_te)
                        xgb_clf.set_params(n_estimators=xgb_clf.n_estimators + n_new_rounds)
                        xgb_clf.fit(X_new_tr_t, y_new_tr, xgb_model=xgb_clf.get_booster())
                        del X_new_tr, X_new_tr_t
                        gc.collect()

                    # 6. Evaluate AFTER
                    y_probs_after = xgb_clf.predict_proba(X_new_te_t)[:, 1]
                    auc_after     = roc_auc_score(y_new_te, y_probs_after)
                    delta_auc     = auc_after - auc_before

                    # 7. Results
                    st.markdown("---")
                    st.markdown("#### 📊 Before vs. After (holdout of new data)")

                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("ROC-AUC Before", f"{auc_before:.4f}")
                    mc2.metric("ROC-AUC After",  f"{auc_after:.4f}",
                               delta=f"{delta_auc:+.4f}",
                               delta_color="normal" if delta_auc >= 0 else "inverse")
                    mc3.metric("New Trees Added", f"{n_new_rounds}")
                    mc4.metric("Total Trees",     f"{xgb_clf.n_estimators}")

                    fpr_b, tpr_b, _ = roc_curve(y_new_te, y_probs_before)
                    fpr_a, tpr_a, _ = roc_curve(y_new_te, y_probs_after)
                    del X_new_te, X_new_te_t, y_new_te, y_new_tr
                    gc.collect()

                    fig_roc_cmp = go.Figure()
                    fig_roc_cmp.add_trace(go.Scattergl(
                        x=fpr_b, y=tpr_b, mode="lines",
                        name=f"Before update (AUC={auc_before:.4f})",
                        line=dict(color="#94a3b8", width=2, dash="dash"),
                    ))
                    fig_roc_cmp.add_trace(go.Scattergl(
                        x=fpr_a, y=tpr_a, mode="lines",
                        name=f"After update (AUC={auc_after:.4f})",
                        line=dict(color="#a78bfa", width=2.5),
                        fill="tozeroy", fillcolor="rgba(124,58,237,0.12)",
                    ))
                    fig_roc_cmp.add_trace(go.Scattergl(
                        x=[0, 1], y=[0, 1], mode="lines",
                        line=dict(color="gray", dash="dash"), showlegend=False,
                    ))
                    fig_roc_cmp.update_layout(
                        title="ROC Curve: Before vs. After Incremental Update",
                        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="white", legend=dict(bgcolor="rgba(0,0,0,0)"),
                        margin=dict(l=10, r=10, t=50, b=10),
                    )
                    st.plotly_chart(fig_roc_cmp, use_container_width=True)

                    # 8. Download
                    st.markdown("---")
                    if delta_auc >= 0:
                        st.success(f"✅ Model improved by **{delta_auc:+.4f} AUC**. Download below.")
                    else:
                        st.warning(
                            f"⚠️ AUC decreased by {abs(delta_auc):.4f}. "
                            "New data may be too small or structurally different."
                        )

                    upd_buffer = io.BytesIO()
                    joblib.dump(existing_pipeline, upd_buffer)
                    upd_buffer.seek(0)
                    st.download_button(
                        label="⬇️ Download Updated Pipeline (.pkl)",
                        data=upd_buffer,
                        file_name="sba_loan_xgboost_pipeline_updated.pkl",
                        mime="application/octet-stream",
                    )
                    st.caption(
                        f"ℹ️ TargetEncoder frozen (fitted on 2010–2019). "
                        f"XGBoost extended with {n_new_rounds} new trees (total: {xgb_clf.n_estimators})."
                    )

                except Exception as update_err:
                    if type(update_err).__name__ in ("StopException", "RerunException"):
                        raise
                    st.error("❌ Incremental update failed:")
                    st.code(traceback.format_exc(), language="python")

        else:
            needed = []
            if not pipeline_ready:
                needed.append("a trained <strong>.pkl pipeline</strong> (sidebar or upload above)")
            if uploaded_new_csv is None:
                needed.append("a <strong>new CSV (FY2020–Present)</strong>")

            st.markdown(
                f"""
                <div style='text-align:center; padding:48px 20px; color:#9ca3af;'>
                    <div style='font-size:3.5rem'>🔄</div>
                    <p style='margin-top:12px; font-size:1.05rem;'>
                        Still needed: {" and ".join(needed)}.
                    </p>
                    <p style='font-size:0.85rem; color:#6b7280;'>
                        Train a model in the ⚡ ML Models tab first if you don't have a .pkl yet.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

except Exception as e:
    if type(e).__name__ in ("StopException", "RerunException"):
        raise
    st.error("🚨 **An unexpected error occurred:**")
    st.code(traceback.format_exc(), language="python")
