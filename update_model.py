"""
update_model.py
───────────────────────────────────────────────────────────────────────────────
Incremental warm-start update for the SBA 7(a) Loan Default Predictor.

Works in both environments:
  • Local  : Python 3.14, sklearn 1.9.x, XGBoost 3.x
  • Colab  : Python 3.10, sklearn 1.6.x, XGBoost 2.x

Usage
─────
  python update_model.py \
      --old-pkl  sba_loan_xgboost_pipeline.pkl \
      --new-csv  foia-7a-fy2020-present.csv    \
      --rounds   100                            \
      --out-pkl  sba_loan_pipeline_v2.pkl
"""

import argparse
import gc
import io
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# sklearn cross-version shim (handles PKL saved with sklearn 1.6.x on 1.9.x)
# ─────────────────────────────────────────────────────────────────────────────
import sklearn.compose._column_transformer as _sct
if not hasattr(_sct, "_RemainderColsList"):
    class _RemainderColsList(list):
        """Compatibility stub — sklearn 1.6.x remainder column list."""
        def __init__(self, items=None, future_dtype=None):
            super().__init__(items or [])
    _sct._RemainderColsList = _RemainderColsList
    import sklearn.compose as _sc
    _sc._RemainderColsList = _RemainderColsList


# ─────────────────────────────────────────────────────────────────────────────
# CompatPipeline — wraps the loaded PKL, bypasses broken ColumnTransformer
# ─────────────────────────────────────────────────────────────────────────────
class _CompatPreprocessor:
    """
    Applies the ORIGINAL Colab TargetEncoder + passthrough columns
    using ct.feature_names_in_ for the exact training-time column order.
    """
    def __init__(self, te, cat_cols, training_feature_names):
        self.te        = te
        self.cat_cols  = list(cat_cols)
        cat_set        = set(cat_cols)
        self.pass_cols = [c for c in training_feature_names if c not in cat_set]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_cat = self.te.transform(X[self.cat_cols])
        if hasattr(X_cat, "to_numpy"):
            X_cat = X_cat.to_numpy()
        X_pass = X[self.pass_cols].to_numpy(dtype=np.float64)
        return np.hstack([X_cat.astype(np.float64), X_pass])


class CompatPipeline:
    """Thin wrapper that fixes the sklearn 1.6→1.9 ColumnTransformer breakage."""
    def __init__(self, raw_pipeline):
        ct                  = raw_pipeline.named_steps["preprocessor"]
        _, te, cat_cols     = ct.transformers_[0]
        training_cols       = list(getattr(ct, "feature_names_in_", []))
        self._pre           = _CompatPreprocessor(te, cat_cols, training_cols)
        self._clf           = raw_pipeline.named_steps["classifier"]
        self._raw           = raw_pipeline
        self.named_steps    = {"preprocessor": self._pre, "classifier": self._clf}

    def predict(self, X):       return self._clf.predict(self._pre.transform(X))
    def predict_proba(self, X): return self._clf.predict_proba(self._pre.transform(X))


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering — must match Colab training EXACTLY
# ─────────────────────────────────────────────────────────────────────────────
CATEGORICAL_FEATURES = [
    "naics_sector", "projectstate", "projectcounty",
    "processingmethod", "subprogram", "fixedorvariableinterestind",
    "businesstype", "businessage", "soldsecmrktind",
]

EARLY_DROP = [
    "borrname", "borrstreet", "borrcity", "borrzip",
    "bankname", "bankstreet", "bankcity", "bankzip",
    "bankfdicnumber", "bankncuanumber", "naicsdescription",
    "franchisename", "program", "locationid",
    "sbadistrictoffice", "congressionaldistrict",
]

ML_DROP = [
    "asofdate", "approvaldate", "firstdisbursementdate",
    "loanstatus", "paidinfulldate", "chargeoffdate",
    "grosschargeoffamount", "borrstate", "bankstate",
    "naicscode", "franchisecode",
]


def prepare_new_data(df_raw: pd.DataFrame):
    """
    Clean and engineer features from a raw SBA 7(a) FOIA CSV.
    Output columns must match the 24-feature schema the Colab model was trained on.
    """
    df = df_raw.copy()
    df.columns = df.columns.str.lower().str.strip()

    # Drop early to save memory
    df.drop(columns=[c for c in EARLY_DROP if c in df.columns], inplace=True)

    # Target
    if "loanstatus" not in df.columns:
        raise ValueError("CSV must contain 'loanstatus' column for supervised update.")
    df["is_default"] = df["loanstatus"].str.upper().isin(["CHGOFF", "DEFAULT"]).astype(int)

    # Date columns
    for col in ["approvaldate", "firstdisbursementdate", "asofdate",
                "paidinfulldate", "chargeoffdate"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Engineered features
    if "approvaldate" in df.columns and "firstdisbursementdate" in df.columns:
        df["loan_age_days"]          = (pd.Timestamp.now() - df["approvaldate"]).dt.days.clip(lower=0)
        df["disbursement_delay_days"]= (df["firstdisbursementdate"] - df["approvaldate"]).dt.days.clip(lower=0)
        df["approval_month"]         = df["approvaldate"].dt.month

    if "grossapproval" in df.columns and "sbaguaranteedapproval" in df.columns:
        df["sba_guarantee_pct"] = (df["sbaguaranteedapproval"] / df["grossapproval"].replace(0, np.nan)).fillna(0)

    if "grossapproval" in df.columns and "jobssupported" in df.columns:
        df["capital_per_job"] = (df["grossapproval"] / df["jobssupported"].replace(0, np.nan)).fillna(0)

    if "naicscode" in df.columns:
        df["naics_sector"] = df["naicscode"].astype(str).str[:2]
    elif "naics_sector" not in df.columns:
        df["naics_sector"] = "00"

    if "borrstate" in df.columns and "bankstate" in df.columns:
        df["is_out_of_state_lender"] = (df["borrstate"] != df["bankstate"]).astype(int)
    else:
        df["is_out_of_state_lender"] = 0

    if "franchisecode" in df.columns:
        df["is_franchise"] = (~df["franchisecode"].isin(["0", "00000", "", None])).astype(int)
    else:
        df["is_franchise"] = 0

    # Drop ML columns + status columns no longer needed
    df.drop(columns=[c for c in ML_DROP if c in df.columns], inplace=True)

    # Fill missing
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != "is_default":
            df[col] = df[col].fillna(df[col].median())

    for col in ["soldsecmrktind", "businesstype", "businessage"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Remove CANCLD status (no outcome)
    if "loanstatus" in df.columns:
        df = df[df["loanstatus"].str.upper() != "CANCLD"]

    y = df.pop("is_default").astype(int)
    return df, y


# ─────────────────────────────────────────────────────────────────────────────
# Incremental update
# ─────────────────────────────────────────────────────────────────────────────
def update_model(old_pkl_path, new_csv_path, extra_rounds=100, out_pkl_path=None):
    """
    Load the pre-trained pipeline, warm-start XGBoost on new data,
    evaluate on held-out split, save updated pipeline.

    Parameters
    ----------
    old_pkl_path   : str  – path to sba_loan_xgboost_pipeline.pkl
    new_csv_path   : str  – path to foia-7a-fy2020-present.csv
    extra_rounds   : int  – additional boosting rounds (default 100)
    out_pkl_path   : str  – where to save updated pipeline (default: overwrites old)
    """
    out_pkl_path = out_pkl_path or old_pkl_path

    # ── 1. Load & wrap pipeline ──────────────────────────────────────────────
    print("📦 Loading pre-trained pipeline…")
    raw_pipeline = joblib.load(old_pkl_path)
    compat       = CompatPipeline(raw_pipeline)
    pre          = compat.named_steps["preprocessor"]   # _CompatPreprocessor
    xgb_clf      = compat.named_steps["classifier"]     # XGBClassifier

    print(f"   Booster trees before update : {xgb_clf.get_booster().num_boosted_rounds()}")

    # ── 2. Load & engineer new data ─────────────────────────────────────────
    print(f"📊 Loading new CSV: {new_csv_path}")
    df_new = pd.read_csv(new_csv_path, low_memory=False)
    print(f"   Raw rows: {len(df_new):,}")

    X_new, y_new = prepare_new_data(df_new)
    del df_new; gc.collect()
    print(f"   After engineering: {len(X_new):,} rows | Default rate: {y_new.mean()*100:.2f}%")

    # ── 3. Train / eval split ────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_new, y_new, test_size=0.2, stratify=y_new, random_state=42
    )
    del X_new, y_new; gc.collect()

    # ── 4. Transform with ORIGINAL TargetEncoder (frozen — do NOT refit) ────
    print("🔧 Transforming with original TargetEncoder (frozen)…")
    X_tr_t = pre.transform(X_tr)
    X_te_t = pre.transform(X_te)
    del X_tr, X_te; gc.collect()

    # ── 5. Warm-start XGBoost with new trees on top of old booster ──────────
    print(f"⚡ Warm-starting XGBoost (+{extra_rounds} rounds)…")
    xgb_clf.set_params(n_estimators=xgb_clf.n_estimators + extra_rounds)
    xgb_clf.fit(
        X_tr_t, y_tr,
        xgb_model=xgb_clf.get_booster(),   # ← the old trees are the foundation
        eval_set=[(X_te_t, y_te)],
        verbose=False,
    )
    del X_tr_t; gc.collect()

    print(f"   Booster trees after  update : {xgb_clf.get_booster().num_boosted_rounds()}")

    # ── 6. Evaluate on held-out new data ────────────────────────────────────
    print("\n📈 Post-update evaluation on held-out new data:")
    y_probs = xgb_clf.predict_proba(X_te_t)[:, 1]
    y_pred  = xgb_clf.predict(X_te_t)
    auc     = roc_auc_score(y_te, y_probs)
    print(f"   ROC-AUC : {auc:.4f}")
    print(classification_report(y_te, y_pred, target_names=["Good", "Default"]))
    del X_te_t; gc.collect()

    # ── 7. Save ─────────────────────────────────────────────────────────────
    # Rebuild a proper sklearn Pipeline with the updated classifier
    # and a fresh ColumnTransformer wrapping the original TargetEncoder.
    print(f"\n💾 Saving updated pipeline to: {out_pkl_path}")

    updated_ct = ColumnTransformer(
        transformers=[("cat", pre.te, pre.cat_cols)],
        remainder="passthrough",
    )
    # Mark as fitted (sklearn needs these attributes to skip re-fitting)
    updated_ct.transformers_       = [("cat", pre.te, pre.cat_cols)] + \
                                      [("remainder", "passthrough", pre.pass_cols)]
    updated_ct.feature_names_in_   = np.array(pre.cat_cols + pre.pass_cols)
    updated_ct.sparse_threshold_   = 0.3
    updated_ct._feature_names_out  = None
    updated_ct._n_features         = len(pre.cat_cols) + len(pre.pass_cols)
    updated_ct._columns            = [pre.cat_cols, pre.pass_cols]
    updated_ct._remainder          = ("remainder", "passthrough", pre.pass_cols)
    updated_ct.n_features_in_      = len(pre.cat_cols) + len(pre.pass_cols)

    updated_pipeline = Pipeline([
        ("preprocessor", updated_ct),
        ("classifier",   xgb_clf),
    ])
    joblib.dump(updated_pipeline, out_pkl_path)
    print("✅ Done! Model successfully updated with modern credit risk dynamics.")
    return updated_pipeline


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental XGBoost warm-start update")
    parser.add_argument("--old-pkl",  required=True,  help="Path to existing pipeline .pkl")
    parser.add_argument("--new-csv",  required=True,  help="Path to new FOIA CSV (2020–present)")
    parser.add_argument("--rounds",   type=int, default=100, help="Additional boosting rounds")
    parser.add_argument("--out-pkl",  default=None, help="Output path (default: overwrite old)")
    args = parser.parse_args()

    update_model(
        old_pkl_path  = args.old_pkl,
        new_csv_path  = args.new_csv,
        extra_rounds  = args.rounds,
        out_pkl_path  = args.out_pkl,
    )
