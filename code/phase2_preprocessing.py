"""
╔══════════════════════════════════════════════════════════════════╗
║  AI Health & Socio-Economic Risk Prediction System               ║
║  PHASE 2 — Preprocessing + Feature Selection                     ║
║  Hardware: i5-11th Gen / 8GB RAM / RTX 2050 (4GB)               ║
╚══════════════════════════════════════════════════════════════════╝

EDA-Calibrated Decisions:
  Heart     → missing: ca(4), thal(2)  → mode impute
  Diabetes  → 253k rows, 6.2:1 imbal   → stratified sample (50k), float32
  Adult     → '?' in 3 cols, 32k rows  → mode impute, group native_country
  Insurance → right-skewed target      → log1p(charges), 1 duplicate dropped
  COIL      → 85 features, int8        → correlation filter → top-20 → PCA

Run:
    python phase2_preprocessing.py

Outputs (created automatically):
    data/processed/   ← .npz train/test splits + feature .json files
    models/           ← scalers, encoders, PCA (.pkl)
"""

import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CONFIG  — edit values here, not inside functions
# ══════════════════════════════════════════════════════════════════════════════
CFG = {
    "random_state"    : 42,
    "test_size"       : 0.20,
    "diabetes_sample" : 50_000,   # rows to sample from 253k (fits in 8GB easily)
    "corr_threshold"  : 0.85,     # drop one of a highly-correlated pair
    "rf_n_estimators" : 50,       # small forest for fast feature importance
    "rf_max_depth"    : 8,
    "coil_top_k"      : 20,       # keep top-20 features before PCA
    "pca_variance"    : 0.95,     # retain 95% variance for COIL PCA
}

RAW  = Path("C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/raw")
PROC = Path("C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed")
MDL  = Path("C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/models")

PROC.mkdir(parents=True, exist_ok=True)
MDL.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def save_artifacts(name, X_tr, X_te, y_tr, y_te, feat_names):
    """Compressed save of train/test splits + feature names."""
    np.savez_compressed(PROC / f"{name}_train.npz", X=X_tr, y=y_tr)
    np.savez_compressed(PROC / f"{name}_test.npz",  X=X_te, y=y_te)
    with open(PROC / f"{name}_features.json", "w") as f:
        json.dump(feat_names, f, indent=2)


def corr_filter(df_X, threshold=0.85):
    """
    Filter method: remove one column from each highly-correlated pair.
    Returns list of columns to KEEP.
    """
    corr = df_X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_cols = [col for col in upper.columns if any(upper[col] > threshold)]
    keep_cols  = [c for c in df_X.columns if c not in drop_cols]
    if drop_cols:
        print(f"  [CorrFilter] Dropped {len(drop_cols)} cols (r>{threshold}): {drop_cols[:5]}{'...' if len(drop_cols)>5 else ''}")
    return keep_cols


def rf_importance(X_arr, y_arr, feat_names, top_k, task="clf"):
    """
    Embedded method: fit a small Random Forest, return top-k feature names.
    task = 'clf' | 'reg'
    """
    if task == "reg":
        rf = RandomForestRegressor(
            n_estimators=CFG["rf_n_estimators"],
            max_depth=CFG["rf_max_depth"],
            random_state=CFG["random_state"],
            n_jobs=-1,
        )
    else:
        rf = RandomForestClassifier(
            n_estimators=CFG["rf_n_estimators"],
            max_depth=CFG["rf_max_depth"],
            class_weight="balanced",
            random_state=CFG["random_state"],
            n_jobs=-1,
        )
    rf.fit(X_arr, y_arr)
    importances = rf.feature_importances_
    top_idx     = np.argsort(importances)[::-1][:top_k]
    top_feats   = [feat_names[i] for i in top_idx]
    top_scores  = [round(float(importances[i]), 4) for i in top_idx]
    print(f"  [RF Importance] Top-{top_k} features selected:")
    for f, s in zip(top_feats[:5], top_scores[:5]):
        print(f"    {f:<30} {s:.4f}")
    if top_k > 5:
        print(f"    ... (+{top_k-5} more)")
    return top_feats, top_idx


def print_class_dist(y_tr, y_te, label=""):
    vals, cnts = np.unique(y_tr, return_counts=True)
    print(f"  [ClassDist{' '+label if label else ''}] Train: { {int(v):int(c) for v,c in zip(vals,cnts)} }")
    vals, cnts = np.unique(y_te, return_counts=True)
    print(f"  [ClassDist{' '+label if label else ''}] Test : { {int(v):int(c) for v,c in zip(vals,cnts)} }")


# ══════════════════════════════════════════════════════════════════════════════
#  1. HEART DISEASE
#  Source : processed.cleveland.data
#  Task   : Binary classification (0=no disease, 1=disease)
#  Issues : 6 missing values (ca=4, thal=2) → mode impute
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_heart():
    print("\n" + "█"*64)
    print("  HEART DISEASE — Preprocessing + Feature Selection")
    print("█"*64)

    steps = tqdm(total=8, desc="Heart")

    # ── Load ──────────────────────────────────────────────────────────────────
    col_names = ["age","sex","cp","trestbps","chol","fbs","restecg",
                 "thalach","exang","oldpeak","slope","ca","thal","target"]

    df = pd.read_csv(
        RAW / "processed.cleveland.data",
        header=None, names=col_names, na_values="?"
    )
    steps.update(1)

    # ── Dtype optimisation ────────────────────────────────────────────────────
    float_cols = ["age","trestbps","chol","thalach","oldpeak","ca","thal"]
    int_cols   = ["sex","cp","fbs","restecg","exang","slope"]
    for c in float_cols: df[c] = df[c].astype(np.float32)
    for c in int_cols:   df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int8")

    # ── Impute missing: mode (robust for small dataset with ordinal cols) ──
    for col in ["ca", "thal"]:
        mode_val = df[col].mode()[0]
        n_miss   = df[col].isna().sum()
        df[col].fillna(mode_val, inplace=True)
        print(f"  [Impute] {col}: {n_miss} missing → mode={mode_val}")
    steps.update(1)

    # ── Binarise target: 0=no disease, 1-4=disease ────────────────────────
    df["target"] = (df["target"].astype(float) > 0).astype(np.int8)
    print(f"  [Target] 0={int((df['target']==0).sum())}  1={int((df['target']==1).sum())}")
    steps.update(1)

    # ── Feature matrix ────────────────────────────────────────────────────
    feature_cols = [c for c in col_names if c != "target"]
    X_df = df[feature_cols].astype(np.float32)
    y    = df["target"].values

    # ── Correlation filter ────────────────────────────────────────────────
    keep_corr = corr_filter(X_df, CFG["corr_threshold"])
    X_df = X_df[keep_corr]
    steps.update(1)

    # ── RF feature importance: keep top-10 (dataset only has ~13 cols) ────
    top_feats, top_idx = rf_importance(
        X_df.values, y, list(X_df.columns), top_k=10, task="clf"
    )
    X_sel = X_df[top_feats].values.astype(np.float32)
    steps.update(1)

    # ── Train / Test split (stratified) ───────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y,
        test_size=CFG["test_size"],
        random_state=CFG["random_state"],
        stratify=y
    )
    print_class_dist(y_tr, y_te)
    steps.update(1)

    # ── Scale ─────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)
    steps.update(1)

    # ── Save ──────────────────────────────────────────────────────────────
    save_artifacts("heart", X_tr, X_te, y_tr, y_te, top_feats)
    joblib.dump(scaler,    MDL / "scaler_heart.pkl")
    joblib.dump(top_feats, MDL / "heart_selected_features.pkl")
    steps.update(1)
    steps.close()

    print(f"  ✅ Heart done  | train={X_tr.shape}  test={X_te.shape}")
    del df, X_df, X_sel, X_tr, X_te
    gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
#  2. CDC DIABETES
#  Source : diabetes_binary_health_indicators_BRFSS2015.csv
#  Task   : Binary classification (0=no diabetes, 1=diabetes)
#  Issues : 253k rows (large), 6.2:1 class imbalance
#  Strategy: stratified sample of 50k rows → fits RAM, preserves distribution
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_diabetes():
    print("\n" + "█"*64)
    print("  CDC DIABETES — Preprocessing + Feature Selection")
    print("█"*64)

    steps = tqdm(total=7, desc="Diabetes")

    # ── Load with stratified sampling (memory-safe) ───────────────────────
    print(f"  [Load] Sampling {CFG['diabetes_sample']:,} rows from 253,680 (stratified)...")

    # Read full file but only keep needed columns (reduce peak memory)
    df = pd.read_csv(RAW / "diabetes_binary_health_indicators_BRFSS2015.csv")

    # Stratified sample to preserve 6.2:1 ratio across split later
    df = (
        df.groupby("Diabetes_binary", group_keys=False)
          .apply(lambda g: g.sample(
              n=int(CFG["diabetes_sample"] * len(g) / len(df)),
              random_state=CFG["random_state"]
          ))
          .reset_index(drop=True)
    )
    print(f"  [Sample] Shape after sampling: {df.shape}")
    steps.update(1)

    # ── Dtype optimisation ────────────────────────────────────────────────
    cont_cols = ["BMI", "MentHlth", "PhysHlth"]
    bin_cols  = [c for c in df.columns if c not in cont_cols + ["Diabetes_binary"]]

    for c in tqdm(cont_cols, desc="  cast float32", leave=False):
        df[c] = df[c].astype(np.float32)
    for c in tqdm(bin_cols, desc="  cast int8", leave=False):
        df[c] = df[c].astype(np.int8)
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(np.int8)

    print(f"  [RAM] {df.memory_usage(deep=True).sum()/1e6:.1f} MB after dtype opt")
    steps.update(1)

    # ── Correlation filter ────────────────────────────────────────────────
    feat_cols = [c for c in df.columns if c != "Diabetes_binary"]
    X_df      = df[feat_cols].astype(np.float32)
    y         = df["Diabetes_binary"].values

    keep_corr = corr_filter(X_df, CFG["corr_threshold"])
    X_df      = X_df[keep_corr]
    steps.update(1)

    # ── RF feature importance: keep top-15 ────────────────────────────────
    top_feats, top_idx = rf_importance(
        X_df.values, y, list(X_df.columns), top_k=15, task="clf"
    )
    X_sel = X_df[top_feats].values.astype(np.float32)
    steps.update(1)

    # ── Train / Test split (stratified — preserves 6.2:1 imbalance) ───────
    #   Note: use class_weight='balanced' during model training (Phase 3)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y,
        test_size=CFG["test_size"],
        random_state=CFG["random_state"],
        stratify=y
    )
    print_class_dist(y_tr, y_te)
    print("  ⚠️  Imbalance preserved → use class_weight='balanced' in Phase 3")
    steps.update(1)

    # ── Scale continuous cols only (binary cols already 0/1) ──────────────
    # Find indices of cont_cols in selected features
    cont_idx = [i for i, f in enumerate(top_feats) if f in cont_cols]
    scaler   = StandardScaler()
    if cont_idx:
        X_tr[:, cont_idx] = scaler.fit_transform(X_tr[:, cont_idx]).astype(np.float32)
        X_te[:, cont_idx] = scaler.transform(X_te[:, cont_idx]).astype(np.float32)
    steps.update(1)

    # ── Save ──────────────────────────────────────────────────────────────
    save_artifacts("diabetes", X_tr, X_te, y_tr, y_te, top_feats)
    joblib.dump(scaler,    MDL / "scaler_diabetes.pkl")
    joblib.dump(cont_idx,  MDL / "diabetes_cont_idx.pkl")
    joblib.dump(top_feats, MDL / "diabetes_selected_features.pkl")
    steps.update(1)
    steps.close()

    print(f"  ✅ Diabetes done  | train={X_tr.shape}  test={X_te.shape}")
    del df, X_df, X_sel, X_tr, X_te
    gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
#  3. ADULT INCOME
#  Source : adult.data
#  Task   : Binary classification (0=<=50K, 1=>50K)
#  Issues : '?' in workclass(5.6%), occupation(5.7%), native_country(1.8%)
#           High cardinality in native_country (42 values) → group to US/Other
#           OHE would create many cols → RF importance to trim
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_adult():
    print("\n" + "█"*64)
    print("  ADULT INCOME — Preprocessing + Feature Selection")
    print("█"*64)

    steps = tqdm(total=8, desc="Adult")

    # ── Column names (no header in adult.data) ────────────────────────────
    col_names = [
        "age","workclass","fnlwgt","education","education_num",
        "marital_status","occupation","relationship","race","sex",
        "capital_gain","capital_loss","hours_per_week","native_country","income"
    ]
    df = pd.read_csv(
        RAW / "adult.data",
        header=None, names=col_names,
        na_values=" ?",         # '?' appears with leading space
        skipinitialspace=True
    )
    steps.update(1)

    # ── Clean ─────────────────────────────────────────────────────────────
    # Strip whitespace from all string columns
    str_cols = df.select_dtypes("object").columns.tolist()
    for c in str_cols:
        df[c] = df[c].str.strip()

    # Mode-impute missing cols (confirmed in EDA)
    for col in ["workclass", "occupation", "native_country"]:
        mode_val = df[col].mode()[0]
        n_miss   = df[col].isna().sum()
        df[col].fillna(mode_val, inplace=True)
        print(f"  [Impute] {col}: {n_miss} missing → mode='{mode_val}'")

    # Drop fnlwgt (census sampling weight — not a real predictor)
    df.drop(columns=["fnlwgt"], inplace=True)

    # Group native_country: 42 values → 2 (reduces OHE explosion)
    df["native_country"] = df["native_country"].apply(
        lambda x: "United-States" if x == "United-States" else "Other"
    )
    print("  [Group] native_country → US / Other")

    # Target encoding (handle both adult.data and adult.test period suffixes)
    df["income"] = (
        df["income"].str.replace(".", "", regex=False)
                    .map({"<=50K": 0, ">50K": 1})
                    .astype(np.int8)
    )
    y = df["income"].values
    steps.update(1)

    # ── Encoding ──────────────────────────────────────────────────────────
    num_cols = ["age","education_num","capital_gain","capital_loss","hours_per_week"]
    cat_cols = ["workclass","education","marital_status","occupation",
                "relationship","race","sex","native_country"]

    for c in num_cols:
        df[c] = df[c].astype(np.float32)

    # OHE (drop='first' avoids dummy trap, handle_unknown for safety)
    ohe = OneHotEncoder(
        drop="first", sparse_output=False,
        handle_unknown="ignore", dtype=np.float32
    )
    X_cat = ohe.fit_transform(df[cat_cols])
    X_num = df[num_cols].values.astype(np.float32)
    X     = np.hstack([X_num, X_cat]).astype(np.float32)

    cat_feat_names = list(ohe.get_feature_names_out(cat_cols))
    all_feat_names = num_cols + cat_feat_names
    print(f"  [OHE] {len(num_cols)} numeric + {len(cat_feat_names)} OHE = {len(all_feat_names)} total features")
    steps.update(1)

    # ── Correlation filter (on float32 matrix) ────────────────────────────
    X_df      = pd.DataFrame(X, columns=all_feat_names)
    keep_corr = corr_filter(X_df, CFG["corr_threshold"])
    X_filt    = X_df[keep_corr].values.astype(np.float32)
    feat_filt = keep_corr
    steps.update(1)

    # ── RF feature importance: keep top-25 (avoids memory spike from many OHE cols) ──
    top_feats, top_idx = rf_importance(
        X_filt, y, feat_filt, top_k=25, task="clf"
    )
    X_sel = X_filt[:, top_idx].astype(np.float32)
    steps.update(1)

    # ── Split ─────────────────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y,
        test_size=CFG["test_size"],
        random_state=CFG["random_state"],
        stratify=y
    )
    print_class_dist(y_tr, y_te)
    steps.update(1)

    # ── Scale numeric portion (OHE cols already 0/1, no need to scale) ───
    # Identify which of top_feats are numeric
    num_mask = np.array([f in num_cols for f in top_feats])
    num_sel_idx = np.where(num_mask)[0]

    scaler = StandardScaler()
    if len(num_sel_idx):
        X_tr[:, num_sel_idx] = scaler.fit_transform(X_tr[:, num_sel_idx]).astype(np.float32)
        X_te[:, num_sel_idx] = scaler.transform(X_te[:, num_sel_idx]).astype(np.float32)
    steps.update(1)

    # ── Save ──────────────────────────────────────────────────────────────
    save_artifacts("adult", X_tr, X_te, y_tr, y_te, top_feats)
    joblib.dump(scaler,      MDL / "scaler_adult.pkl")
    joblib.dump(ohe,         MDL / "encoder_adult.pkl")
    joblib.dump(num_cols,    MDL / "adult_num_cols.pkl")
    joblib.dump(cat_cols,    MDL / "adult_cat_cols.pkl")
    joblib.dump(top_feats,   MDL / "adult_selected_features.pkl")
    joblib.dump(num_sel_idx, MDL / "adult_num_sel_idx.pkl")
    steps.update(1)
    steps.close()

    print(f"  ✅ Adult done  | train={X_tr.shape}  test={X_te.shape}")
    del df, X_df, X, X_filt, X_sel, X_tr, X_te
    gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
#  4. INSURANCE (MEDICAL COST)
#  Source : insurance.csv
#  Task   : Regression — predict medical charges
#  Issues : 1 duplicate (dropped), target right-skewed (skew=1.515)
#           → log1p(charges) normalises it (skew → -0.09)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_insurance():
    print("\n" + "█"*64)
    print("  INSURANCE — Preprocessing + Feature Selection")
    print("█"*64)

    steps = tqdm(total=7, desc="Insurance")

    # ── Load ──────────────────────────────────────────────────────────────
    df = pd.read_csv(RAW / "insurance.csv")
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"  [Dedup] {n_before - len(df)} duplicate(s) removed → {len(df)} rows")
    steps.update(1)

    # ── Log1p target (EDA confirmed skewness=1.515) ───────────────────────
    y_raw  = df["charges"].values.astype(np.float32)   # keep for inverse transform
    y_log  = np.log1p(y_raw).astype(np.float32)
    print(f"  [Target] log1p applied: skew {pd.Series(y_raw).skew():.3f} → {pd.Series(y_log).skew():.3f}")
    steps.update(1)

    # ── Encode categoricals ───────────────────────────────────────────────
    num_cols = ["age", "bmi", "children"]
    cat_cols = ["sex", "smoker", "region"]

    for c in num_cols:
        df[c] = df[c].astype(np.float32)

    ohe   = OneHotEncoder(drop="first", sparse_output=False,
                          handle_unknown="ignore", dtype=np.float32)
    X_cat = ohe.fit_transform(df[cat_cols])
    X_num = df[num_cols].values.astype(np.float32)
    X     = np.hstack([X_num, X_cat]).astype(np.float32)

    cat_feat_names = list(ohe.get_feature_names_out(cat_cols))
    all_feat_names = num_cols + cat_feat_names
    print(f"  [Features] {all_feat_names}")
    steps.update(1)

    # ── RF importance for regression (small dataset, use all features) ────
    # Insurance has only 7 features after OHE → keep all, just rank them
    top_feats, top_idx = rf_importance(
        X, y_log, all_feat_names, top_k=len(all_feat_names), task="reg"
    )
    X_sel = X[:, top_idx].astype(np.float32)
    steps.update(1)

    # ── Split (no stratify for regression) ───────────────────────────────
    # Use indices to also split y_raw for evaluation in original scale
    idx = np.arange(len(X_sel))
    idx_tr, idx_te = train_test_split(
        idx,
        test_size=CFG["test_size"],
        random_state=CFG["random_state"]
    )
    X_tr, X_te   = X_sel[idx_tr], X_sel[idx_te]
    y_tr, y_te   = y_log[idx_tr], y_log[idx_te]
    y_raw_te     = y_raw[idx_te]   # saved for MAE/RMSE in original $
    print(f"  [Target] Train range: [{y_tr.min():.2f}, {y_tr.max():.2f}] (log scale)")
    steps.update(1)

    # ── Scale numeric columns only ────────────────────────────────────────
    num_mask    = np.array([f in num_cols for f in top_feats])
    num_sel_idx = np.where(num_mask)[0]

    scaler = StandardScaler()
    X_tr[:, num_sel_idx] = scaler.fit_transform(X_tr[:, num_sel_idx]).astype(np.float32)
    X_te[:, num_sel_idx] = scaler.transform(X_te[:, num_sel_idx]).astype(np.float32)
    steps.update(1)

    # ── Save ──────────────────────────────────────────────────────────────
    save_artifacts("insurance", X_tr, X_te, y_tr, y_te, top_feats)
    np.save(PROC / "insurance_y_raw_test.npy", y_raw_te)   # for $ evaluation
    joblib.dump(scaler,      MDL / "scaler_insurance.pkl")
    joblib.dump(ohe,         MDL / "encoder_insurance.pkl")
    joblib.dump(num_cols,    MDL / "insurance_num_cols.pkl")
    joblib.dump(cat_cols,    MDL / "insurance_cat_cols.pkl")
    joblib.dump(top_feats,   MDL / "insurance_selected_features.pkl")
    joblib.dump(num_sel_idx, MDL / "insurance_num_sel_idx.pkl")
    steps.update(1)
    steps.close()

    print(f"  ✅ Insurance done  | train={X_tr.shape}  test={X_te.shape}")
    del df, X, X_sel, X_tr, X_te
    gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
#  5. COIL 2000
#  Source : ticdata2000.txt
#  Task   : Unsupervised clustering (KMeans)
#  Issues : 85 features → correlation filter → top-20 → PCA(95%)
#           15.7:1 imbalance in CARAVAN col (kept only as reference label)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_coil():
    print("\n" + "█"*64)
    print("  COIL 2000 — Preprocessing + Feature Selection")
    print("█"*64)

    steps = tqdm(total=7, desc="COIL")

    # ── Load (tab-separated, no header) ──────────────────────────────────
    df = pd.read_csv(RAW / "ticdata2000.txt", sep="\t", header=None)
    # 86 columns: V1…V85 = features, V86 = CARAVAN (target — for reference only)
    feat_names = [f"V{i}" for i in range(1, 86)]
    df.columns = feat_names + ["CARAVAN"]
    print(f"  [Load] {df.shape[0]} rows × {df.shape[1]} cols")
    steps.update(1)

    # ── Dtype: all values 0–41, safe in int8 (verified in EDA) ───────────
    for c in tqdm(df.columns, desc="  cast int8", leave=False):
        df[c] = df[c].astype(np.int8)
    print(f"  [RAM] {df.memory_usage(deep=True).sum()/1e6:.2f} MB after int8 cast")
    steps.update(1)

    # ── Separate label (reference) from features ──────────────────────────
    y_ref = df["CARAVAN"].values     # kept only for cluster profiling later
    X_df  = df[feat_names].astype(np.float32)

    # ── Correlation filter (85 → ? features) ─────────────────────────────
    keep_corr = corr_filter(X_df, CFG["corr_threshold"])
    X_df      = X_df[keep_corr]
    print(f"  [CorrFilter] {len(feat_names)} → {len(keep_corr)} features")
    steps.update(1)

    # ── RF importance against CARAVAN label → top-20 ──────────────────────
    #   We use CARAVAN as a proxy signal for RF to rank features
    #   (not training a classifier — just using importances for selection)
    top_feats, top_idx = rf_importance(
        X_df.values, y_ref, list(X_df.columns),
        top_k=CFG["coil_top_k"], task="clf"
    )
    X_sel = X_df[top_feats].values.astype(np.float32)
    print(f"  [Select] {len(keep_corr)} → {len(top_feats)} features kept")
    steps.update(1)

    # ── Scale ─────────────────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_sel).astype(np.float32)
    steps.update(1)

    # ── PCA: retain 95% variance ──────────────────────────────────────────
    pca   = PCA(n_components=CFG["pca_variance"], random_state=CFG["random_state"])
    X_pca = pca.fit_transform(X_scaled).astype(np.float32)
    n_comp     = pca.n_components_
    var_retain = pca.explained_variance_ratio_.sum()
    print(f"  [PCA] {len(top_feats)} → {n_comp} components  |  Var retained: {var_retain:.4f}")
    steps.update(1)

    # ── Save (no train/test split — clustering is unsupervised) ───────────
    np.savez_compressed(PROC / "coil_pca.npz",    X=X_pca,    y=y_ref)
    np.savez_compressed(PROC / "coil_scaled.npz", X=X_scaled)   # for hierarchical
    joblib.dump(scaler,    MDL / "scaler_coil.pkl")
    joblib.dump(pca,       MDL / "pca_coil.pkl")
    joblib.dump(top_feats, MDL / "coil_selected_features.pkl")
    with open(PROC / "coil_features.json", "w") as f:
        json.dump(top_feats, f, indent=2)
    steps.update(1)
    steps.close()

    print(f"  ✅ COIL done  | X_pca={X_pca.shape}  (ready for KMeans)")
    del df, X_df, X_sel, X_scaled, X_pca
    gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_all():
    print("\n" + "═"*64)
    print("  PHASE 2 — Preprocessing + Feature Selection")
    print("  AI Health & Socio-Economic Risk Prediction System")
    print(f"  Config: test_size={CFG['test_size']}  seed={CFG['random_state']}")
    print(f"          diabetes_sample={CFG['diabetes_sample']:,}")
    print(f"          corr_threshold={CFG['corr_threshold']}  coil_top_k={CFG['coil_top_k']}")
    print("═"*64)

    pipeline = [
        ("Heart Disease",  preprocess_heart),
        ("CDC Diabetes",   preprocess_diabetes),
        ("Adult Income",   preprocess_adult),
        ("Insurance Cost", preprocess_insurance),
        ("COIL 2000",      preprocess_coil),
    ]

    total_start = time.time()
    results     = {}

    for name, fn in pipeline:
        t0 = time.time()
        fn()
        results[name] = round(time.time() - t0, 1)
        gc.collect()

    # ── Final summary ─────────────────────────────────────────────────────
    print("\n" + "═"*64)
    print("  PHASE 2 — COMPLETE SUMMARY")
    print("═"*64)
    print(f"  {'Dataset':<22} {'Time':>6}   {'Processed files'}")
    print(f"  {'-'*22} {'-'*6}   {'-'*30}")
    file_map = {
        "Heart Disease"  : "heart_train/test.npz  + scaler_heart.pkl",
        "CDC Diabetes"   : "diabetes_train/test.npz + scaler_diabetes.pkl",
        "Adult Income"   : "adult_train/test.npz  + scaler/encoder_adult.pkl",
        "Insurance Cost" : "insurance_train/test.npz + y_raw_test.npy",
        "COIL 2000"      : "coil_pca.npz + scaler_coil.pkl + pca_coil.pkl",
    }
    for name, elapsed in results.items():
        print(f"  ✅ {name:<22} {elapsed:>5.1f}s   {file_map[name]}")

    print(f"\n  Total elapsed: {time.time() - total_start:.1f}s")
    print(f"  Splits  → data/processed/")
    print(f"  Models  → models/")
    print(f"\n  ▶  Next: python phase3_models.py")
    print("═"*64)


if __name__ == "__main__":
    run_all()
