"""
eda/eda_diabetes.py
===================
EDA for CDC Diabetes Health Indicators (BRFSS 2015) dataset.
  - 253,680 rows x 22 columns
  - Target: Diabetes_binary (0 = no diabetes, 1 = diabetes/prediabetes)
  - Severely imbalanced: ~86% negative class
  - LARGEST dataset — dtype optimization is critical here

Hardware target: i5-11th Gen / 8GB RAM
  Strategy: Cast to float32 immediately → drops from ~43MB to ~22MB
"""

import os
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DIABETES_FILE, PLOTS_DIR, DTYPE_FLOAT, CV_FOLDS_LARGE

# ── Column reference ──────────────────────────────────────────────────────────
# All 22 columns — most are binary (0/1) except BMI, MentHlth, PhysHlth, Age
BINARY_COLS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"
]
CONTINUOUS_COLS = ["BMI", "MentHlth", "PhysHlth"]
ORDINAL_COLS    = ["GenHlth", "Age", "Education", "Income"]
TARGET_COL      = "Diabetes_binary"

# ── Loader ────────────────────────────────────────────────────────────────────

def load_diabetes_data(filepath: str = DIABETES_FILE) -> pd.DataFrame:
    """
    Load CDC Diabetes dataset with aggressive dtype optimization.
    Binary columns → int8, continuous → float32.
    Reduces RAM from ~43MB (float64) to ~22MB (mixed int8/float32).
    """
    print("[Diabetes] Loading dataset (253k rows — may take a moment)...")

    # Read with float64 first (pandas default), then cast
    df = pd.read_csv(filepath)

    print(f"[Diabetes] Raw RAM: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
    print("[Diabetes] Optimizing dtypes...")

    all_cols = BINARY_COLS + ORDINAL_COLS + [TARGET_COL]
    with tqdm(df.columns, desc="  Casting columns", ncols=70) as pbar:
        for col in pbar:
            if col == TARGET_COL:
                df[col] = df[col].astype("int8")
            elif col in BINARY_COLS:
                df[col] = df[col].astype("int8")
            elif col in CONTINUOUS_COLS:
                df[col] = df[col].astype(DTYPE_FLOAT)
            elif col in ORDINAL_COLS:
                df[col] = df[col].astype("int8")  # Max value is 13 — fits int8

    optimized_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
    print(f"[Diabetes] Optimized RAM: {optimized_mb:.1f} MB")
    print(f"[Diabetes] Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols\n")
    return df

# ── EDA Functions ─────────────────────────────────────────────────────────────

def diabetes_basic_info(df: pd.DataFrame) -> None:
    """Print shape, dtypes, and sample rows."""
    print("=" * 60)
    print("CDC DIABETES — BASIC INFO")
    print("=" * 60)
    print(f"  Shape         : {df.shape}")
    print(f"  Columns       : {df.columns.tolist()}")
    print(f"\n  Dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  First 3 rows:\n{df.head(3).to_string()}")
    print()


def diabetes_missing_values(df: pd.DataFrame) -> None:
    """Check for missing values — expected: none."""
    print("=" * 60)
    print("CDC DIABETES — MISSING VALUES")
    print("=" * 60)
    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing == 0:
        print("  ✅ No missing values found.\n")
    else:
        print(missing[missing > 0].to_string())
        print(f"\n  Total missing: {total_missing}\n")


def diabetes_class_distribution(df: pd.DataFrame) -> None:
    """
    Show class imbalance — critical for modeling decisions.
    Expected: ~86% class 0, ~14% class 1.
    """
    print("=" * 60)
    print("CDC DIABETES — CLASS DISTRIBUTION (imbalance check)")
    print("=" * 60)
    counts = df[TARGET_COL].value_counts().sort_index()
    total  = len(df)
    labels = {0: "No Diabetes", 1: "Diabetes/Prediabetes"}

    for cls, count in counts.items():
        bar = "█" * int(count / total * 40)
        pct = count / total * 100
        print(f"  {cls} ({labels[cls]:20s}): {count:7,} ({pct:.1f}%)  {bar}")

    ratio = counts[0] / counts[1]
    print(f"\n  ⚠️  Class imbalance ratio: {ratio:.1f}:1")
    print(f"  → Strategy: class_weight='balanced' in all classifiers")
    print(f"  → CV Folds: {CV_FOLDS_LARGE} (large dataset)")
    print()


def diabetes_statistical_summary(df: pd.DataFrame) -> None:
    """Summary stats for continuous features only."""
    print("=" * 60)
    print("CDC DIABETES — STATISTICAL SUMMARY (continuous cols)")
    print("=" * 60)
    print(df[CONTINUOUS_COLS].describe().round(3).to_string())
    print()


def diabetes_binary_feature_summary(df: pd.DataFrame) -> None:
    """
    Show prevalence (% of 1s) for all binary features.
    High prevalence features are often correlated with target.
    """
    print("=" * 60)
    print("CDC DIABETES — BINARY FEATURE PREVALENCE (% with value=1)")
    print("=" * 60)
    prevalence = (
        df[BINARY_COLS]
        .mean()
        .mul(100)
        .round(1)
        .sort_values(ascending=False)
    )
    for feat, pct in prevalence.items():
        bar = "▓" * int(pct / 2.5)
        print(f"  {feat:<22}: {pct:5.1f}%  {bar}")
    print()


def diabetes_target_correlation(df: pd.DataFrame) -> None:
    """Correlation of all features with diabetes target."""
    print("=" * 60)
    print("CDC DIABETES — FEATURE CORRELATION WITH TARGET")
    print("=" * 60)
    # Cast to float32 for correlation computation
    df_float = df.astype("float32")
    corr = (
        df_float.corr()[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=abs, ascending=False)
        .round(3)
    )
    for feature, val in corr.items():
        direction = "▲" if val > 0 else "▼"
        print(f"  {feature:<22}: {val:+.3f}  {direction}")
    print()
    del df_float
    gc.collect()


def diabetes_correlation_heatmap(df: pd.DataFrame, save_dir: str = PLOTS_DIR) -> None:
    """
    Lightweight correlation heatmap.
    Subsamples to 5000 rows for speed — result is statistically equivalent
    on a dataset of 253k rows.
    """
    print("[Diabetes] Generating correlation heatmap (5k sample for speed)...")

    sample = df.sample(n=5000, random_state=42).astype("float32")
    corr   = sample.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("CDC Diabetes — Correlation Matrix (n=5,000 sample)", pad=20, fontsize=10)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "diabetes_correlation.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved → {out_path}\n")
    del sample, corr
    gc.collect()


def diabetes_class_wise_means(df: pd.DataFrame) -> None:
    """Mean of selected features per target class."""
    print("=" * 60)
    print("CDC DIABETES — MEAN VALUES BY CLASS")
    print("=" * 60)
    key_cols = ["BMI", "Age", "GenHlth", "HighBP", "PhysActivity", "Smoker"]
    means = df.groupby(TARGET_COL)[key_cols].mean().round(3)
    print(means.to_string())
    print()


def run_diabetes_eda(filepath: str = DIABETES_FILE) -> pd.DataFrame:
    """
    Run full EDA for CDC Diabetes dataset.
    Returns the dtype-optimized DataFrame.
    """
    print("\n" + "█" * 60)
    print("  PHASE 1 — EDA: CDC DIABETES DATASET")
    print("█" * 60 + "\n")

    df = load_diabetes_data(filepath)

    steps = [
        ("Basic info",            lambda: diabetes_basic_info(df)),
        ("Missing values",        lambda: diabetes_missing_values(df)),
        ("Class distribution",    lambda: diabetes_class_distribution(df)),
        ("Statistical summary",   lambda: diabetes_statistical_summary(df)),
        ("Binary prevalence",     lambda: diabetes_binary_feature_summary(df)),
        ("Target correlation",    lambda: diabetes_target_correlation(df)),
        ("Class-wise means",      lambda: diabetes_class_wise_means(df)),
    ]

    with tqdm(steps, desc="Diabetes EDA steps", ncols=70) as pbar:
        for name, fn in pbar:
            pbar.set_postfix_str(name)
            fn()

    diabetes_correlation_heatmap(df)

    print("[Diabetes] EDA complete.\n")
    return df


if __name__ == "__main__":
    df = run_diabetes_eda()
