"""
eda/eda_heart.py
================
EDA for Heart Disease (Cleveland) dataset.
  - 303 rows x 14 columns
  - Target: num (0 = no disease, 1-4 = disease severity → binarized)
  - 6 missing values in columns: ca, thal

Hardware target: i5-11th Gen / 8GB RAM
"""

import os
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # Non-interactive backend — no display needed
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add project root to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import HEART_FILE, PLOTS_DIR, DTYPE_FLOAT

# ── Column names (Cleveland dataset has no header row) ────────────────────────
HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# Continuous features (will be cast to float32)
CONTINUOUS_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# ── Loader ────────────────────────────────────────────────────────────────────

def load_heart_data(filepath: str = HEART_FILE) -> pd.DataFrame:
    """
    Load Cleveland heart disease data.
    Applies dtype optimization immediately on load.
    Returns DataFrame with binary target (0 = healthy, 1 = disease).
    """
    print("[Heart] Loading dataset...")

    df = pd.read_csv(
        filepath,
        header=None,
        names=HEART_COLUMNS,
        na_values="?"          # '?' marks missing values in this dataset
    )

    # ── Dtype optimization (saves ~40% RAM) ───────────────────────────────────
    print("[Heart] Optimizing dtypes...")
    with tqdm(HEART_COLUMNS, desc="  Casting columns", ncols=70) as pbar:
        for col in pbar:
            if col == "target":
                continue
            if col in CONTINUOUS_COLS:
                df[col] = df[col].astype(DTYPE_FLOAT)
            else:
                # Binary / small integer columns → int8 where possible
                df[col] = pd.to_numeric(df[col], errors="coerce")
                if df[col].dropna().between(-128, 127).all():
                    df[col] = df[col].astype("Int8")   # Nullable int8

    # ── Binarize target: 0 = no disease, 1 = disease (any severity) ──────────
    df["target"] = (df["target"] > 0).astype("int8")

    print(f"[Heart] Loaded: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"[Heart] RAM usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB\n")
    return df

# ── EDA Functions ─────────────────────────────────────────────────────────────

def heart_basic_info(df: pd.DataFrame) -> None:
    """Print shape, dtypes, and first 5 rows."""
    print("=" * 60)
    print("HEART DISEASE — BASIC INFO")
    print("=" * 60)
    print(f"  Shape         : {df.shape}")
    print(f"  Columns       : {df.columns.tolist()}")
    print(f"\n  Dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  First 5 rows:\n{df.head().to_string()}")
    print()


def heart_missing_values(df: pd.DataFrame) -> None:
    """Report missing values per column."""
    print("=" * 60)
    print("HEART DISEASE — MISSING VALUES")
    print("=" * 60)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": missing_pct
    })
    report = report[report["Missing Count"] > 0]

    if report.empty:
        print("  No missing values found.\n")
    else:
        print(report.to_string())
        print(f"\n  Total missing cells: {missing.sum()}\n")


def heart_class_distribution(df: pd.DataFrame) -> None:
    """Show binary target class distribution."""
    print("=" * 60)
    print("HEART DISEASE — CLASS DISTRIBUTION")
    print("=" * 60)
    counts = df["target"].value_counts().sort_index()
    total = len(df)
    for cls, count in counts.items():
        label = "No Disease" if cls == 0 else "Disease"
        bar = "█" * int(count / total * 40)
        print(f"  {cls} ({label:10s}): {count:4d} ({count/total*100:.1f}%)  {bar}")
    print()


def heart_statistical_summary(df: pd.DataFrame) -> None:
    """Print descriptive statistics for continuous columns."""
    print("=" * 60)
    print("HEART DISEASE — STATISTICAL SUMMARY (continuous cols)")
    print("=" * 60)
    print(df[CONTINUOUS_COLS].describe().round(3).to_string())
    print()


def heart_correlation_heatmap(df: pd.DataFrame, save_dir: str = PLOTS_DIR) -> None:
    """
    Plot and save a lightweight correlation heatmap.
    Uses matshow (lightweight) instead of seaborn heatmap.
    """
    print("[Heart] Generating correlation heatmap...")

    # Encode for correlation: drop missing, use numeric only
    df_enc = df.copy()
    df_enc = df_enc.fillna(df_enc.median(numeric_only=True))
    corr = df_enc.corr(numeric_only=True).astype("float32")

    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Heart Disease — Correlation Matrix", pad=20, fontsize=11)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "heart_correlation.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved → {out_path}\n")
    del df_enc, corr
    gc.collect()


def heart_target_correlation(df: pd.DataFrame) -> None:
    """Print correlation of each feature with the target variable."""
    print("=" * 60)
    print("HEART DISEASE — FEATURE CORRELATION WITH TARGET")
    print("=" * 60)
    df_enc = df.fillna(df.median(numeric_only=True))
    corr_target = (
        df_enc.corr(numeric_only=True)["target"]
        .drop("target")
        .sort_values(key=abs, ascending=False)
        .round(3)
    )
    for feature, val in corr_target.items():
        direction = "▲" if val > 0 else "▼"
        print(f"  {feature:<12}: {val:+.3f}  {direction}")
    print()
    del df_enc
    gc.collect()


def heart_class_wise_means(df: pd.DataFrame) -> None:
    """Show mean of continuous features grouped by target class."""
    print("=" * 60)
    print("HEART DISEASE — MEAN VALUES BY CLASS (0=No Disease, 1=Disease)")
    print("=" * 60)
    means = df.groupby("target")[CONTINUOUS_COLS].mean().round(2)
    print(means.to_string())
    print()


def run_heart_eda(filepath: str = HEART_FILE) -> pd.DataFrame:
    """
    Run full EDA for Heart Disease dataset.
    Returns the cleaned DataFrame for downstream use.
    """
    print("\n" + "█" * 60)
    print("  PHASE 1 — EDA: HEART DISEASE DATASET")
    print("█" * 60 + "\n")

    df = load_heart_data(filepath)

    with tqdm(total=6, desc="Heart EDA steps", ncols=70) as pbar:
        heart_basic_info(df);              pbar.update(1)
        heart_missing_values(df);          pbar.update(1)
        heart_class_distribution(df);      pbar.update(1)
        heart_statistical_summary(df);     pbar.update(1)
        heart_target_correlation(df);      pbar.update(1)
        heart_class_wise_means(df);        pbar.update(1)

    heart_correlation_heatmap(df)

    print("[Heart] EDA complete.\n")
    return df


if __name__ == "__main__":
    df = run_heart_eda()
