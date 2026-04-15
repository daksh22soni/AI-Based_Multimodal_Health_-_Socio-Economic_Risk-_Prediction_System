"""
eda/eda_adult.py
================
EDA for Adult Income (Census) dataset.
  - 32,561 rows x 15 columns
  - Target: income (<=50K or >50K → binarized)
  - Missing values: '?' in workclass, occupation, native_country
  - Class imbalance: ~76% <=50K, ~24% >50K

Hardware target: i5-11th Gen / 8GB RAM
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
from utils.config import ADULT_FILE, PLOTS_DIR, DTYPE_FLOAT

# ── Column definitions ────────────────────────────────────────────────────────
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income"
]

CONTINUOUS_COLS  = ["age", "fnlwgt", "education_num",
                    "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL_COLS = ["workclass", "education", "marital_status",
                    "occupation", "relationship", "race",
                    "sex", "native_country"]
TARGET_COL       = "income"

# Columns known to contain '?' as missing marker
MISSING_MARKER_COLS = ["workclass", "occupation", "native_country"]

# ── Loader ────────────────────────────────────────────────────────────────────

def load_adult_data(filepath: str = ADULT_FILE) -> pd.DataFrame:
    """
    Load Adult Income dataset.
    - Strips whitespace from string columns (dataset has leading spaces)
    - Replaces '?' with NaN
    - Casts continuous cols to float32
    - Binarizes income target: 0 = <=50K, 1 = >50K
    """
    print("[Adult] Loading dataset...")

    df = pd.read_csv(
        filepath,
        header=None,
        names=ADULT_COLUMNS,
        sep=",",
        skipinitialspace=True,   # Strip leading spaces after comma
        na_values="?"            # '?' → NaN
    )

    # Strip whitespace from all string columns
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    print("[Adult] Optimizing dtypes...")
    with tqdm(ADULT_COLUMNS, desc="  Casting columns", ncols=70) as pbar:
        for col in pbar:
            if col == TARGET_COL:
                continue
            elif col in CONTINUOUS_COLS:
                df[col] = df[col].astype(DTYPE_FLOAT)
            elif col in CATEGORICAL_COLS:
                df[col] = df[col].astype("category")

    # Binarize target
    df[TARGET_COL] = (df[TARGET_COL].str.contains(">50K")).astype("int8")

    print(f"[Adult] Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"[Adult] RAM usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB\n")
    return df

# ── EDA Functions ─────────────────────────────────────────────────────────────

def adult_basic_info(df: pd.DataFrame) -> None:
    """Print shape, dtypes, and first 5 rows."""
    print("=" * 60)
    print("ADULT INCOME — BASIC INFO")
    print("=" * 60)
    print(f"  Shape         : {df.shape}")
    print(f"  Columns       : {df.columns.tolist()}")
    print(f"\n  Dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  First 5 rows:\n{df.head().to_string()}")
    print()


def adult_missing_values(df: pd.DataFrame) -> None:
    """
    Report missing values.
    Known missing: workclass (1,836), occupation (1,843), native_country (583).
    """
    print("=" * 60)
    print("ADULT INCOME — MISSING VALUES")
    print("=" * 60)
    missing     = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({
        "Missing Count": missing,
        "Missing %"    : missing_pct
    })
    report = report[report["Missing Count"] > 0]

    if report.empty:
        print("  No missing values.\n")
    else:
        print(report.to_string())
        print(f"\n  → Strategy: Impute with mode (most frequent) per column")
        print(f"  → Alternative: Treat '?' as its own category\n")


def adult_class_distribution(df: pd.DataFrame) -> None:
    """Class distribution with imbalance ratio."""
    print("=" * 60)
    print("ADULT INCOME — CLASS DISTRIBUTION")
    print("=" * 60)
    counts = df[TARGET_COL].value_counts().sort_index()
    total  = len(df)
    labels = {0: "<=50K", 1: ">50K"}

    for cls, count in counts.items():
        bar = "█" * int(count / total * 40)
        pct = count / total * 100
        print(f"  {cls} ({labels[cls]:6s}): {count:6,} ({pct:.1f}%)  {bar}")

    ratio = counts[0] / counts[1]
    print(f"\n  Imbalance ratio: {ratio:.1f}:1")
    print(f"  → Strategy: class_weight='balanced'\n")


def adult_categorical_summary(df: pd.DataFrame) -> None:
    """Top value counts for each categorical column."""
    print("=" * 60)
    print("ADULT INCOME — CATEGORICAL COLUMN SUMMARIES")
    print("=" * 60)
    for col in CATEGORICAL_COLS:
        top = df[col].value_counts().head(5)
        print(f"\n  {col} (top 5):")
        for val, cnt in top.items():
            bar = "▓" * int(cnt / len(df) * 60)
            print(f"    {str(val):<30}: {cnt:5,}  {bar}")
    print()


def adult_statistical_summary(df: pd.DataFrame) -> None:
    """Summary stats for continuous columns."""
    print("=" * 60)
    print("ADULT INCOME — STATISTICAL SUMMARY (continuous cols)")
    print("=" * 60)
    print(df[CONTINUOUS_COLS].describe().round(2).to_string())
    print()


def adult_income_by_category(df: pd.DataFrame) -> None:
    """Income rate (% earning >50K) for key categorical columns."""
    print("=" * 60)
    print("ADULT INCOME — INCOME RATE BY CATEGORY")
    print("=" * 60)
    for col in ["education", "sex", "race", "marital_status"]:
        print(f"\n  % earning >50K by {col}:")
        rate = (
            df.groupby(col, observed=True)[TARGET_COL]
            .mean()
            .mul(100)
            .round(1)
            .sort_values(ascending=False)
        )
        for val, pct in rate.items():
            bar = "▓" * int(pct / 2.5)
            print(f"    {str(val):<30}: {pct:5.1f}%  {bar}")
    print()


def adult_correlation_heatmap(df: pd.DataFrame, save_dir: str = PLOTS_DIR) -> None:
    """Correlation heatmap for numeric columns only."""
    print("[Adult] Generating correlation heatmap...")

    num_df = df[CONTINUOUS_COLS + [TARGET_COL]].astype("float32")
    corr   = num_df.corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    cax = ax.matshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Adult Income — Numeric Correlation", pad=20, fontsize=11)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "adult_correlation.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved → {out_path}\n")
    del num_df, corr
    gc.collect()


def run_adult_eda(filepath: str = ADULT_FILE) -> pd.DataFrame:
    """Run full EDA for Adult Income dataset."""
    print("\n" + "█" * 60)
    print("  PHASE 1 — EDA: ADULT INCOME DATASET")
    print("█" * 60 + "\n")

    df = load_adult_data(filepath)

    steps = [
        ("Basic info",            lambda: adult_basic_info(df)),
        ("Missing values",        lambda: adult_missing_values(df)),
        ("Class distribution",    lambda: adult_class_distribution(df)),
        ("Statistical summary",   lambda: adult_statistical_summary(df)),
        ("Categorical summary",   lambda: adult_categorical_summary(df)),
        ("Income by category",    lambda: adult_income_by_category(df)),
    ]

    with tqdm(steps, desc="Adult EDA steps", ncols=70) as pbar:
        for name, fn in pbar:
            pbar.set_postfix_str(name)
            fn()

    adult_correlation_heatmap(df)

    print("[Adult] EDA complete.\n")
    return df


if __name__ == "__main__":
    df = run_adult_eda()
