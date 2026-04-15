"""
eda/eda_insurance.py
====================
EDA for Medical Cost Personal (Insurance) dataset.
  - 1,338 rows x 7 columns (1 duplicate → 1,337 usable)
  - Target: charges (float, regression)
  - Key insight: smoker dominates predictions (corr = 0.787)
  - Target is right-skewed → log1p transform needed for linear models

Hardware target: i5-11th Gen / 8GB RAM (dataset is tiny — no special handling)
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
from utils.config import INSURANCE_FILE, PLOTS_DIR, DTYPE_FLOAT

CONTINUOUS_COLS  = ["age", "bmi", "children"]
CATEGORICAL_COLS = ["sex", "smoker", "region"]
TARGET_COL       = "charges"

# ── Loader ────────────────────────────────────────────────────────────────────

def load_insurance_data(filepath: str = INSURANCE_FILE) -> pd.DataFrame:
    """
    Load Insurance dataset.
    - Drops 1 duplicate row
    - Casts numeric cols to float32
    - Categorical columns kept as 'category' dtype (encoding in Phase 2)
    """
    print("[Insurance] Loading dataset...")

    df = pd.read_csv(filepath)

    # Drop duplicate
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"[Insurance] Dropped {n_dropped} duplicate row(s).")

    print("[Insurance] Optimizing dtypes...")
    with tqdm(df.columns, desc="  Casting columns", ncols=70) as pbar:
        for col in pbar:
            if col in CONTINUOUS_COLS + [TARGET_COL]:
                df[col] = df[col].astype(DTYPE_FLOAT)
            elif col in CATEGORICAL_COLS:
                df[col] = df[col].astype("category")

    print(f"[Insurance] Loaded: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"[Insurance] RAM usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB\n")
    return df

# ── EDA Functions ─────────────────────────────────────────────────────────────

def insurance_basic_info(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("INSURANCE — BASIC INFO")
    print("=" * 60)
    print(f"  Shape    : {df.shape}")
    print(f"  Columns  : {df.columns.tolist()}")
    print(f"\n  Dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  First 5 rows:\n{df.head().to_string()}")
    print()


def insurance_missing_values(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("INSURANCE — MISSING VALUES")
    print("=" * 60)
    missing = df.isnull().sum().sum()
    if missing == 0:
        print("  ✅ No missing values.\n")
    else:
        print(df.isnull().sum().to_string())
        print()


def insurance_target_distribution(df: pd.DataFrame) -> None:
    """
    Analyze the target (charges).
    Key: right-skewed distribution → log1p transform required for LR.
    """
    print("=" * 60)
    print("INSURANCE — TARGET (charges) DISTRIBUTION")
    print("=" * 60)
    charges = df[TARGET_COL]

    print(f"  Min     : ${charges.min():>10,.2f}")
    print(f"  Max     : ${charges.max():>10,.2f}")
    print(f"  Mean    : ${charges.mean():>10,.2f}")
    print(f"  Median  : ${charges.median():>10,.2f}")
    print(f"  Std     : ${charges.std():>10,.2f}")
    print(f"  Skewness: {charges.skew():>10.3f}  (>1 = right-skewed)")

    log_skew = np.log1p(charges).skew()
    print(f"\n  log1p(charges) skewness: {log_skew:.3f}  (near 0 = normalized)")
    print(f"  → Apply log1p() transform before Linear/Ridge Regression\n")


def insurance_categorical_summary(df: pd.DataFrame) -> None:
    """Value counts and mean charges per category."""
    print("=" * 60)
    print("INSURANCE — CATEGORICAL COLUMNS SUMMARY")
    print("=" * 60)
    for col in CATEGORICAL_COLS:
        print(f"\n  {col}:")
        grp = df.groupby(col, observed=True)[TARGET_COL].agg(
            count="count",
            mean_charge="mean"
        ).round(2)
        grp["mean_charge"] = grp["mean_charge"].map("${:,.2f}".format)
        print(grp.to_string())
    print()


def insurance_smoker_impact(df: pd.DataFrame) -> None:
    """Highlight the massive impact of smoking on charges."""
    print("=" * 60)
    print("INSURANCE — SMOKER IMPACT ON CHARGES")
    print("=" * 60)
    smoker_mean    = df[df["smoker"] == "yes"][TARGET_COL].mean()
    nonsmoker_mean = df[df["smoker"] == "no"][TARGET_COL].mean()
    ratio          = smoker_mean / nonsmoker_mean

    print(f"  Smoker avg charge    : ${smoker_mean:>10,.2f}")
    print(f"  Non-smoker avg charge: ${nonsmoker_mean:>10,.2f}")
    print(f"  Multiplier           : {ratio:.2f}x higher for smokers")
    print(f"\n  ⚠️  Smoker is the dominant feature (correlation = 0.787)")
    print(f"  → This feature feeds both the insurance model AND diabetes model\n")


def insurance_correlation(df: pd.DataFrame) -> None:
    """Correlation of numeric features with charges."""
    print("=" * 60)
    print("INSURANCE — FEATURE CORRELATION WITH CHARGES")
    print("=" * 60)
    df_enc = df.copy()
    df_enc["sex"]    = (df_enc["sex"]    == "male").astype("float32")
    df_enc["smoker"] = (df_enc["smoker"] == "yes").astype("float32")
    df_enc["region"] = df_enc["region"].cat.codes.astype("float32")

    corr = (
        df_enc.select_dtypes(include="number")
        .corr()[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=abs, ascending=False)
        .round(3)
    )
    for feat, val in corr.items():
        direction = "▲" if val > 0 else "▼"
        print(f"  {feat:<15}: {val:+.3f}  {direction}")
    print()
    del df_enc
    gc.collect()


def insurance_bmi_categories(df: pd.DataFrame) -> None:
    """BMI category distribution and mean charges per category."""
    print("=" * 60)
    print("INSURANCE — BMI CATEGORY BREAKDOWN")
    print("=" * 60)
    bins   = [0, 18.5, 25, 30, 100]
    labels = ["Underweight", "Normal", "Overweight", "Obese"]
    df = df.copy()
    df["bmi_cat"] = pd.cut(df["bmi"], bins=bins, labels=labels)

    result = df.groupby("bmi_cat", observed=True).agg(
        count=(TARGET_COL, "count"),
        mean_charge=(TARGET_COL, "mean")
    ).round(2)
    result["mean_charge"] = result["mean_charge"].map("${:,.2f}".format)
    print(result.to_string())
    print()


def insurance_outlier_check(df: pd.DataFrame) -> None:
    """Flag high-cost outliers — kept in dataset (legitimate cases)."""
    print("=" * 60)
    print("INSURANCE — OUTLIER CHECK (high charges)")
    print("=" * 60)
    thresholds = [30000, 40000, 50000]
    for t in thresholds:
        n = (df[TARGET_COL] > t).sum()
        pct = n / len(df) * 100
        print(f"  Charges > ${t:,}: {n:3d} rows ({pct:.1f}%)")
    print(f"\n  → Outliers are KEPT — high-cost smokers/obese patients are real cases\n")


def insurance_correlation_heatmap(df: pd.DataFrame, save_dir: str = PLOTS_DIR) -> None:
    """Correlation heatmap for encoded dataset."""
    print("[Insurance] Generating correlation heatmap...")

    df_enc = df.copy()
    df_enc["sex"]    = (df_enc["sex"]    == "male").astype("float32")
    df_enc["smoker"] = (df_enc["smoker"] == "yes").astype("float32")
    df_enc["region"] = df_enc["region"].cat.codes.astype("float32")
    df_enc = df_enc.select_dtypes(include="number").astype("float32")

    corr = df_enc.corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Insurance — Correlation Matrix", pad=20, fontsize=11)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "insurance_correlation.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved → {out_path}\n")
    del df_enc, corr
    gc.collect()


def run_insurance_eda(filepath: str = INSURANCE_FILE) -> pd.DataFrame:
    """Run full EDA for Insurance dataset."""
    print("\n" + "█" * 60)
    print("  PHASE 1 — EDA: INSURANCE (MEDICAL COST) DATASET")
    print("█" * 60 + "\n")

    df = load_insurance_data(filepath)

    steps = [
        ("Basic info",          lambda: insurance_basic_info(df)),
        ("Missing values",      lambda: insurance_missing_values(df)),
        ("Target distribution", lambda: insurance_target_distribution(df)),
        ("Categorical summary", lambda: insurance_categorical_summary(df)),
        ("Smoker impact",       lambda: insurance_smoker_impact(df)),
        ("Correlation",         lambda: insurance_correlation(df)),
        ("BMI categories",      lambda: insurance_bmi_categories(df)),
        ("Outlier check",       lambda: insurance_outlier_check(df)),
    ]

    with tqdm(steps, desc="Insurance EDA steps", ncols=70) as pbar:
        for name, fn in pbar:
            pbar.set_postfix_str(name)
            fn()

    insurance_correlation_heatmap(df)

    print("[Insurance] EDA complete.\n")
    return df


if __name__ == "__main__":
    df = run_insurance_eda()
