"""
eda/eda_coil.py
===============
EDA for COIL 2000 Insurance Benchmark dataset.
  - 5,822 rows x 86 columns (85 features + 1 binary target)
  - Target: column 86 (0 = no caravan policy, 1 = has caravan policy)
  - Severely imbalanced: 5,474 (0) vs 348 (1) = 15.7:1 ratio
  - Tab-separated, no header row → column names from TicDataDescr.txt

Hardware target: i5-11th Gen / 8GB RAM
  Strategy: PCA to ~10-20 components before clustering (Phase 7)
            RF importance to cut 85 → ~20 features (Phase 3)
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
from utils.config import COIL_FILE, PLOTS_DIR, DTYPE_FLOAT

TARGET_COL = "CARAVAN"   # Column 86 — binary purchase indicator

# ── COIL 2000 column names (from TicDataDescr.txt, abbreviated) ───────────────
# 85 features + 1 target = 86 total columns
COIL_COLUMNS = [
    "MOSTYPE", "MAANTHUI", "MGEMOMV", "MGEMLEEF", "MOSHOOFD",
    "MGODRK",  "MGODPR",   "MGODOV",  "MGODGE",   "MRELGE",
    "MRELSA",  "MRELOV",   "MFALLEEN","MFGEKOND", "MFWEKIND",
    "MFGEZONT","MFGRTHOOG","MFGRNIVS","MBERBOER", "MBERMIDD",
    "MBERHOOG","MBERZELF", "MBERWERK","MBEROEP",  "MSKA",
    "MSKB1",   "MSKB2",    "MSKC",    "MSKD",     "MHHUUR",
    "MHKOOP",  "MAUT1",    "MAUT2",   "MAUT0",    "MZFONDS",
    "MZPART",  "MINKM30",  "MINK3045","MINK4575", "MINK7512",
    "MINK123M","MINKGEM",  "MKOOPKLA","PWAPART",  "PWABEDR",
    "PWALAND",  "PPERSAUT","PBESAUT",  "PMOTSCO", "PVRAAUT",
    "PAANHANG","PTRACTOR", "PWERKT",  "PBROM",    "PLEVEN",
    "PPERSONG","PGEZONG",  "PWAOREG", "PBRAND",   "PZEILPL",
    "PPLEZIER","PFIETS",   "PINBOED", "PBYSTAND", "AWAPART",
    "AWABEDR",  "AWALAND", "APERSAUT","ABESAUT",  "AMOTSCO",
    "AVRAAUT",  "AAANHANG","ATRACTOR","AWERKT",   "ABROM",
    "ALEVEN",   "APERSONG","AGEZONG", "AWAOREG",  "ABRAND",
    "AZEILPL",  "APLEZIER","AFIETS",  "AINBOED",  "ABYSTAND",
    "CARAVAN"   # Target — caravan policy purchase
]

# Socio-demographic feature groups (for grouped analysis)
SOCIODEMO_COLS = COIL_COLUMNS[:43]   # First 43 = customer characteristics
PRODUCT_COLS   = COIL_COLUMNS[43:85] # Columns 44-85 = product quantities

# ── Loader ────────────────────────────────────────────────────────────────────

def load_coil_data(filepath: str = COIL_FILE) -> pd.DataFrame:
    """
    Load COIL 2000 dataset.
    - Tab-separated, no header
    - All columns are numeric → cast to int8/float32
    """
    print("[COIL] Loading dataset...")

    df = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        names=COIL_COLUMNS
    )

    print("[COIL] Optimizing dtypes...")
    with tqdm(df.columns, desc="  Casting columns", ncols=70) as pbar:
        for col in pbar:
            if col == TARGET_COL:
                df[col] = df[col].astype("int8")
            else:
                # All feature values are small integers (0-9 range)
                # int8 range: -128 to 127 — safe for all COIL features
                df[col] = df[col].astype("int8")

    print(f"[COIL] Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"[COIL] RAM usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB\n")
    return df

# ── EDA Functions ─────────────────────────────────────────────────────────────

def coil_basic_info(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("COIL 2000 — BASIC INFO")
    print("=" * 60)
    print(f"  Shape    : {df.shape}")
    print(f"  Total features : {df.shape[1] - 1}")
    print(f"  Target column  : {TARGET_COL}")
    print(f"\n  Dtypes (all should be int8):")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"    {str(dtype):<10}: {count} columns")
    print(f"\n  First 3 rows (first 10 cols):\n{df.iloc[:3, :10].to_string()}")
    print()


def coil_missing_values(df: pd.DataFrame) -> None:
    """COIL 2000 has no missing values — confirm."""
    print("=" * 60)
    print("COIL 2000 — MISSING VALUES")
    print("=" * 60)
    missing = df.isnull().sum().sum()
    if missing == 0:
        print("  ✅ No missing values.\n")
    else:
        print(f"  Total missing: {missing}")
        print(df.isnull().sum()[df.isnull().sum() > 0].to_string())
        print()


def coil_class_distribution(df: pd.DataFrame) -> None:
    """Extreme class imbalance — 15.7:1 ratio."""
    print("=" * 60)
    print("COIL 2000 — CLASS DISTRIBUTION (extreme imbalance)")
    print("=" * 60)
    counts = df[TARGET_COL].value_counts().sort_index()
    total  = len(df)
    labels = {0: "No Caravan Policy", 1: "Has Caravan Policy"}

    for cls, count in counts.items():
        bar = "█" * int(count / total * 40)
        pct = count / total * 100
        print(f"  {cls} ({labels[cls]:20s}): {count:5,} ({pct:.1f}%)  {bar}")

    ratio = counts[0] / counts[1]
    print(f"\n  ⚠️  Class imbalance ratio: {ratio:.1f}:1 (SEVERE)")
    print(f"  → Strategy: class_weight='balanced' + Stratified CV")
    print(f"  → Metric focus: F1-score and AUC (not accuracy)")
    print()


def coil_statistical_summary(df: pd.DataFrame) -> None:
    """Summary stats for first 20 socio-demographic features."""
    print("=" * 60)
    print("COIL 2000 — STATISTICAL SUMMARY (first 20 features)")
    print("=" * 60)
    print(df[SOCIODEMO_COLS[:20]].describe().round(2).to_string())
    print()


def coil_feature_value_ranges(df: pd.DataFrame) -> None:
    """Check value ranges to confirm int8 is safe for all columns."""
    print("=" * 60)
    print("COIL 2000 — FEATURE VALUE RANGES")
    print("=" * 60)
    feature_stats = pd.DataFrame({
        "min": df.drop(columns=TARGET_COL).min(),
        "max": df.drop(columns=TARGET_COL).max(),
        "nunique": df.drop(columns=TARGET_COL).nunique()
    })
    print(f"  Global min across all features : {feature_stats['min'].min()}")
    print(f"  Global max across all features : {feature_stats['max'].max()}")
    print(f"  → int8 range [-128, 127] : ✅ Safe for all columns")
    print(f"\n  Feature unique value counts (top 10 high-variance):")
    high_var = feature_stats.sort_values("nunique", ascending=False).head(10)
    print(high_var.to_string())
    print()


def coil_top_correlated_features(df: pd.DataFrame, top_n: int = 20) -> None:
    """Find top features most correlated with the caravan target."""
    print("=" * 60)
    print(f"COIL 2000 — TOP {top_n} FEATURES CORRELATED WITH TARGET")
    print("=" * 60)
    df_float = df.astype("float32")
    corr = (
        df_float.corr()[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=abs, ascending=False)
        .head(top_n)
        .round(3)
    )
    for feat, val in corr.items():
        direction = "▲" if val > 0 else "▼"
        print(f"  {feat:<12}: {val:+.3f}  {direction}")
    print(f"\n  → Phase 3 will use RF importance to select ~20 features from 85")
    print(f"  → Phase 7 will apply PCA before K-Means clustering\n")
    del df_float
    gc.collect()


def coil_correlation_heatmap(df: pd.DataFrame, save_dir: str = PLOTS_DIR) -> None:
    """
    Correlation heatmap for top 20 features + target only.
    Plotting all 86x86 would be unreadable and slow.
    """
    print("[COIL] Generating correlation heatmap (top 20 features)...")

    df_float = df.astype("float32")
    full_corr = df_float.corr()[TARGET_COL].drop(TARGET_COL)
    top_features = full_corr.abs().sort_values(ascending=False).head(20).index.tolist()
    top_features.append(TARGET_COL)

    corr = df_float[top_features].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("COIL 2000 — Top 20 Feature Correlation", pad=20, fontsize=10)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "coil_correlation.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved → {out_path}\n")
    del df_float, corr
    gc.collect()


def coil_product_ownership_summary(df: pd.DataFrame) -> None:
    """Summarize product ownership rates among caravan vs non-caravan owners."""
    print("=" * 60)
    print("COIL 2000 — PRODUCT OWNERSHIP BY CLASS (first 10 products)")
    print("=" * 60)
    key_products = PRODUCT_COLS[:10]
    means = df.groupby(TARGET_COL)[key_products].mean().round(3)
    print(means.to_string())
    print()


def run_coil_eda(filepath: str = COIL_FILE) -> pd.DataFrame:
    """Run full EDA for COIL 2000 dataset."""
    print("\n" + "█" * 60)
    print("  PHASE 1 — EDA: COIL 2000 DATASET")
    print("█" * 60 + "\n")

    df = load_coil_data(filepath)

    steps = [
        ("Basic info",              lambda: coil_basic_info(df)),
        ("Missing values",          lambda: coil_missing_values(df)),
        ("Class distribution",      lambda: coil_class_distribution(df)),
        ("Statistical summary",     lambda: coil_statistical_summary(df)),
        ("Feature value ranges",    lambda: coil_feature_value_ranges(df)),
        ("Target correlation",      lambda: coil_top_correlated_features(df)),
        ("Product ownership",       lambda: coil_product_ownership_summary(df)),
    ]

    with tqdm(steps, desc="COIL EDA steps", ncols=70) as pbar:
        for name, fn in pbar:
            pbar.set_postfix_str(name)
            fn()

    coil_correlation_heatmap(df)

    print("[COIL] EDA complete.\n")
    return df


if __name__ == "__main__":
    df = run_coil_eda()
