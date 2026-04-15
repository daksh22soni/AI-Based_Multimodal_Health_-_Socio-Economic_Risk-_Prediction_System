"""
eda/run_all_eda.py
==================
Master runner for Phase 1 EDA.
Runs all 5 dataset EDA scripts SEQUENTIALLY (never simultaneously)
to stay within 8GB RAM budget.

Usage:
    python eda/run_all_eda.py              # Run all datasets
    python eda/run_all_eda.py --only heart # Run one specific dataset

Memory strategy:
    Each dataset is loaded, analyzed, and then explicitly deleted
    before the next dataset loads. gc.collect() is called between each.
"""

import os
import gc
import sys
import time
import argparse

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import (
    HEART_FILE, DIABETES_FILE, ADULT_FILE,
    INSURANCE_FILE, COIL_FILE
)

# ── EDA module imports ─────────────────────────────────────────────────────────
from eda.eda_heart     import run_heart_eda
from eda.eda_diabetes  import run_diabetes_eda
from eda.eda_adult     import run_adult_eda
from eda.eda_insurance import run_insurance_eda
from eda.eda_coil      import run_coil_eda

# ── Dataset registry ──────────────────────────────────────────────────────────
DATASETS = {
    "heart"    : (run_heart_eda,     HEART_FILE),
    "diabetes" : (run_diabetes_eda,  DIABETES_FILE),
    "adult"    : (run_adult_eda,     ADULT_FILE),
    "insurance": (run_insurance_eda, INSURANCE_FILE),
    "coil"     : (run_coil_eda,      COIL_FILE),
}

# ── Utilities ─────────────────────────────────────────────────────────────────

def check_file_exists(filepath: str, name: str) -> bool:
    """Verify dataset file exists before attempting to load it."""
    if not os.path.exists(filepath):
        print(f"  ⚠️  [{name}] File not found: {filepath}")
        print(f"       → Place the file in data/raw/ and retry.")
        return False
    size_mb = os.path.getsize(filepath) / 1024 / 1024
    print(f"  ✅ [{name}] Found: {filepath} ({size_mb:.1f} MB)")
    return True


def run_eda_with_cleanup(name: str, eda_fn, filepath: str) -> bool:
    """
    Run a single dataset EDA, then explicitly free memory.
    Returns True on success, False on failure.
    """
    start = time.time()
    print(f"\n{'─' * 60}")
    print(f"  Starting EDA: {name.upper()}")
    print(f"{'─' * 60}")

    try:
        df = eda_fn(filepath)
        elapsed = time.time() - start
        rows = df.shape[0] if df is not None else "?"
        print(f"  ✅ {name} EDA done in {elapsed:.1f}s ({rows:,} rows processed)")

        # Explicit memory cleanup
        del df
        gc.collect()
        return True

    except FileNotFoundError as e:
        print(f"  ❌ {name}: File not found — {e}")
        return False
    except Exception as e:
        print(f"  ❌ {name}: Unexpected error — {e}")
        import traceback
        traceback.print_exc()
        return False

# ── Main Orchestrator ──────────────────────────────────────────────────────────

def main(only: str = None) -> None:
    """
    Run EDA for all datasets (or a single one if --only is specified).
    Datasets are processed sequentially to manage RAM.
    """
    print("\n" + "═" * 60)
    print("  AI HEALTH RISK SYSTEM — PHASE 1: EDA")
    print("  Running on: i5-11th Gen / 8GB RAM / RTX 2050")
    print("═" * 60)

    # ── Pre-flight: verify all files ──────────────────────────────────────────
    print("\n[ File Check ]\n")
    all_found = True
    for name, (_, filepath) in DATASETS.items():
        if only and name != only:
            continue
        found = check_file_exists(filepath, name)
        all_found = all_found and found

    if not all_found:
        print("\n⚠️  One or more dataset files are missing.")
        print("   Copy them to data/raw/ and re-run.")
        print("   Continuing with available files...\n")

    # ── Run EDA sequentially ──────────────────────────────────────────────────
    total_start = time.time()
    results     = {}

    targets = {k: v for k, v in DATASETS.items()
               if (only is None or k == only)}

    for name, (eda_fn, filepath) in targets.items():
        if not os.path.exists(filepath):
            results[name] = "SKIPPED (file missing)"
            continue
        success = run_eda_with_cleanup(name, eda_fn, filepath)
        results[name] = "✅ Done" if success else "❌ Failed"

        # Force GC between datasets
        gc.collect()

    # ── Summary report ────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start

    print("\n" + "═" * 60)
    print("  PHASE 1 — EDA SUMMARY REPORT")
    print("═" * 60)
    for name, status in results.items():
        print(f"  {name:<12}: {status}")
    print(f"\n  Total time  : {total_elapsed:.1f}s")
    print(f"  Plots saved : eda/plots/")
    print("\n  Next step → python preprocessing/run_preprocessing.py")
    print("═" * 60 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 1: Run EDA for all or a specific dataset."
    )
    parser.add_argument(
        "--only",
        choices=["heart", "diabetes", "adult", "insurance", "coil"],
        default=None,
        help="Run EDA for only one dataset (default: run all)"
    )
    args = parser.parse_args()
    main(only=args.only)
