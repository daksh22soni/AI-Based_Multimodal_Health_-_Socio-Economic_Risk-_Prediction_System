"""
run_phase3.py — Phase 3 Master Runner
=======================================
Executes Phase 3 in strict order:
  Step 1 → phase3_a.py : Train all models
  Step 2 → phase3_b.py : Evaluate and compare

Usage:
    python run_phase3.py              # Full pipeline
    python run_phase3.py --eval-only  # Evaluation only (models already trained)

Pre-conditions (Phase 2 must be complete):
    data/processed/heart_train.npz         ✅ verified in audit
    data/processed/heart_test.npz          ✅
    data/processed/diabetes_train.npz      ✅
    data/processed/diabetes_test.npz       ✅
    data/processed/adult_train.npz         ✅
    data/processed/adult_test.npz          ✅
    data/processed/insurance_train.npz     ✅
    data/processed/insurance_test.npz      ✅
    data/processed/insurance_y_raw_test.npy ✅
    data/processed/coil_pca.npz            ✅ (for clustering)

Hardware: RTX 2050 4GB | i5-11th Gen | 8GB RAM
    - Datasets processed sequentially
    - GC called between each dataset
    - XGBoost auto-detects GPU
"""

import os
import sys
import time
import argparse
import warnings
import gc

warnings.filterwarnings("ignore")

# ── Project root ──────────────────────────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# PRE-FLIGHT: verify Phase 2 outputs exist before starting
# =============================================================================

REQUIRED_FILES = [
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/heart_train.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/heart_test.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/diabetes_train.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/diabetes_test.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/adult_train.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/adult_test.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/insurance_train.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/insurance_test.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/insurance_y_raw_test.npy",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/coil_pca.npz",
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/utils/config.py",
]

def preflight_check() -> bool:
    """Verify all Phase 2 output files exist. Return False if any missing."""
    base = os.path.dirname(os.path.abspath(__file__))
    print("\n[ Pre-flight check ]\n")
    all_ok = True
    for rel_path in REQUIRED_FILES:
        full_path = os.path.join(base, rel_path)
        exists    = os.path.exists(full_path)
        size_kb   = os.path.getsize(full_path) / 1024 if exists else 0
        status    = f"✅  {size_kb:>7.1f} KB" if exists else "❌  MISSING"
        print(f"  {status}  {rel_path}")
        if not exists:
            all_ok = False

    if not all_ok:
        print("\n  ❌ Pre-flight failed. Run Phase 2 first.")
        print("     python eda/run_all_eda.py        (Phase 1)")
        print("     python preprocessing/run_phase2.py (Phase 2)")
    else:
        print("\n  ✅ All Phase 2 files present. Proceeding to Phase 3.\n")
    return all_ok

# =============================================================================
# EVAL-ONLY MODE: reload cached results from saved models
# =============================================================================

def load_cached_results() -> dict:
    """
    Reload Phase 2 test data + Phase 3 trained models to rebuild results dict
    for eval-only mode (--eval-only flag).
    Uses the exact same data shapes verified in the Phase 2 audit.
    """
    import numpy as np
    import joblib

    from utils.config import DATA_PROC_DIR, MODELS_DIR

    PHASE3_DIR = os.path.join(MODELS_DIR, "phase3")

    def load_npz(name):
        tr = np.load(os.path.join(DATA_PROC_DIR, f"{name}_train.npz"))
        te = np.load(os.path.join(DATA_PROC_DIR, f"{name}_test.npz"))
        return (tr["X"].astype("float32"), te["X"].astype("float32"),
                tr["y"].astype("int32"),   te["y"].astype("int32"))

    all_results = {}
    print("[Eval-only] Loading saved models and test data...\n")

    # ── Heart ─────────────────────────────────────────────────────────────────
    X_tr_h, X_te_h, y_tr_h, y_te_h = load_npz("heart")
    heart_models = ["LogisticRegression","DecisionTree","RandomForest",
                    "NaiveBayes","KNN","MLP","XGBoost"]
    heart_res = {}
    for mname in heart_models:
        path = os.path.join(PHASE3_DIR, f"heart_{mname}.pkl")
        if not os.path.exists(path):
            continue
        m = joblib.load(path)
        y_pred  = m.predict(X_te_h)
        y_proba = m.predict_proba(X_te_h)[:,1] if hasattr(m,"predict_proba") else None
        heart_res[mname] = {
            "model"        : m,
            "y_pred"       : y_pred,
            "y_pred_proba" : y_proba,
            "cv_scores"    : np.array([0.0]),
            "cv_mean"      : 0.0,
            "cv_std"       : 0.0,
            "train_score"  : float(m.score(X_tr_h, y_tr_h)),
            "elapsed"      : 0.0,
            "overfit_flag" : "N/A (eval-only)",
        }
    all_results["heart"] = {"y_test": y_te_h, "results": heart_res}
    gc.collect()

    # ── Diabetes ──────────────────────────────────────────────────────────────
    X_tr_d, X_te_d, y_tr_d, y_te_d = load_npz("diabetes")
    diab_models = ["LogisticRegression","RandomForest","XGBoost"]
    diab_res = {}
    for mname in diab_models:
        path = os.path.join(PHASE3_DIR, f"diabetes_{mname}.pkl")
        if not os.path.exists(path):
            continue
        m = joblib.load(path)
        y_pred  = m.predict(X_te_d)
        y_proba = m.predict_proba(X_te_d)[:,1] if hasattr(m,"predict_proba") else None
        diab_res[mname] = {
            "model"        : m,
            "y_pred"       : y_pred,
            "y_pred_proba" : y_proba,
            "cv_scores"    : np.array([0.0]),
            "cv_mean"      : 0.0,
            "cv_std"       : 0.0,
            "train_score"  : 0.0,
            "elapsed"      : 0.0,
            "overfit_flag" : "N/A (eval-only)",
        }
    all_results["diabetes"] = {"y_test": y_te_d, "results": diab_res}
    del X_tr_d; gc.collect()

    # ── Adult ─────────────────────────────────────────────────────────────────
    X_tr_a, X_te_a, y_tr_a, y_te_a = load_npz("adult")
    adult_models = ["RandomForest","XGBoost"]
    adult_res = {}
    for mname in adult_models:
        path = os.path.join(PHASE3_DIR, f"adult_{mname}.pkl")
        if not os.path.exists(path):
            continue
        m = joblib.load(path)
        y_pred  = m.predict(X_te_a)
        y_proba = m.predict_proba(X_te_a)[:,1] if hasattr(m,"predict_proba") else None
        adult_res[mname] = {
            "model"        : m,
            "y_pred"       : y_pred,
            "y_pred_proba" : y_proba,
            "cv_scores"    : np.array([0.0]),
            "cv_mean"      : 0.0,
            "cv_std"       : 0.0,
            "train_score"  : 0.0,
            "elapsed"      : 0.0,
            "overfit_flag" : "N/A (eval-only)",
        }
    all_results["adult"] = {"y_test": y_te_a, "results": adult_res}
    del X_tr_a; gc.collect()

    # ── Insurance ─────────────────────────────────────────────────────────────
    tr_i = np.load(os.path.join(DATA_PROC_DIR, "insurance_train.npz"))
    te_i = np.load(os.path.join(DATA_PROC_DIR, "insurance_test.npz"))
    X_tr_i = tr_i["X"].astype("float32");  y_tr_i = tr_i["y"].astype("float32")
    X_te_i = te_i["X"].astype("float32");  y_te_i = te_i["y"].astype("float32")
    y_raw  = np.load(os.path.join(DATA_PROC_DIR,"insurance_y_raw_test.npy")).astype("float32")
    ins_models = ["LinearRegression","Ridge","RandomForest"]
    ins_res = {}
    for mname in ins_models:
        path = os.path.join(PHASE3_DIR, f"insurance_{mname}.pkl")
        if not os.path.exists(path):
            continue
        m = joblib.load(path)
        y_pred_log    = m.predict(X_te_i)
        y_pred_dollar = np.expm1(y_pred_log).clip(0)
        ins_res[mname] = {
            "model"         : m,
            "y_pred_log"    : y_pred_log,
            "y_pred_dollar" : y_pred_dollar,
            "y_raw_test"    : y_raw,
            "cv_scores"     : np.array([0.0]),
            "cv_mean"       : 0.0,
            "cv_std"        : 0.0,
            "train_r2"      : float(m.score(X_tr_i, y_tr_i)),
            "elapsed"       : 0.0,
            "overfit_flag"  : "N/A (eval-only)",
        }
    all_results["insurance"] = {
        "y_test": y_te_i, "y_raw_test": y_raw, "results": ins_res
    }
    gc.collect()

    # ── COIL KMeans ───────────────────────────────────────────────────────────
    from sklearn.metrics import silhouette_score
    coil   = np.load(os.path.join(DATA_PROC_DIR,"coil_pca.npz"))
    X_pca  = coil["X"].astype("float32")
    y_coil = coil["y"].astype("int32")
    km = joblib.load(os.path.join(PHASE3_DIR,"coil_kmeans_best.pkl"))
    labels   = km.predict(X_pca)
    best_k   = km.n_clusters
    best_sil = silhouette_score(X_pca, labels, sample_size=2000,
                                random_state=42)
    all_results["coil"] = {
        "k_results" : {best_k: {
            "model"     : km,
            "labels"    : labels,
            "silhouette": best_sil,
            "inertia"   : float(km.inertia_),
            "elapsed"   : 0.0,
        }},
        "best_k"     : best_k,
        "best_score" : best_sil,
        "best_model" : km,
        "X_pca"      : X_pca,
        "y_labels"   : y_coil,
    }
    gc.collect()
    print("[Eval-only] All models loaded.\n")
    return all_results

# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: Model Training + Evaluation"
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training — load saved models and run evaluation only."
    )
    args = parser.parse_args()

    # ── Pre-flight ────────────────────────────────────────────────────────────
    print("\n" + "═" * 65)
    print("  PHASE 3 — MODEL TRAINING & EVALUATION")
    print("  AI Health & Socio-Economic Risk Prediction System")
    print("═" * 65)

    if not preflight_check():
        sys.exit(1)

    pipeline_start = time.time()

    # ── Step 1: Training ──────────────────────────────────────────────────────
    if args.eval_only:
        print("[Runner] --eval-only flag set. Loading saved models.\n")
        all_results = load_cached_results()
    else:
        print("[Runner] Step 1/2 — Training all models...\n")
        from phase3_a import run_all_training
        all_results = run_all_training()
        gc.collect()

    # ── Step 2: Evaluation ────────────────────────────────────────────────────
    print("[Runner] Step 2/2 — Evaluating all models...\n")
    from phase3_b import run_all_evaluation
    eval_results = run_all_evaluation(all_results)

    # ── Total elapsed ─────────────────────────────────────────────────────────
    total = time.time() - pipeline_start
    print(f"  Pipeline total time : {total:.1f}s")
    print(f"  Mode                : {'eval-only' if args.eval_only else 'full training'}")
    print()

    return eval_results


if __name__ == "__main__":
    main()
