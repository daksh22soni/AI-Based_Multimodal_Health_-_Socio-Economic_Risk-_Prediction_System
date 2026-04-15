"""
run_phase4.py — Phase 4 Master Runner
=======================================
Executes Phase 4 in strict order:
  Step 1 → phase4_a.py : Hyperparameter tuning
  Step 2 → phase4_b.py : Final model selection + saving

Usage:
    python run_phase4.py                  # Full pipeline
    python run_phase4.py --select-only    # Skip tuning, load saved tuned models

Pre-conditions (Phase 3 must be complete):
    models/phase3/heart_*.pkl
    models/phase3/diabetes_*.pkl
    models/phase3/adult_*.pkl
    models/phase3/insurance_*.pkl
    data/processed/*.npz  (Phase 2 outputs)

Outputs:
    models/phase4/          — tuned model per combo
    models/final/           — single best model per dataset
    models/final/final_model_registry.json
"""

import os, sys, gc, time, argparse, warnings
import numpy as np
import joblib

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.config import DATA_PROC_DIR, MODELS_DIR

PHASE3_DIR = os.path.join(MODELS_DIR, "phase3")
PHASE4_DIR = os.path.join(MODELS_DIR, "phase4")

# =============================================================================
# PRE-FLIGHT
# =============================================================================

REQUIRED = [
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
    "C:/Users/gahan/Documents/Daksh/sem 6/Predictive Analysis/project/data/processed/coil_scaled.npz",
]

def preflight() -> bool:
    base   = os.path.dirname(os.path.abspath(__file__))
    print("\n[ Pre-flight check ]\n")
    ok = True
    for rel in REQUIRED:
        full   = os.path.join(base, rel)
        exists = os.path.exists(full)
        size   = os.path.getsize(full) / 1024 if exists else 0
        status = f"✅  {size:>8.1f} KB" if exists else "❌  MISSING"
        print(f"  {status}  {rel}")
        if not exists:
            ok = False
    print()
    return ok

# =============================================================================
# SELECT-ONLY: rebuild tuning_results from saved Phase 4 pkl files
# =============================================================================

def _load_tuned(dataset: str, model_names: list, is_reg=False) -> dict:
    """Load tuned models from models/phase4/ for select-only mode."""
    results = {}
    for mname in model_names:
        path = os.path.join(PHASE4_DIR, f"{dataset}_{mname}_tuned.pkl")
        if not os.path.exists(path):
            print(f"  [WARN] Not found: {path} — skipping")
            continue
        model = joblib.load(path)
        key   = "cv_r2" if is_reg else "cv_auc"
        results[mname] = {
            "best_estimator": model,
            "best_params"   : getattr(model, "best_params_", {}),
            key             : 0.0,   # CV score not stored separately
            "elapsed"       : 0.0,
            "note"          : "loaded from disk (select-only mode)",
        }
    return results


def rebuild_tuning_results() -> dict:
    """Reconstruct tuning_results dict from saved models for select-only mode."""
    print("[Runner] --select-only mode: loading tuned models from disk...\n")
    from utils.config import DATA_PROC_DIR

    def _cls(name):
        tr = np.load(os.path.join(DATA_PROC_DIR, f"{name}_train.npz"))
        te = np.load(os.path.join(DATA_PROC_DIR, f"{name}_test.npz"))
        return (tr["X"].astype("float32"), te["X"].astype("float32"),
                tr["y"].astype("int32"),   te["y"].astype("int32"))

    def _reg():
        tr  = np.load(os.path.join(DATA_PROC_DIR, "insurance_train.npz"))
        te  = np.load(os.path.join(DATA_PROC_DIR, "insurance_test.npz"))
        raw = np.load(os.path.join(DATA_PROC_DIR, "insurance_y_raw_test.npy"))
        return (tr["X"].astype("float32"), te["X"].astype("float32"),
                tr["y"].astype("float32"), te["y"].astype("float32"),
                raw.astype("float32"))

    all_res = {}

    # Heart
    X_tr, X_te, y_tr, y_te = _cls("heart")
    all_res["heart"] = {
        "results": _load_tuned("heart",
            ["LogisticRegression","RandomForest","XGBoost","KNN","MLP","NaiveBayes"]),
        "X_te": X_te, "y_te": y_te, "X_tr": X_tr, "y_tr": y_tr,
    }
    gc.collect()

    # Diabetes
    X_tr, X_te, y_tr, y_te = _cls("diabetes")
    all_res["diabetes"] = {
        "results": _load_tuned("diabetes",
            ["LogisticRegression","RandomForest","XGBoost"]),
        "X_te": X_te, "y_te": y_te, "X_tr": X_tr, "y_tr": y_tr,
    }
    del X_tr; gc.collect()

    # Adult
    X_tr, X_te, y_tr, y_te = _cls("adult")
    all_res["adult"] = {
        "results": _load_tuned("adult", ["RandomForest","XGBoost"]),
        "X_te": X_te, "y_te": y_te, "X_tr": X_tr, "y_tr": y_tr,
    }
    del X_tr; gc.collect()

    # Insurance
    X_tr, X_te, y_tr, y_te_log, y_raw = _reg()
    all_res["insurance"] = {
        "results": _load_tuned("insurance",
            ["LinearRegression","RandomForest"], is_reg=True),
        "X_te": X_te, "y_te": y_te_log, "y_tr": y_tr, "y_raw": y_raw,
    }
    gc.collect()

    # COIL — load best KMeans
    from sklearn.metrics import silhouette_score
    coil  = np.load(os.path.join(DATA_PROC_DIR, "coil_pca.npz"))
    coil_s= np.load(os.path.join(DATA_PROC_DIR, "coil_scaled.npz"))
    X_pca = coil["X"].astype("float32")
    y_all = coil["y"].astype("int32")
    km_path = os.path.join(PHASE4_DIR, "coil_kmeans_tuned.pkl")
    if os.path.exists(km_path):
        km      = joblib.load(km_path)
        labels  = km.predict(X_pca)
        sil     = silhouette_score(X_pca, labels, sample_size=2000,
                                   random_state=42)
        best_k  = km.n_clusters
        key     = ("pca95", "k-means++", best_k)
        all_res["coil"] = {
            "k_results" : {key: {
                "silhouette": sil, "inertia": float(km.inertia_),
                "elapsed": 0.0, "n_comps": X_pca.shape[1],
            }},
            "best_k"    : best_k,
            "best_init" : "k-means++",
            "best_pca"  : "pca95",
            "best_sil"  : sil,
            "best_model": km,
            "y_labels"  : y_all,
        }
    gc.collect()

    print("[Runner] Select-only data loaded.\n")
    return all_res

# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Phase 4: Tuning + Selection")
    parser.add_argument(
        "--select-only", action="store_true",
        help="Skip tuning — load saved tuned models and run selection only.",
    )
    args = parser.parse_args()

    print("\n" + "═" * 62)
    print("  PHASE 4 — HYPERPARAMETER TUNING & MODEL SELECTION")
    print("  AI Health & Socio-Economic Risk Prediction System")
    print("═" * 62)

    if not preflight():
        print("  Pre-flight failed. Exiting.")
        sys.exit(1)

    t_pipeline = time.time()

    # ── Step 1: Tuning ────────────────────────────────────────────────────────
    if args.select_only:
        tuning_results = rebuild_tuning_results()
    else:
        print("[Runner] Step 1/2 — Hyperparameter tuning...\n")
        from phase4_a import run_all_tuning
        tuning_results = run_all_tuning()
        gc.collect()

    # ── Step 2: Selection ─────────────────────────────────────────────────────
    print("[Runner] Step 2/2 — Final model selection...\n")
    from phase4_b import run_final_selection
    summaries = run_final_selection(tuning_results)

    elapsed = time.time() - t_pipeline
    print(f"  Pipeline total : {elapsed:.1f}s")
    print(f"  Mode           : {'select-only' if args.select_only else 'full tuning'}")
    print()

    return summaries


if __name__ == "__main__":
    main()
