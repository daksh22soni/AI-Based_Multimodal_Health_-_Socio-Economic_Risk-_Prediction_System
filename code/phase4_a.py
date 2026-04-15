"""
phase4_a.py — Hyperparameter Tuning
=====================================
Phase 4: Tune selected models using GridSearchCV / RandomizedSearchCV.
Uses ONLY Phase 2 processed data. No preprocessing. No dropped models.

Dropped (per Phase 3 analysis):
  Heart    → DecisionTree   (gap=0.265, worst overfit)
  Insurance→ Ridge          (identical to LinearRegression, zero uplift)

Tuning method per dataset:
  Heart    → GridSearchCV   (242 rows — exhaustive is fast)
  Diabetes → GridSearchCV + RandomizedSearchCV  (39k rows — limited grids)
  Adult    → RandomizedSearchCV  (26k rows — wider XGB space)
  Insurance→ GridSearchCV   (1,069 rows — trivial size)
  COIL     → manual K loop  (unsupervised — no CV concept)

All CV = 3 folds. GPU fallback for XGBoost.
Hardware: RTX 2050 4GB | i5-11th Gen | 8GB RAM
"""

import os, sys, gc, time, warnings
import numpy as np
import joblib
from tqdm import tqdm

warnings.filterwarnings("ignore")

from sklearn.linear_model    import LogisticRegression, LinearRegression
from sklearn.ensemble        import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.naive_bayes     import GaussianNB
from sklearn.neural_network  import MLPClassifier
from sklearn.cluster         import KMeans
from sklearn.decomposition   import PCA
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV,
    StratifiedKFold, KFold
)
from sklearn.metrics import silhouette_score

try:
    import xgboost as xgb
    _XGB_OK = True
except ImportError:
    _XGB_OK = False
    print("[WARN] XGBoost not found — XGB models skipped.")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.config import (
    DATA_PROC_DIR, MODELS_DIR, RANDOM_STATE, N_JOBS,
    RF_N_ESTIMATORS, XGB_LEARNING_RATE, XGB_MAX_DEPTH,
    MLP_HIDDEN_LAYERS, MLP_MAX_ITER, MLP_N_ITER_NO_CHANGE,
)

PHASE4_DIR = os.path.join(MODELS_DIR, "phase4")
os.makedirs(PHASE4_DIR, exist_ok=True)

CV_FOLDS = 3      # global — all datasets use cv=3

# =============================================================================
# GPU DETECTION
# =============================================================================

def _xgb_device() -> str:
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        if r.returncode == 0 and _XGB_OK:
            return "cuda"
    except Exception:
        pass
    return "cpu"

XGB_DEVICE = _xgb_device()
print(f"[Config] XGBoost device : {XGB_DEVICE}")
print(f"[Config] CV folds       : {CV_FOLDS}")
print()

# =============================================================================
# LOADERS  — identical to Phase 3, no modification
# =============================================================================

def _load_cls(name: str):
    tr = np.load(os.path.join(DATA_PROC_DIR, f"{name}_train.npz"))
    te = np.load(os.path.join(DATA_PROC_DIR, f"{name}_test.npz"))
    return (tr["X"].astype("float32"), te["X"].astype("float32"),
            tr["y"].astype("int32"),   te["y"].astype("int32"))

def _load_reg():
    tr  = np.load(os.path.join(DATA_PROC_DIR, "insurance_train.npz"))
    te  = np.load(os.path.join(DATA_PROC_DIR, "insurance_test.npz"))
    raw = np.load(os.path.join(DATA_PROC_DIR, "insurance_y_raw_test.npy"))
    return (tr["X"].astype("float32"), te["X"].astype("float32"),
            tr["y"].astype("float32"), te["y"].astype("float32"),
            raw.astype("float32"))

def _load_coil():
    d = np.load(os.path.join(DATA_PROC_DIR, "coil_pca.npz"))
    s = np.load(os.path.join(DATA_PROC_DIR, "coil_scaled.npz"))
    return (d["X"].astype("float32"), s["X"].astype("float32"),
            d["y"].astype("int32"))

def _save(obj, fname: str) -> str:
    path = os.path.join(PHASE4_DIR, fname)
    joblib.dump(obj, path)
    return path

# =============================================================================
# XGB HELPERS — consistent params across all datasets
# =============================================================================

def _xgb_base(extra: dict = None) -> dict:
    """Base XGBClassifier kwargs (hardware-capped)."""
    p = dict(
        n_estimators=150, eval_metric="logloss",
        early_stopping_rounds=20, tree_method="hist",
        device=XGB_DEVICE, verbosity=0,
        n_jobs=N_JOBS, random_state=RANDOM_STATE,
    )
    if extra:
        p.update(extra)
    return p

def _xgb_fit(model, X_tr, y_tr, val_frac=0.15):
    """Fit XGBClassifier/Regressor with an internal val split for early stopping."""
    from sklearn.model_selection import train_test_split
    X2, Xv, y2, yv = train_test_split(
        X_tr, y_tr, test_size=val_frac,
        stratify=(y_tr if y_tr.dtype != np.float32 else None),
        random_state=RANDOM_STATE,
    )
    model.fit(X2, y2, eval_set=[(Xv, yv)], verbose=False)
    return model

def _make_grid_xgb(param_grid: dict, scale_pos_weight=None):
    """
    Run manual grid over XGB params (GridSearchCV + early stopping don't mix).
    Returns (best_params, best_model, best_cv_score).
    """
    from sklearn.model_selection import cross_val_score, train_test_split
    import itertools

    keys   = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    skf    = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                              random_state=RANDOM_STATE)

    best_score, best_params, best_model = -1.0, None, None

    with tqdm(combos, desc="    XGB grid", ncols=68, leave=False) as pbar:
        for combo in pbar:
            params = dict(zip(keys, combo))
            # Build classifier with these params
            kw = _xgb_base(params)
            if scale_pos_weight is not None:
                kw["scale_pos_weight"] = scale_pos_weight
            # Remove early_stopping for CV (needs eval_set per fold → slow)
            kw.pop("early_stopping_rounds", None)
            model = xgb.XGBClassifier(**kw)

            scores = cross_val_score(
                model, _cur_Xtr, _cur_ytr, cv=skf,
                scoring="roc_auc", n_jobs=N_JOBS,
            )
            mean_score = scores.mean()

            if mean_score > best_score:
                best_score  = mean_score
                best_params = params
                # Refit on full train with early stopping
                best_kw = _xgb_base(params)
                if scale_pos_weight is not None:
                    best_kw["scale_pos_weight"] = scale_pos_weight
                best_model = _xgb_fit(xgb.XGBClassifier(**best_kw),
                                       _cur_Xtr, _cur_ytr)

            pbar.set_postfix_str(
                f"auc={mean_score:.4f} best={best_score:.4f}"
            )

    return best_params, best_model, best_score

# Thread-local train data for XGB manual grid (avoids lambda capture issues)
_cur_Xtr, _cur_ytr = None, None

# =============================================================================
# 1 — HEART DISEASE
# =============================================================================

def tune_heart() -> dict:
    print("\n" + "█" * 60)
    print("  HEART — Tuning 6 models  (GridSearchCV cv=3)")
    print("█" * 60)

    global _cur_Xtr, _cur_ytr
    X_tr, X_te, y_tr, y_te = _load_cls("heart")
    _cur_Xtr, _cur_ytr     = X_tr, y_tr
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)

    # Class ratio for display
    pos = int(y_tr.sum()); neg = len(y_tr) - pos
    print(f"  Train: 0={neg}  1={pos}  |  Test size: {len(y_te)}\n")

    tuning_jobs = [
        # ── (label, estimator, param_grid, scoring, search_type) ──────────────
        ("LogisticRegression",
         LogisticRegression(max_iter=1000, solver="lbfgs",
                            random_state=RANDOM_STATE),
         {"C": [0.01, 0.1, 1, 10]},
         "roc_auc", "grid"),

        ("RandomForest",
         RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                class_weight="balanced",
                                random_state=RANDOM_STATE, n_jobs=N_JOBS),
         {"max_depth": [4, 6, 8], "min_samples_split": [5, 10]},
         "roc_auc", "grid"),

        ("KNN",
         KNeighborsClassifier(n_jobs=N_JOBS),
         {"n_neighbors": [5, 7, 11, 15]},
         "roc_auc", "grid"),

        ("MLP",
         MLPClassifier(hidden_layer_sizes=MLP_HIDDEN_LAYERS,
                       max_iter=MLP_MAX_ITER, early_stopping=True,
                       n_iter_no_change=MLP_N_ITER_NO_CHANGE,
                       validation_fraction=0.1, random_state=RANDOM_STATE),
         {"alpha": [0.001, 0.01, 0.1]},
         "roc_auc", "grid"),

        ("NaiveBayes",
         GaussianNB(),
         {"var_smoothing": [1e-9, 1e-7, 1e-5]},
         "roc_auc", "grid"),
    ]

    results = {}

    with tqdm(tuning_jobs, desc="  Heart tuning", ncols=68) as pbar:
        for label, estimator, grid, scoring, _ in pbar:
            pbar.set_postfix_str(label)
            t0 = time.time()

            gs = GridSearchCV(
                estimator, grid, cv=skf, scoring=scoring,
                n_jobs=N_JOBS, refit=True, error_score="raise",
            )
            gs.fit(X_tr, y_tr)

            results[label] = {
                "best_estimator" : gs.best_estimator_,
                "best_params"    : gs.best_params_,
                "cv_auc"         : float(gs.best_score_),
                "elapsed"        : time.time() - t0,
            }
            _save(gs.best_estimator_, f"heart_{label}_tuned.pkl")
            pbar.set_postfix_str(
                f"{label} cv={gs.best_score_:.4f} [{time.time()-t0:.1f}s]"
            )

    # ── XGBoost — manual grid (early stopping needs eval_set) ─────────────────
    if _XGB_OK:
        print("  [XGBoost] Manual grid (early stopping requires custom loop)...")
        t0 = time.time()
        xgb_grid = {
            "max_depth"       : [3, 4],
            "min_child_weight": [3, 5, 10],
            "subsample"       : [0.6, 0.8],
        }
        best_p, best_m, best_cv = _make_grid_xgb(xgb_grid)
        elapsed = time.time() - t0
        results["XGBoost"] = {
            "best_estimator": best_m,
            "best_params"   : best_p,
            "cv_auc"        : best_cv,
            "elapsed"       : elapsed,
        }
        _save(best_m, "heart_XGBoost_tuned.pkl")
        print(f"  [XGBoost] best_params={best_p}  cv_auc={best_cv:.4f}  "
              f"[{elapsed:.1f}s]")

    print(f"\n  ✅ Heart tuning done — {len(results)} models\n")
    gc.collect()
    return {"results": results, "X_te": X_te, "y_te": y_te,
            "X_tr": X_tr, "y_tr": y_tr}

# =============================================================================
# 2 — CDC DIABETES
# =============================================================================

def tune_diabetes() -> dict:
    print("\n" + "█" * 60)
    print("  DIABETES — Tuning 3 models  (cv=3, large dataset)")
    print("  class_weight='balanced'  |  39,999 train rows")
    print("█" * 60)

    global _cur_Xtr, _cur_ytr
    X_tr, X_te, y_tr, y_te = _load_cls("diabetes")
    _cur_Xtr, _cur_ytr     = X_tr, y_tr
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)

    pos = int(y_tr.sum()); neg = len(y_tr) - pos
    spw = neg / pos
    print(f"  Train: 0={neg}  1={pos}  spw={spw:.1f}\n")

    results = {}

    # ── LogisticRegression ────────────────────────────────────────────────────
    label = "LogisticRegression"
    print(f"  [{label}] Grid: C×solver = 3×2 = 6 fits × 3 folds = 18")
    t0 = time.time()
    gs_lr = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           random_state=RANDOM_STATE),
        {"C": [0.01, 0.1, 1], "solver": ["lbfgs", "saga"]},
        cv=skf, scoring="roc_auc", n_jobs=N_JOBS, refit=True,
    )
    gs_lr.fit(X_tr, y_tr)
    results[label] = {
        "best_estimator": gs_lr.best_estimator_,
        "best_params"   : gs_lr.best_params_,
        "cv_auc"        : float(gs_lr.best_score_),
        "elapsed"       : time.time() - t0,
    }
    _save(gs_lr.best_estimator_, f"diabetes_{label}_tuned.pkl")
    print(f"    best={gs_lr.best_params_}  cv_auc={gs_lr.best_score_:.4f}  "
          f"[{results[label]['elapsed']:.1f}s]")

    # ── RandomForest ──────────────────────────────────────────────────────────
    label = "RandomForest"
    print(f"  [{label}] Grid: trees×depth×leaf = 2×3×2 = 12 fits × 3 folds = 36")
    t0 = time.time()
    gs_rf = GridSearchCV(
        RandomForestClassifier(class_weight="balanced",
                               random_state=RANDOM_STATE, n_jobs=N_JOBS),
        {"n_estimators": [50, 100],
         "max_depth"   : [6, 8, 10],
         "min_samples_leaf": [5, 10]},
        cv=skf, scoring="roc_auc", n_jobs=1,   # n_jobs=1: RF already parallel
        refit=True,
    )
    gs_rf.fit(X_tr, y_tr)
    results[label] = {
        "best_estimator": gs_rf.best_estimator_,
        "best_params"   : gs_rf.best_params_,
        "cv_auc"        : float(gs_rf.best_score_),
        "elapsed"       : time.time() - t0,
    }
    _save(gs_rf.best_estimator_, f"diabetes_{label}_tuned.pkl")
    print(f"    best={gs_rf.best_params_}  cv_auc={gs_rf.best_score_:.4f}  "
          f"[{results[label]['elapsed']:.1f}s]")

    # ── XGBoost — manual grid ─────────────────────────────────────────────────
    if _XGB_OK:
        label = "XGBoost"
        print(f"  [{label}] Manual grid: lr×depth×spw = 2×2×2 = 8 combos")
        t0 = time.time()
        xgb_grid = {
            "learning_rate"    : [0.05, 0.1],
            "max_depth"        : [4, 6],
            "scale_pos_weight" : [5, 7],
        }
        best_p, best_m, best_cv = _make_grid_xgb(xgb_grid, scale_pos_weight=None)
        results[label] = {
            "best_estimator": best_m,
            "best_params"   : best_p,
            "cv_auc"        : best_cv,
            "elapsed"       : time.time() - t0,
        }
        _save(best_m, f"diabetes_{label}_tuned.pkl")
        print(f"    best={best_p}  cv_auc={best_cv:.4f}  "
              f"[{results[label]['elapsed']:.1f}s]")

    print(f"\n  ✅ Diabetes tuning done — {len(results)} models\n")
    gc.collect()
    return {"results": results, "X_te": X_te, "y_te": y_te,
            "X_tr": X_tr, "y_tr": y_tr}

# =============================================================================
# 3 — ADULT INCOME
# =============================================================================

def tune_adult() -> dict:
    print("\n" + "█" * 60)
    print("  ADULT — Tuning 2 models  (RandomizedSearchCV cv=3)")
    print("  class_weight='balanced'  |  26,048 train rows")
    print("█" * 60)

    global _cur_Xtr, _cur_ytr
    X_tr, X_te, y_tr, y_te = _load_cls("adult")
    _cur_Xtr, _cur_ytr     = X_tr, y_tr
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)

    pos = int(y_tr.sum()); neg = len(y_tr) - pos
    spw = neg / pos
    print(f"  Train: 0={neg}  1={pos}  spw={spw:.1f}\n")

    results = {}

    # ── RandomForest — GridSearch (6 combos × 3 = 18 fits) ───────────────────
    label = "RandomForest"
    print(f"  [{label}] Grid: depth×split = 3×3 = 9 fits × 3 folds = 27")
    t0 = time.time()
    gs_rf = GridSearchCV(
        RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                               class_weight="balanced",
                               random_state=RANDOM_STATE, n_jobs=N_JOBS),
        {"max_depth"       : [6, 8, 10],
         "min_samples_split": [5, 10, 20]},
        cv=skf, scoring="roc_auc", n_jobs=1, refit=True,
    )
    gs_rf.fit(X_tr, y_tr)
    results[label] = {
        "best_estimator": gs_rf.best_estimator_,
        "best_params"   : gs_rf.best_params_,
        "cv_auc"        : float(gs_rf.best_score_),
        "elapsed"       : time.time() - t0,
    }
    _save(gs_rf.best_estimator_, f"adult_{label}_tuned.pkl")
    print(f"    best={gs_rf.best_params_}  cv_auc={gs_rf.best_score_:.4f}  "
          f"[{results[label]['elapsed']:.1f}s]")

    # ── XGBoost — manual grid (depth×lr×child_wt = 2×3×3 = 18 combos) ────────
    if _XGB_OK:
        label = "XGBoost"
        print(f"  [{label}] Manual grid: depth×lr×min_child = 2×3×3 = 18 combos")
        t0 = time.time()
        xgb_grid = {
            "max_depth"       : [4, 6],
            "learning_rate"   : [0.05, 0.1, 0.15],
            "min_child_weight": [1, 3, 5],
        }
        best_p, best_m, best_cv = _make_grid_xgb(xgb_grid,
                                                   scale_pos_weight=spw)
        results[label] = {
            "best_estimator": best_m,
            "best_params"   : best_p,
            "cv_auc"        : best_cv,
            "elapsed"       : time.time() - t0,
        }
        _save(best_m, f"adult_{label}_tuned.pkl")
        print(f"    best={best_p}  cv_auc={best_cv:.4f}  "
              f"[{results[label]['elapsed']:.1f}s]")

    print(f"\n  ✅ Adult tuning done — {len(results)} models\n")
    gc.collect()
    return {"results": results, "X_te": X_te, "y_te": y_te,
            "X_tr": X_tr, "y_tr": y_tr}

# =============================================================================
# 4 — INSURANCE (REGRESSION)
# =============================================================================

def tune_insurance() -> dict:
    print("\n" + "█" * 60)
    print("  INSURANCE — RandomForest tuning  (GridSearchCV cv=3)")
    print("  LinearRegression kept as-is (no tuning needed)")
    print("█" * 60)

    X_tr, X_te, y_tr, y_te, y_raw = _load_reg()
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = {}

    # ── LinearRegression — refit as-is, no tuning ─────────────────────────────
    lr = LinearRegression(n_jobs=N_JOBS)
    lr.fit(X_tr, y_tr)
    results["LinearRegression"] = {
        "best_estimator": lr,
        "best_params"   : {},
        "cv_r2"         : float(lr.score(X_tr, y_tr)),   # proxy — not CV
        "elapsed"       : 0.0,
        "note"          : "No tuning — kept as baseline",
    }
    _save(lr, "insurance_LinearRegression_tuned.pkl")
    print(f"  [LinearRegression] Kept as-is — R²_train={lr.score(X_tr,y_tr):.4f}")

    # ── RandomForest Regressor — GridSearch (18 combos × 3 = 54 fits) ─────────
    label = "RandomForest"
    print(f"\n  [{label}] Grid: trees×depth×feat = 2×3×3 = 18 fits × 3 folds = 54")
    t0 = time.time()
    gs_rf = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=N_JOBS),
        {"n_estimators": [50, 100],
         "max_depth"   : [6, 8, 10],
         "max_features": ["sqrt", 0.5, 0.8]},
        cv=kf, scoring="r2", n_jobs=1, refit=True,
    )
    gs_rf.fit(X_tr, y_tr)
    results[label] = {
        "best_estimator": gs_rf.best_estimator_,
        "best_params"   : gs_rf.best_params_,
        "cv_r2"         : float(gs_rf.best_score_),
        "elapsed"       : time.time() - t0,
    }
    _save(gs_rf.best_estimator_, f"insurance_{label}_tuned.pkl")
    print(f"    best={gs_rf.best_params_}  cv_R²={gs_rf.best_score_:.4f}  "
          f"[{results[label]['elapsed']:.1f}s]")

    print(f"\n  ✅ Insurance tuning done — {len(results)} models\n")
    gc.collect()
    return {"results": results, "X_te": X_te, "y_te": y_te,
            "y_tr": y_tr, "y_raw": y_raw}

# =============================================================================
# 5 — COIL 2000 CLUSTERING
# =============================================================================

def tune_coil() -> dict:
    """
    Tune KMeans: K=2–10, init=['k-means++','random'].
    Also compare PCA variance 0.90 vs 0.95 on the full scaled dataset.
    UNSUPERVISED — silhouette is the only meaningful metric here.
    """
    print("\n" + "█" * 60)
    print("  COIL — KMeans tuning  K=[2–10] × init=[k-means++, random]")
    print("  Also: PCA var=0.90 vs 0.95")
    print("█" * 60)

    X_pca_95, X_sc, y_coil = _load_coil()

    # ── PCA 0.90 variant — refit on scaled data ───────────────────────────────
    print("  [PCA] Fitting PCA(0.90) and PCA(0.95) on scaled data...")
    pca_90 = PCA(n_components=0.90, random_state=RANDOM_STATE)
    X_pca_90 = pca_90.fit_transform(X_sc).astype("float32")
    # PCA 0.95 is already in coil_pca.npz (X_pca_95)
    print(f"    PCA(0.95) → {X_pca_95.shape[1]} components")
    print(f"    PCA(0.90) → {X_pca_90.shape[1]} components")

    combos = []
    for pca_label, X_in in [("pca95", X_pca_95), ("pca90", X_pca_90)]:
        for init in ["k-means++", "random"]:
            for k in range(2, 11):
                combos.append((pca_label, X_in, init, k))

    best_sil     = -1.0
    best_k       = None
    best_init    = None
    best_pca     = None
    best_model   = None
    k_results    = {}   # (pca_label, init, k) → {sil, inertia}

    with tqdm(combos, desc="  COIL KMeans grid", ncols=68) as pbar:
        for pca_label, X_in, init, k in pbar:
            pbar.set_postfix_str(f"{pca_label} init={init} K={k}")
            t0 = time.time()
            km = KMeans(n_clusters=k, init=init, n_init=10,
                        max_iter=300, random_state=RANDOM_STATE)
            labels  = km.fit_predict(X_in)
            sil     = silhouette_score(X_in, labels, sample_size=2000,
                                       random_state=RANDOM_STATE)
            inertia = float(km.inertia_)

            key = (pca_label, init, k)
            k_results[key] = {
                "silhouette": sil,
                "inertia"   : inertia,
                "elapsed"   : time.time() - t0,
                "n_comps"   : X_in.shape[1],
            }

            if sil > best_sil:
                best_sil   = sil
                best_k     = k
                best_init  = init
                best_pca   = pca_label
                best_model = km

            pbar.set_postfix_str(
                f"K={k} sil={sil:.4f} best={best_sil:.4f}"
            )

    _save(best_model, "coil_kmeans_tuned.pkl")
    np.save(
        os.path.join(DATA_PROC_DIR, "coil_cluster_labels_tuned.npy"),
        best_model.labels_,
    )
    # Save best PCA variant used
    if best_pca == "pca90":
        _save(pca_90, "coil_pca90_tuned.pkl")
        np.save(os.path.join(DATA_PROC_DIR, "coil_pca90.npy"), X_pca_90)

    print(f"\n  Best: K={best_k}  init='{best_init}'  "
          f"pca={best_pca}  silhouette={best_sil:.4f}")
    print(f"  ✅ COIL tuning done\n")
    gc.collect()

    return {
        "k_results" : k_results,
        "best_k"    : best_k,
        "best_init" : best_init,
        "best_pca"  : best_pca,
        "best_sil"  : best_sil,
        "best_model": best_model,
        "y_labels"  : y_coil,
    }

# =============================================================================
# MAIN
# =============================================================================

def run_all_tuning() -> dict:
    """Tune all datasets sequentially. Returns all tuning results."""
    print("\n" + "═" * 60)
    print("  PHASE 4a — HYPERPARAMETER TUNING")
    print(f"  XGB: {XGB_DEVICE}  |  CV folds: {CV_FOLDS}  |  n_jobs: {N_JOBS}")
    print("═" * 60)

    t_total = time.time()
    results = {}

    results["heart"]     = tune_heart()
    results["diabetes"]  = tune_diabetes()
    results["adult"]     = tune_adult()
    results["insurance"] = tune_insurance()
    results["coil"]      = tune_coil()

    elapsed = time.time() - t_total
    print("═" * 60)
    print(f"  Phase 4a complete  |  Total: {elapsed:.1f}s")
    print(f"  Tuned models → {PHASE4_DIR}")
    print("═" * 60 + "\n")
    return results


if __name__ == "__main__":
    run_all_tuning()
