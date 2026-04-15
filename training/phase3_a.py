"""
phase3_a.py — Model Training
=============================
Phase 3: Train all models using ONLY the preprocessed data from Phase 2.
No preprocessing, no feature selection, no data modification.

Data loaded from:
  data/processed/*.npz  — X_train, X_test, y_train, y_test
  models/*.pkl          — scalers, encoders, feature lists (read-only)

Models saved to:
  models/phase3/        — one .pkl per trained model

Datasets & models:
  Heart Disease   → LR, DT, RF, XGB, KNN, NB, MLP  (7 classifiers)
  Diabetes        → RF, XGB, LR                      (3 classifiers)
  Adult Income    → RF, XGB                          (2 classifiers)
  Insurance       → LinearReg, RidgeReg, RF Regressor (3 regressors)
  COIL 2000       → KMeans clustering ONLY (PCA output)

Hardware: RTX 2050 4GB | i5-11th Gen | 8GB RAM
"""

import os
import gc
import sys
import time
import warnings
import numpy as np
import joblib
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── sklearn classifiers ───────────────────────────────────────────────────────
from sklearn.linear_model  import LogisticRegression, LinearRegression, Ridge
from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors     import KNeighborsClassifier
from sklearn.naive_bayes   import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.cluster       import KMeans
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold

# ── XGBoost with GPU fallback ─────────────────────────────────────────────────
try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False
    print("[WARN] XGBoost not installed — XGB models will be skipped.")

# ── Project root ──────────────────────────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.config import (
    DATA_PROC_DIR, MODELS_DIR, RANDOM_STATE,
    N_JOBS, CV_FOLDS_SMALL, CV_FOLDS_LARGE,
    RF_N_ESTIMATORS, RF_MAX_DEPTH, DT_MAX_DEPTH,
    XGB_N_ESTIMATORS, XGB_MAX_DEPTH, XGB_LEARNING_RATE,
    MLP_HIDDEN_LAYERS, MLP_MAX_ITER, MLP_N_ITER_NO_CHANGE,
    OVERFIT_GAP_THRESHOLD, UNDERFIT_THRESHOLD,
)

# ── Output directory ──────────────────────────────────────────────────────────
PHASE3_MODELS_DIR = os.path.join(MODELS_DIR, "phase3")
os.makedirs(PHASE3_MODELS_DIR, exist_ok=True)

# =============================================================================
# GPU DETECTION (XGBoost 2.x API)
# =============================================================================

def _detect_xgb_device() -> str:
    """Return 'cuda' if RTX 2050 is available, else 'cpu'."""
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, timeout=5
        )
        if result.returncode == 0 and _XGB_AVAILABLE:
            # XGBoost 2.x: use device='cuda', tree_method='hist'
            return "cuda"
    except Exception:
        pass
    return "cpu"

XGB_DEVICE = _detect_xgb_device()
print(f"[Config] XGBoost device : {XGB_DEVICE}")
print(f"[Config] n_jobs          : {N_JOBS}")
print(f"[Config] RF estimators   : {RF_N_ESTIMATORS}  max_depth={RF_MAX_DEPTH}")
print()

# =============================================================================
# DATA LOADERS  — load exactly what Phase 2 saved, nothing else
# =============================================================================

def load_classification_data(name: str):
    """
    Load X_train, X_test, y_train, y_test from Phase 2 NPZ files.
    Upcasts to float32/int32 — sklearn prefers these over float64/int8.
    Returns (X_train, X_test, y_train, y_test).
    """
    tr = np.load(os.path.join(DATA_PROC_DIR, f"{name}_train.npz"))
    te = np.load(os.path.join(DATA_PROC_DIR, f"{name}_test.npz"))
    X_train = tr["X"].astype("float32")
    y_train = tr["y"].astype("int32")
    X_test  = te["X"].astype("float32")
    y_test  = te["y"].astype("int32")
    return X_train, X_test, y_train, y_test


def load_regression_data():
    """Load insurance data. y is already log1p-transformed."""
    tr = np.load(os.path.join(DATA_PROC_DIR, "insurance_train.npz"))
    te = np.load(os.path.join(DATA_PROC_DIR, "insurance_test.npz"))
    X_train  = tr["X"].astype("float32")
    y_train  = tr["y"].astype("float32")
    X_test   = te["X"].astype("float32")
    y_test   = te["y"].astype("float32")
    # Raw dollar values for back-transformed RMSE evaluation
    y_raw_test = np.load(
        os.path.join(DATA_PROC_DIR, "insurance_y_raw_test.npy")
    ).astype("float32")
    return X_train, X_test, y_train, y_test, y_raw_test


def load_coil_pca_data():
    """Load COIL PCA output (full dataset — for KMeans clustering only)."""
    d = np.load(os.path.join(DATA_PROC_DIR, "coil_pca.npz"))
    return d["X"].astype("float32"), d["y"].astype("int32")

# =============================================================================
# SHARED UTILITIES
# =============================================================================

def _check_overfit(train_score: float, cv_mean: float, name: str) -> str:
    """Flag overfitting or underfitting based on train vs CV gap."""
    gap = train_score - cv_mean
    if train_score < UNDERFIT_THRESHOLD:
        return f"⚠️  UNDERFIT  (train={train_score:.3f})"
    if gap > OVERFIT_GAP_THRESHOLD:
        return f"⚠️  OVERFIT   (gap={gap:.3f})"
    return f"✅ GOOD      (gap={gap:.3f})"


def _save_model(model, filename: str) -> None:
    path = os.path.join(PHASE3_MODELS_DIR, filename)
    joblib.dump(model, path)


def _build_xgb_clf(scale_pos_weight=None) -> "xgb.XGBClassifier":
    """Build XGBClassifier respecting hardware caps and GPU flag."""
    params = dict(
        n_estimators   = XGB_N_ESTIMATORS,
        max_depth      = XGB_MAX_DEPTH,
        learning_rate  = XGB_LEARNING_RATE,
        subsample      = 0.8,
        colsample_bytree = 0.8,
        eval_metric    = "logloss",
        early_stopping_rounds = 20,
        random_state   = RANDOM_STATE,
        tree_method    = "hist",
        device         = XGB_DEVICE,
        verbosity      = 0,
        n_jobs         = N_JOBS,
    )
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return xgb.XGBClassifier(**params)


def _build_xgb_reg() -> "xgb.XGBRegressor":
    return xgb.XGBRegressor(
        n_estimators     = XGB_N_ESTIMATORS,
        max_depth        = XGB_MAX_DEPTH,
        learning_rate    = XGB_LEARNING_RATE,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        early_stopping_rounds = 20,
        eval_metric      = "rmse",
        random_state     = RANDOM_STATE,
        tree_method      = "hist",
        device           = XGB_DEVICE,
        verbosity        = 0,
        n_jobs           = N_JOBS,
    )

# =============================================================================
# DATASET 1 — HEART DISEASE  (7 classifiers, cv=5)
# =============================================================================

def train_heart() -> dict:
    """
    Train 7 classifiers on Heart Disease dataset.
    CV=5 (small dataset — 303 rows total, 242 train).
    Returns results dict with model, predictions, cv_scores.
    """
    print("\n" + "█" * 62)
    print("  HEART DISEASE — 7 Classifiers  (242 train | 61 test)")
    print("█" * 62)

    X_train, X_test, y_train, y_test = load_classification_data("heart")
    skf = StratifiedKFold(n_splits=CV_FOLDS_SMALL, shuffle=True,
                          random_state=RANDOM_STATE)

    # Class distribution for reporting
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    print(f"  Train class dist: 0={neg}  1={pos}")

    # ── Model definitions ─────────────────────────────────────────────────────
    model_defs = {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs",
            random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=DT_MAX_DEPTH, random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
        "NaiveBayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=N_JOBS),
        "MLP": MLPClassifier(
            hidden_layer_sizes=MLP_HIDDEN_LAYERS, max_iter=MLP_MAX_ITER,
            early_stopping=True, n_iter_no_change=MLP_N_ITER_NO_CHANGE,
            validation_fraction=0.1, alpha=0.01,
            random_state=RANDOM_STATE
        ),
    }
    if _XGB_AVAILABLE:
        model_defs["XGBoost"] = _build_xgb_clf()

    results = {}

    with tqdm(model_defs.items(), desc="  Heart models", ncols=70) as pbar:
        for model_name, model in pbar:
            pbar.set_postfix_str(model_name)
            t0 = time.time()

            # ── Cross-validation on TRAIN ONLY ────────────────────────────────
            if model_name == "XGBoost":
                # XGB needs eval_set for early stopping — use manual val split
                from sklearn.model_selection import train_test_split
                Xtr2, Xval, ytr2, yval = train_test_split(
                    X_train, y_train, test_size=0.2,
                    stratify=y_train, random_state=RANDOM_STATE
                )
                model.fit(Xtr2, ytr2,
                          eval_set=[(Xval, yval)], verbose=False)
                # CV without early stopping for fair comparison
                xgb_cv = xgb.XGBClassifier(
                    n_estimators=model.best_iteration or 100,
                    max_depth=XGB_MAX_DEPTH, learning_rate=XGB_LEARNING_RATE,
                    subsample=0.8, colsample_bytree=0.8,
                    tree_method="hist", device=XGB_DEVICE,
                    verbosity=0, n_jobs=N_JOBS, random_state=RANDOM_STATE
                )
                cv_scores = cross_val_score(
                    xgb_cv, X_train, y_train, cv=skf,
                    scoring="roc_auc", n_jobs=N_JOBS
                )
                # Refit full XGB on all train data
                model.fit(X_train, y_train,
                          eval_set=[(Xval, yval)], verbose=False)
            else:
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=skf,
                    scoring="roc_auc", n_jobs=N_JOBS
                )
                model.fit(X_train, y_train)

            # ── Predictions ───────────────────────────────────────────────────
            y_pred       = model.predict(X_test)
            y_pred_proba = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba") else None
            )
            train_score = model.score(X_train, y_train)
            elapsed = time.time() - t0

            results[model_name] = {
                "model"        : model,
                "y_pred"       : y_pred,
                "y_pred_proba" : y_pred_proba,
                "cv_scores"    : cv_scores,
                "cv_mean"      : float(cv_scores.mean()),
                "cv_std"       : float(cv_scores.std()),
                "train_score"  : train_score,
                "elapsed"      : elapsed,
                "overfit_flag" : _check_overfit(train_score, cv_scores.mean(),
                                                model_name),
            }
            _save_model(model, f"heart_{model_name}.pkl")
            pbar.set_postfix_str(
                f"{model_name} cv={cv_scores.mean():.3f} [{elapsed:.1f}s]"
            )

    print(f"  ✅ Heart training done — {len(results)} models saved\n")
    gc.collect()
    return {"y_test": y_test, "results": results}

# =============================================================================
# DATASET 2 — CDC DIABETES  (3 classifiers, cv=3 — large dataset)
# =============================================================================

def train_diabetes() -> dict:
    """
    Train 3 classifiers on CDC Diabetes dataset.
    CV=3 (39,999 rows — speed constraint on 8GB RAM).
    class_weight='balanced' for 86/14 imbalance.
    """
    print("\n" + "█" * 62)
    print("  CDC DIABETES — 3 Classifiers  (39,999 train | 10,000 test)")
    print("  class_weight='balanced'  |  cv=3")
    print("█" * 62)

    X_train, X_test, y_train, y_test = load_classification_data("diabetes")
    skf = StratifiedKFold(n_splits=CV_FOLDS_LARGE, shuffle=True,
                          random_state=RANDOM_STATE)

    pos = int(y_train.sum())
    neg = len(y_train) - pos
    spw = neg / pos   # scale_pos_weight for XGBoost
    print(f"  Train class dist: 0={neg}  1={pos}  spw={spw:.1f}")

    model_defs = {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced",
            solver="lbfgs", random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
    }
    if _XGB_AVAILABLE:
        model_defs["XGBoost"] = _build_xgb_clf(scale_pos_weight=spw)

    results = {}

    with tqdm(model_defs.items(), desc="  Diabetes models", ncols=70) as pbar:
        for model_name, model in pbar:
            pbar.set_postfix_str(model_name)
            t0 = time.time()

            if model_name == "XGBoost":
                from sklearn.model_selection import train_test_split
                Xtr2, Xval, ytr2, yval = train_test_split(
                    X_train, y_train, test_size=0.15,
                    stratify=y_train, random_state=RANDOM_STATE
                )
                model.fit(Xtr2, ytr2,
                          eval_set=[(Xval, yval)], verbose=False)
                xgb_cv = xgb.XGBClassifier(
                    n_estimators=model.best_iteration or 100,
                    max_depth=XGB_MAX_DEPTH, learning_rate=XGB_LEARNING_RATE,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=spw,
                    tree_method="hist", device=XGB_DEVICE,
                    verbosity=0, n_jobs=N_JOBS, random_state=RANDOM_STATE
                )
                cv_scores = cross_val_score(
                    xgb_cv, X_train, y_train, cv=skf,
                    scoring="roc_auc", n_jobs=N_JOBS
                )
                model.fit(X_train, y_train,
                          eval_set=[(Xval, yval)], verbose=False)
            else:
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=skf,
                    scoring="roc_auc", n_jobs=N_JOBS
                )
                model.fit(X_train, y_train)

            y_pred       = model.predict(X_test)
            y_pred_proba = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba") else None
            )
            train_score = model.score(X_train, y_train)
            elapsed = time.time() - t0

            results[model_name] = {
                "model"        : model,
                "y_pred"       : y_pred,
                "y_pred_proba" : y_pred_proba,
                "cv_scores"    : cv_scores,
                "cv_mean"      : float(cv_scores.mean()),
                "cv_std"       : float(cv_scores.std()),
                "train_score"  : train_score,
                "elapsed"      : elapsed,
                "overfit_flag" : _check_overfit(train_score, cv_scores.mean(),
                                                model_name),
            }
            _save_model(model, f"diabetes_{model_name}.pkl")
            pbar.set_postfix_str(
                f"{model_name} cv={cv_scores.mean():.3f} [{elapsed:.1f}s]"
            )

    print(f"  ✅ Diabetes training done — {len(results)} models saved\n")
    gc.collect()
    return {"y_test": y_test, "results": results}

# =============================================================================
# DATASET 3 — ADULT INCOME  (2 classifiers, cv=5)
# =============================================================================

def train_adult() -> dict:
    """
    Train 2 classifiers on Adult Income dataset.
    CV=5 (26,048 train rows — manageable).
    class_weight='balanced' for 76/24 imbalance.
    """
    print("\n" + "█" * 62)
    print("  ADULT INCOME — 2 Classifiers  (26,048 train | 6,513 test)")
    print("  class_weight='balanced'  |  cv=5")
    print("█" * 62)

    X_train, X_test, y_train, y_test = load_classification_data("adult")
    skf = StratifiedKFold(n_splits=CV_FOLDS_SMALL, shuffle=True,
                          random_state=RANDOM_STATE)

    pos = int(y_train.sum())
    neg = len(y_train) - pos
    spw = neg / pos
    print(f"  Train class dist: 0={neg}  1={pos}  spw={spw:.1f}")

    model_defs = {
        "RandomForest": RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
    }
    if _XGB_AVAILABLE:
        model_defs["XGBoost"] = _build_xgb_clf(scale_pos_weight=spw)

    results = {}

    with tqdm(model_defs.items(), desc="  Adult models", ncols=70) as pbar:
        for model_name, model in pbar:
            pbar.set_postfix_str(model_name)
            t0 = time.time()

            if model_name == "XGBoost":
                from sklearn.model_selection import train_test_split
                Xtr2, Xval, ytr2, yval = train_test_split(
                    X_train, y_train, test_size=0.15,
                    stratify=y_train, random_state=RANDOM_STATE
                )
                model.fit(Xtr2, ytr2,
                          eval_set=[(Xval, yval)], verbose=False)
                xgb_cv = xgb.XGBClassifier(
                    n_estimators=model.best_iteration or 100,
                    max_depth=XGB_MAX_DEPTH, learning_rate=XGB_LEARNING_RATE,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=spw,
                    tree_method="hist", device=XGB_DEVICE,
                    verbosity=0, n_jobs=N_JOBS, random_state=RANDOM_STATE
                )
                cv_scores = cross_val_score(
                    xgb_cv, X_train, y_train, cv=skf,
                    scoring="roc_auc", n_jobs=N_JOBS
                )
                model.fit(X_train, y_train,
                          eval_set=[(Xval, yval)], verbose=False)
            else:
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=skf,
                    scoring="roc_auc", n_jobs=N_JOBS
                )
                model.fit(X_train, y_train)

            y_pred       = model.predict(X_test)
            y_pred_proba = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba") else None
            )
            train_score = model.score(X_train, y_train)
            elapsed = time.time() - t0

            results[model_name] = {
                "model"        : model,
                "y_pred"       : y_pred,
                "y_pred_proba" : y_pred_proba,
                "cv_scores"    : cv_scores,
                "cv_mean"      : float(cv_scores.mean()),
                "cv_std"       : float(cv_scores.std()),
                "train_score"  : train_score,
                "elapsed"      : elapsed,
                "overfit_flag" : _check_overfit(train_score, cv_scores.mean(),
                                                model_name),
            }
            _save_model(model, f"adult_{model_name}.pkl")
            pbar.set_postfix_str(
                f"{model_name} cv={cv_scores.mean():.3f} [{elapsed:.1f}s]"
            )

    print(f"  ✅ Adult training done — {len(results)} models saved\n")
    gc.collect()
    return {"y_test": y_test, "results": results}

# =============================================================================
# DATASET 4 — INSURANCE (3 regressors, cv=5, KFold)
# =============================================================================

def train_insurance() -> dict:
    """
    Train 3 regression models on Insurance dataset.
    y is in log1p scale — predictions back-transformed for reporting.
    KFold cv=5 (regression, no stratify needed).
    """
    print("\n" + "█" * 62)
    print("  INSURANCE — 3 Regressors  (1,069 train | 268 test)")
    print("  y = log1p(charges)  |  metrics on original $ scale")
    print("█" * 62)

    X_train, X_test, y_train, y_test, y_raw_test = load_regression_data()
    kf = KFold(n_splits=CV_FOLDS_SMALL, shuffle=True,
               random_state=RANDOM_STATE)

    model_defs = {
        "LinearRegression": LinearRegression(n_jobs=N_JOBS),
        "Ridge"           : Ridge(alpha=1.0),
        "RandomForest"    : RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
    }

    results = {}

    with tqdm(model_defs.items(), desc="  Insurance models", ncols=70) as pbar:
        for model_name, model in pbar:
            pbar.set_postfix_str(model_name)
            t0 = time.time()

            cv_scores = cross_val_score(
                model, X_train, y_train, cv=kf,
                scoring="r2", n_jobs=N_JOBS
            )
            model.fit(X_train, y_train)

            y_pred_log    = model.predict(X_test)
            y_pred_dollar = np.expm1(y_pred_log).clip(0)   # back-transform
            train_score   = model.score(X_train, y_train)   # R² on log scale
            elapsed       = time.time() - t0

            results[model_name] = {
                "model"          : model,
                "y_pred_log"     : y_pred_log,
                "y_pred_dollar"  : y_pred_dollar,
                "y_raw_test"     : y_raw_test,
                "cv_scores"      : cv_scores,
                "cv_mean"        : float(cv_scores.mean()),
                "cv_std"         : float(cv_scores.std()),
                "train_r2"       : train_score,
                "elapsed"        : elapsed,
                "overfit_flag"   : _check_overfit(
                    train_score, cv_scores.mean(), model_name
                ),
            }
            _save_model(model, f"insurance_{model_name}.pkl")
            pbar.set_postfix_str(
                f"{model_name} cv_R²={cv_scores.mean():.3f} [{elapsed:.1f}s]"
            )

    print(f"  ✅ Insurance training done — {len(results)} models saved\n")
    gc.collect()
    return {"y_test": y_test, "y_raw_test": y_raw_test, "results": results}

# =============================================================================
# DATASET 5 — COIL 2000  (KMeans clustering ONLY — PCA output)
# =============================================================================

def train_coil_kmeans(k_range: tuple = (2, 8)) -> dict:
    """
    KMeans clustering on COIL 2000 PCA output (16 components).
    Tests K = k_range[0] to k_range[1] and selects best K via silhouette.
    This is UNSUPERVISED — y labels are NOT used in fitting.

    NOTE: coil_pca.npz covers the full dataset (5,822 rows).
    This is correct for clustering — no train/test split needed.
    """
    print("\n" + "█" * 62)
    print("  COIL 2000 — KMeans Clustering  (5,822 rows | 16 PCA dims)")
    print(f"  Testing K = {k_range[0]} to {k_range[1]}")
    print("█" * 62)

    from sklearn.metrics import silhouette_score

    X_pca, y_labels = load_coil_pca_data()
    print(f"  Input shape : {X_pca.shape}")
    print(f"  y dist (ref): 0={int((y_labels==0).sum())}  "
          f"1={int((y_labels==1).sum())}  (NOT used in fitting)")

    k_results = {}
    best_k, best_score, best_model = None, -1.0, None

    k_values = list(range(k_range[0], k_range[1] + 1))
    with tqdm(k_values, desc="  KMeans K search", ncols=70) as pbar:
        for k in pbar:
            pbar.set_postfix_str(f"K={k}")
            t0 = time.time()
            km = KMeans(
                n_clusters=k, init="k-means++",
                n_init=10, max_iter=300,
                random_state=RANDOM_STATE
            )
            labels   = km.fit_predict(X_pca)
            sil      = silhouette_score(X_pca, labels, sample_size=2000,
                                        random_state=RANDOM_STATE)
            inertia  = float(km.inertia_)
            elapsed  = time.time() - t0

            k_results[k] = {
                "model"    : km,
                "labels"   : labels,
                "silhouette": sil,
                "inertia"  : inertia,
                "elapsed"  : elapsed,
            }
            if sil > best_score:
                best_k, best_score, best_model = k, sil, km

            pbar.set_postfix_str(f"K={k} sil={sil:.4f} [{elapsed:.1f}s]")

    # Save best KMeans model
    _save_model(best_model, "coil_kmeans_best.pkl")

    # Save cluster labels for best K
    np.save(
        os.path.join(DATA_PROC_DIR, "coil_cluster_labels.npy"),
        k_results[best_k]["labels"]
    )

    print(f"\n  Best K={best_k}  silhouette={best_score:.4f}")
    print(f"  ✅ COIL KMeans done — best model saved\n")
    gc.collect()
    return {
        "k_results"  : k_results,
        "best_k"     : best_k,
        "best_score" : best_score,
        "best_model" : best_model,
        "X_pca"      : X_pca,
        "y_labels"   : y_labels,
    }

# =============================================================================
# MAIN — train all datasets sequentially (never simultaneously)
# =============================================================================

def run_all_training() -> dict:
    """
    Train all datasets one at a time with explicit GC between each.
    Returns all_results dict passed directly to phase3_b.py evaluation.
    """
    print("\n" + "═" * 62)
    print("  PHASE 3a — MODEL TRAINING")
    print(f"  XGB device: {XGB_DEVICE} | RF cap: {RF_N_ESTIMATORS} trees")
    print("═" * 62)

    total_start = time.time()
    all_results = {}

    all_results["heart"]     = train_heart()
    all_results["diabetes"]  = train_diabetes()
    all_results["adult"]     = train_adult()
    all_results["insurance"] = train_insurance()
    all_results["coil"]      = train_coil_kmeans()

    total_elapsed = time.time() - total_start
    print("\n" + "═" * 62)
    print(f"  Phase 3a complete  |  Total time: {total_elapsed:.1f}s")
    print(f"  Models saved to  : models/phase3/")
    print("═" * 62 + "\n")

    return all_results


if __name__ == "__main__":
    all_results = run_all_training()
