"""
phase3_b.py — Model Evaluation & Comparison
=============================================
Phase 3: Evaluate all trained models using test data ONLY.
No retraining. No data modification. Pure evaluation.

Input : all_results dict from phase3_a.run_all_training()
Output: printed comparison tables + best model identification
        CSV reports saved to models/phase3/reports/
"""

import os
import sys
import numpy as np
import warnings

warnings.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.metrics import silhouette_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.config import MODELS_DIR

REPORT_DIR = os.path.join(MODELS_DIR, "phase3", "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# ── Column widths for aligned console tables ───────────────────────────────────
W_NAME  = 22
W_NUM   = 8

# =============================================================================
# UTILITY PRINTERS
# =============================================================================

def _header(title: str) -> None:
    print("\n" + "═" * 65)
    print(f"  {title}")
    print("═" * 65)


def _row_sep(cols: int = 7) -> str:
    return "  " + "─" * (W_NAME + cols * (W_NUM + 2))


def _fmt(val, decimals=4) -> str:
    if val is None:
        return " " * W_NUM
    return f"{val:.{decimals}f}".rjust(W_NUM)

# =============================================================================
# CLASSIFICATION EVALUATION
# =============================================================================

def evaluate_classifiers(
    dataset_name: str,
    dataset_results: dict,
    priority_metric: str = "roc_auc",
) -> dict:
    """
    Evaluate all classifiers for a dataset.
    Computes: Accuracy, Precision, Recall, F1, ROC-AUC, CV-AUC.
    Prints confusion matrix for best model.
    Returns summary dict with best model name and metrics.
    """
    _header(f"{dataset_name.upper()} — Classification Evaluation")

    y_test  = dataset_results["y_test"]
    results = dataset_results["results"]

    # ── Table header ──────────────────────────────────────────────────────────
    cols = ["Accuracy", "Precision", "Recall", "F1", "AUC", "CV-AUC", "Gap"]
    print(f"\n  {'Model':<{W_NAME}}", end="")
    for c in cols:
        print(f"  {c:>{W_NUM}}", end="")
    print()
    print(_row_sep(len(cols)))

    rows       = []
    best_name  = None
    best_auc   = -1.0

    for model_name, r in results.items():
        y_pred       = r["y_pred"]
        y_proba      = r.get("y_pred_proba")

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_proba) if y_proba is not None else None
        cv   = r["cv_mean"]
        gap  = r["train_score"] - cv   # positive = overfit tendency

        rows.append({
            "model"    : model_name,
            "accuracy" : acc,
            "precision": prec,
            "recall"   : rec,
            "f1"       : f1,
            "roc_auc"  : auc,
            "cv_auc"   : cv,
            "cv_std"   : r["cv_std"],
            "gap"       : gap,
            "train_score": r["train_score"],
            "elapsed"  : r["elapsed"],
            "overfit"  : r["overfit_flag"],
        })

        # Determine best model
        primary = auc if auc is not None else f1
        if primary > best_auc:
            best_auc  = primary
            best_name = model_name

        # Print row
        flag = " ⚠️" if gap > 0.10 else ""
        print(
            f"  {model_name:<{W_NAME}}"
            f"  {_fmt(acc)}"
            f"  {_fmt(prec)}"
            f"  {_fmt(rec)}"
            f"  {_fmt(f1)}"
            f"  {_fmt(auc)}"
            f"  {_fmt(cv)}±{r['cv_std']:.3f}"
            f"  {gap:+.3f}{flag}"
        )

    print(_row_sep(len(cols)))

    # ── Best model ────────────────────────────────────────────────────────────
    best = results[best_name]
    print(f"\n  🏆 Best model : {best_name}  (AUC={best_auc:.4f})")
    print(f"     CV AUC     : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
    print(f"     Status     : {best['overfit_flag']}")
    print(f"     Train time : {best['elapsed']:.1f}s")

    # ── Confusion matrix (best model) ─────────────────────────────────────────
    cm = confusion_matrix(y_test, best["y_pred"])
    print(f"\n  Confusion Matrix ({best_name}):")
    print(f"    {'':>10}  Pred 0   Pred 1")
    print(f"    Actual 0 : {cm[0,0]:6d}   {cm[0,1]:6d}")
    print(f"    Actual 1 : {cm[1,0]:6d}   {cm[1,1]:6d}")
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"    Sensitivity (Recall)  : {sensitivity:.4f}")
    print(f"    Specificity           : {specificity:.4f}")

    # ── Overfitting summary ───────────────────────────────────────────────────
    print(f"\n  Overfitting check (train_acc vs CV_AUC gap):")
    for r in rows:
        print(f"    {r['model']:<22}: train={r['train_score']:.4f}  "
              f"cv={r['cv_auc']:.4f}  {r['overfit']}")

    # ── Save CSV report ───────────────────────────────────────────────────────
    import csv
    import os

    report_path = os.path.join(REPORT_DIR, f"{dataset_name}_comparison.csv")

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        # Remove "model" key from fieldnames
        fieldnames = [k for k in rows[0].keys() if k != "model"]
    
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            row_out = {k: v for k, v in row.items() if k != "model"}
        writer.writerow(row_out)
    print(f"\n  Report saved → {report_path}")

    return {
        "best_model"  : best_name,
        "best_auc"    : best_auc,
        "rows"        : rows,
        "best_results": best,
    }

# =============================================================================
# REGRESSION EVALUATION
# =============================================================================

def evaluate_regressors(dataset_results: dict) -> dict:
    """
    Evaluate regression models on Insurance dataset.
    Reports R², RMSE, MAE on both log scale and original dollar scale.
    """
    _header("INSURANCE — Regression Evaluation")

    results   = dataset_results["results"]
    y_raw     = dataset_results["y_raw_test"]  # original dollar values

    cols = ["R²(log)", "CV-R²", "RMSE($)", "MAE($)", "Gap", "Time"]
    print(f"\n  {'Model':<{W_NAME}}", end="")
    for c in cols:
        print(f"  {c:>{W_NUM}}", end="")
    print()
    print(_row_sep(len(cols)))

    rows       = []
    best_name  = None
    best_r2    = -999.0

    for model_name, r in results.items():
        y_pred_log    = r["y_pred_log"]
        y_pred_dollar = r["y_pred_dollar"]
        cv            = r["cv_mean"]

        r2_log   = r2_score(dataset_results["y_test"], y_pred_log)
        rmse_usd = float(np.sqrt(mean_squared_error(y_raw, y_pred_dollar)))
        mae_usd  = float(mean_absolute_error(y_raw, y_pred_dollar))
        gap      = r["train_r2"] - cv

        rows.append({
            "model"    : model_name,
            "r2_log"   : r2_log,
            "cv_r2"    : cv,
            "cv_std"   : r["cv_std"],
            "rmse_usd" : rmse_usd,
            "mae_usd"  : mae_usd,
            "gap"      : gap,
            "train_r2" : r["train_r2"],
            "elapsed"  : r["elapsed"],
            "overfit"  : r["overfit_flag"],
        })

        if r2_log > best_r2:
            best_r2   = r2_log
            best_name = model_name

        flag = " ⚠️" if gap > 0.10 else ""
        print(
            f"  {model_name:<{W_NAME}}"
            f"  {_fmt(r2_log)}"
            f"  {_fmt(cv)}±{r['cv_std']:.3f}"
            f"  {rmse_usd:>8,.0f}"
            f"  {mae_usd:>8,.0f}"
            f"  {gap:+.3f}{flag}"
            f"  {r['elapsed']:>6.1f}s"
        )

    print(_row_sep(len(cols)))

    best = results[best_name]
    print(f"\n  🏆 Best model : {best_name}  (R²={best_r2:.4f})")
    print(f"     CV R²      : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
    print(f"     Status     : {best['overfit_flag']}")

    # ── Per-bucket residual check (smoker vs non-smoker) ─────────────────────
    print(f"\n  Residual check — prediction vs actual:")
    y_pred_best = best["y_pred_dollar"]
    errors      = y_pred_best - y_raw
    print(f"    Mean error  : ${errors.mean():>8,.2f}")
    print(f"    Max overest : ${errors.max():>8,.2f}")
    print(f"    Max underest: ${errors.min():>8,.2f}")
    within_20pct = float(np.mean(np.abs(errors / (y_raw + 1e-6)) < 0.20) * 100)
    print(f"    Within 20%  : {within_20pct:.1f}% of predictions")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    import csv
    import os

    report_path = os.path.join(REPORT_DIR, f"insurance_comparison.csv")

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        # Remove "model" key from fieldnames
        fieldnames = [k for k in rows[0].keys() if k != "model"]
    
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            row_out = {k: v for k, v in row.items() if k != "model"}
        writer.writerow(row_out)
    print(f"\n  Report saved → {report_path}")

    return {
        "best_model": best_name,
        "best_r2"   : best_r2,
        "rows"      : rows,
    }

# =============================================================================
# CLUSTERING EVALUATION
# =============================================================================

def evaluate_clustering(coil_results: dict) -> dict:
    """
    Evaluate KMeans results across all tested K values.
    Metrics: silhouette score, inertia, cluster size balance.
    """
    _header("COIL 2000 — KMeans Clustering Evaluation")

    k_results = coil_results["k_results"]
    best_k    = coil_results["best_k"]
    X_pca     = coil_results["X_pca"]
    y_labels  = coil_results["y_labels"]

    # ── K comparison table ────────────────────────────────────────────────────
    cols = ["K", "Silhouette", "Inertia", "Time"]
    print(f"\n  {'K':>4}  {'Silhouette':>12}  {'Inertia':>14}  {'Time':>6}")
    print("  " + "─" * 44)

    rows = []
    for k, r in sorted(k_results.items()):
        marker = " ←" if k == best_k else ""
        print(
            f"  {k:>4}  {r['silhouette']:>12.4f}  "
            f"{r['inertia']:>14,.1f}  {r['elapsed']:>5.1f}s{marker}"
        )
        rows.append({
            "k"         : k,
            "silhouette": r["silhouette"],
            "inertia"   : r["inertia"],
            "elapsed"   : r["elapsed"],
        })

    # ── Best K — cluster size analysis ───────────────────────────────────────
    best_labels = k_results[best_k]["labels"]
    print(f"\n  🏆 Best K = {best_k}  (silhouette={coil_results['best_score']:.4f})")
    print(f"\n  Cluster size breakdown (K={best_k}):")
    unique, counts = np.unique(best_labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        pct = count / len(best_labels) * 100
        bar = "█" * int(pct / 2)
        # Caravan policy rate within each cluster
        policy_rate = float(y_labels[best_labels == cluster_id].mean() * 100)
        print(
            f"    Cluster {cluster_id}: {count:5d} rows ({pct:5.1f}%)  "
            f"caravan_rate={policy_rate:.1f}%  {bar}"
        )

    # ── Integration hint ─────────────────────────────────────────────────────
    print(f"""
  Integration note (Phase 9):
    Each cluster maps to a socio-economic risk group.
    cluster_id → risk_label mapping will be defined after
    profiling cluster means in Phase 4 (hyperparameter tuning).
    For now: lower caravan_rate cluster = lower socio-economic risk.
""")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    import csv
    import os

    report_path = os.path.join(REPORT_DIR, f"coil_clustering_comparison.csv")

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        # Remove "model" key from fieldnames
        fieldnames = [k for k in rows[0].keys() if k != "model"]
    
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            row_out = {k: v for k, v in row.items() if k != "model"}
        writer.writerow(row_out)
    print(f"  Report saved → {report_path}")

    return {
        "best_k"       : best_k,
        "best_silhouette": coil_results["best_score"],
        "cluster_sizes": dict(zip(unique.tolist(), counts.tolist())),
    }

# =============================================================================
# MASTER SUMMARY
# =============================================================================

def print_master_summary(eval_results: dict) -> None:
    """Print a one-page summary of the best model per dataset."""
    print("\n\n" + "█" * 65)
    print("  PHASE 3 — COMPLETE EVALUATION SUMMARY")
    print("█" * 65)

    print(f"\n  {'Dataset':<22}  {'Best Model':<22}  {'Key Metric'}")
    print("  " + "─" * 62)

    # Heart
    h = eval_results.get("heart", {})
    if h:
        print(f"  {'Heart Disease':<22}  {h['best_model']:<22}  "
              f"AUC={h['best_auc']:.4f}")

    # Diabetes
    d = eval_results.get("diabetes", {})
    if d:
        print(f"  {'CDC Diabetes':<22}  {d['best_model']:<22}  "
              f"AUC={d['best_auc']:.4f}")

    # Adult
    a = eval_results.get("adult", {})
    if a:
        print(f"  {'Adult Income':<22}  {a['best_model']:<22}  "
              f"AUC={a['best_auc']:.4f}")

    # Insurance
    ins = eval_results.get("insurance", {})
    if ins:
        print(f"  {'Insurance Cost':<22}  {ins['best_model']:<22}  "
              f"R²={ins['best_r2']:.4f}")

    # COIL
    c = eval_results.get("coil", {})
    if c:
        print(f"  {'COIL Clustering':<22}  {'KMeans':<22}  "
              f"Silhouette={c['best_silhouette']:.4f}  K={c['best_k']}")

    print("\n  Reports → models/phase3/reports/")
    print("  Models  → models/phase3/*.pkl")
    print("\n  ▶  Next: python run_phase4.py  (Hyperparameter Tuning)")
    print("█" * 65 + "\n")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def run_all_evaluation(all_results: dict) -> dict:
    """
    Run evaluation for all datasets.
    Receives all_results from phase3_a.run_all_training().
    """
    eval_results = {}

    # Classification datasets
    for dataset_name in ["heart", "diabetes", "adult"]:
        if dataset_name in all_results:
            eval_results[dataset_name] = evaluate_classifiers(
                dataset_name, all_results[dataset_name]
            )

    # Regression
    if "insurance" in all_results:
        eval_results["insurance"] = evaluate_regressors(
            all_results["insurance"]
        )

    # Clustering
    if "coil" in all_results:
        eval_results["coil"] = evaluate_clustering(all_results["coil"])

    print_master_summary(eval_results)
    return eval_results


if __name__ == "__main__":
    print("[phase3_b] This module requires results from phase3_a.")
    print("           Run: python run_phase3.py")
