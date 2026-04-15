"""
run_phase5.py — Phase 5 Runner
================================
Pre-flight check → engine self-test → launch FastAPI server.

Usage:
    python run_phase5.py              # Full pipeline
    python run_phase5.py --test-only  # Pre-flight + engine test, no server

Endpoints once running:
    http://127.0.0.1:8000/health   GET  liveness check
    http://127.0.0.1:8000/models   GET  list loaded artifacts
    http://127.0.0.1:8000/predict  POST full prediction
    http://127.0.0.1:8000/docs     GET  Swagger UI

📁 Upload to: project root/
"""

import os
import sys
import time
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.config import MODELS_DIR

MDL     = MODELS_DIR
MDL_FNL = os.path.join(MODELS_DIR, "final")

# =============================================================================
# REQUIRED FILE MANIFEST
# =============================================================================

REQUIRED_FILES = {
    # Final models (Phase 4 output)
    "final_heart_model.pkl"    : MDL_FNL,
    "final_diabetes_model.pkl" : MDL_FNL,
    "final_adult_model.pkl"    : MDL_FNL,
    "final_insurance_model.pkl": MDL_FNL,
    "final_coil_kmeans.pkl"    : MDL_FNL,
    # Scalers (Phase 2 output)
    "scaler_heart.pkl"         : MDL,
    "scaler_diabetes.pkl"      : MDL,
    "scaler_adult.pkl"         : MDL,
    "scaler_insurance.pkl"     : MDL,
    "scaler_coil.pkl"          : MDL,
    # Encoders (Phase 2 output)
    "encoder_adult.pkl"        : MDL,
    "encoder_insurance.pkl"    : MDL,
    # PCA (Phase 2 output — used in COIL inference pipeline)
    "pca_coil.pkl"             : MDL,
}

# =============================================================================
# STEP 1 — PRE-FLIGHT CHECK
# =============================================================================

def run_preflight() -> bool:
    print("\n" + "═" * 62)
    print("  STEP 1 — PRE-FLIGHT CHECK")
    print("═" * 62)

    missing = []
    for fname, folder in REQUIRED_FILES.items():
        path   = os.path.join(folder, fname)
        exists = os.path.exists(path)
        if exists:
            size_kb = os.path.getsize(path) / 1024
            print(f"  ✅  {fname:<44} ({size_kb:>7.1f} KB)")
        else:
            print(f"  ❌  MISSING: {path}")
            missing.append(path)

    if missing:
        print(f"\n  ⛔  {len(missing)} file(s) missing.")
        print("  Ensure Phases 2–4 ran successfully and MODELS_DIR is correct.")
        print(f"  Current MODELS_DIR = {MDL}")
        return False

    print(f"\n  ✅  All {len(REQUIRED_FILES)} required artifacts found.")
    return True

# =============================================================================
# STEP 2 — VULNERABILITY ENGINE SELF-TEST
# =============================================================================

def run_engine_test() -> bool:
    print("\n" + "═" * 62)
    print("  STEP 2 — VULNERABILITY ENGINE SELF-TEST")
    print("═" * 62)

    try:
        from phase5_b import compute_vulnerability

        cases = [
            # (heart, diab, inc_cls, cost_usd, cluster, expected_level)
            (0.88, 0.72, 0, 45_000, 1, "CRITICAL"),
            (0.65, 0.65, 0, 12_000, 1, "HIGH"),
            (0.42, 0.38, 0,  8_000, 0, "MEDIUM"),
            (0.12, 0.10, 1,  3_500, 0, "LOW"),
        ]

        icons   = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴", "CRITICAL": "🚨"}
        all_ok  = True

        for heart, diab, inc, cost, cl, expected in cases:
            score, level = compute_vulnerability(heart, diab, inc, cost, cl)
            ok = level == expected
            if not ok:
                all_ok = False
            status = "✅" if ok else "❌"
            print(f"  {status}  {icons[level]} {level:<10}  "
                  f"score={score:>5.1f}   expected={expected}")

        if all_ok:
            print("\n  ✅  All engine test cases passed.")
        else:
            print("\n  ⚠️  Some cases failed — check thresholds in phase5_b.py.")

        return all_ok

    except ImportError as e:
        print(f"  ❌  Import error: {e}")
        print("  Ensure phase5_b.py is in the project root.")
        return False
    except Exception as e:
        print(f"  ❌  Engine test error: {e}")
        return False

# =============================================================================
# STEP 3 — INFERENCE PIPELINE SMOKE TEST
# (loads actual models and runs one end-to-end prediction)
# =============================================================================

def run_smoke_test() -> bool:
    print("\n" + "═" * 62)
    print("  STEP 3 — INFERENCE PIPELINE SMOKE TEST")
    print("  (loads models, runs one full prediction)")
    print("═" * 62)

    try:
        import joblib
        import numpy as np
        import pandas as pd
        from phase5_b import (
            build_heart_vector, build_diabetes_vector, build_adult_vector,
            build_insurance_vector, build_coil_vector,
        )

        # Load required models for test
        models = {}
        for fname, folder in REQUIRED_FILES.items():
            key = (fname
                   .replace("final_", "")
                   .replace("_model.pkl", "")
                   .replace("_kmeans.pkl", "")
                   .replace("scaler_", "sc_")
                   .replace("encoder_", "enc_")
                   .replace("pca_coil.pkl", "pca_coil")
                   .replace(".pkl", ""))
            models[key] = joblib.load(os.path.join(folder, fname))

        print("  [Smoke] Models loaded. Running synthetic prediction...")

        # Minimal valid input
        heart_raw = {
            "thalach": 150.0, "cp": 2, "ca": 0, "thal": 3,
            "oldpeak": 1.0,   "age": 45.0, "chol": 220.0,
            "trestbps": 120.0, "exang": 0, "slope": 2,
        }
        diab_raw = {
            "HighBP": 0, "GenHlth": 2, "BMI": 25.0, "HighChol": 0,
            "Age": 9, "DiffWalk": 0, "Income": 4, "PhysHlth": 0.0,
            "HeartDiseaseorAttack": 0, "Education": 4, "HvyAlcoholConsump": 0,
            "MentHlth": 0.0, "CholCheck": 1, "Stroke": 0, "Sex": 1,
        }
        adult_raw = {
            "age": 45.0, "education_num": 10.0, "capital_gain": 0.0,
            "capital_loss": 0.0, "hours_per_week": 40.0,
            "workclass": "Private", "education": "HS-grad",
            "marital_status": "Never-married", "occupation": "Other-service",
            "relationship": "Not-in-family", "race": "White",
            "sex": "Male", "native_country": "United-States",
        }
        ins_raw = {
            "age": 45.0, "bmi": 25.0, "children": 0.0,
            "sex": "male", "smoker": "no", "region": "southeast",
        }
        coil_raw = {
            "education_num": 10.0, "capital_gain": 0.0,
            "hours_per_week": 40.0, "income_low": 1,
        }

        # Run each pipeline
        X_h = build_heart_vector(heart_raw, models)
        hp  = float(models["heart"].predict_proba(X_h)[0][1])
        print(f"  [Smoke] Heart probability    : {hp:.4f}  shape={X_h.shape} ✅")

        X_d = build_diabetes_vector(diab_raw, models)
        dp  = float(models["diabetes"].predict_proba(X_d)[0][1])
        print(f"  [Smoke] Diabetes probability : {dp:.4f}  shape={X_d.shape} ✅")

        X_a = build_adult_vector(adult_raw, models)
        ic  = int(models["adult"].predict(X_a)[0])
        print(f"  [Smoke] Income class         : {ic}  shape={X_a.shape} ✅")

        X_i = build_insurance_vector(ins_raw, models)
        lc  = float(models["insurance"].predict(X_i)[0])
        cost= float(np.expm1(lc))
        print(f"  [Smoke] Predicted cost       : ${cost:,.2f}  shape={X_i.shape} ✅")

        X_c = build_coil_vector(coil_raw, models)
        cl  = int(models["coil"].predict(X_c)[0])
        print(f"  [Smoke] Cluster group        : {cl}  shape={X_c.shape} ✅")

        from phase5_b import compute_vulnerability
        score, level = compute_vulnerability(hp, dp, ic, cost, cl)
        print(f"  [Smoke] Vulnerability        : {level} ({score:.1f}/100) ✅")

        print("\n  ✅  Smoke test passed — inference pipelines working correctly.")
        return True

    except Exception as e:
        import traceback
        print(f"  ❌  Smoke test failed: {e}")
        traceback.print_exc()
        return False

# =============================================================================
# STEP 4 — LAUNCH SERVER
# =============================================================================

def run_server():
    print("\n" + "═" * 62)
    print("  STEP 4 — LAUNCHING FastAPI SERVER")
    print("═" * 62)
    print("  Host      : 127.0.0.1")
    print("  Port      : 8000")
    print("  Workers   : 1  (single worker — models in memory)")
    print("  Log level : info")
    print("\n  Endpoints:")
    print("    GET  /health    → liveness check")
    print("    GET  /models    → loaded artifact keys")
    print("    POST /predict   → full vulnerability prediction")
    print("    GET  /docs      → Swagger interactive docs")
    print("\n  Press Ctrl+C to stop.")
    print("═" * 62 + "\n")

    try:
        import uvicorn
    except ImportError:
        print("  ❌  uvicorn not installed.")
        print("  Run: pip install uvicorn fastapi")
        sys.exit(1)

    uvicorn.run(
        "phase5_a:app",
        host      = "127.0.0.1",
        port      = 8000,
        reload    = False,     # False on 8GB RAM — no file watching overhead
        workers   = 1,
        log_level = "info",
    )

# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Phase 5: Pre-flight + smoke test + FastAPI server"
    )
    parser.add_argument(
        "--test-only", action="store_true",
        help="Run pre-flight, engine test, and smoke test only — do not start server.",
    )
    args = parser.parse_args()

    print("\n" + "█" * 62)
    print("  AI Health & Socio-Economic Risk Prediction System")
    print("  PHASE 5 — Backend + Integration Engine")
    print("█" * 62)

    # Step 1 — File check
    if not run_preflight():
        sys.exit(1)

    # Step 2 — Engine logic test
    engine_ok = run_engine_test()
    if not engine_ok:
        print("\n  ⚠️  Engine test had failures — review thresholds in phase5_b.py")

    # Step 3 — Full inference smoke test
    smoke_ok = run_smoke_test()
    if not smoke_ok:
        print("\n  ⛔  Smoke test failed — fix inference pipelines before serving.")
        sys.exit(1)

    if args.test_only:
        print("\n  --test-only flag set. Exiting without starting server.")
        sys.exit(0)

    # Step 4 — Launch server
    time.sleep(0.3)
    run_server()


if __name__ == "__main__":
    main()
