"""
phase5_a.py — FastAPI Backend
==============================
Phase 5: Serve all 5 trained models via a REST API.
Models loaded once at startup — no retraining, no re-loading per request.

Endpoints:
  GET  /health   → liveness check
  GET  /models   → list loaded artifact keys
  POST /predict  → full vulnerability prediction

Models used (from Phase 4 final selection):
  Heart     → KNN          (CV-AUC: 0.8987 | Test-AUC: 0.9481)
  Diabetes  → XGBoost      (AUC: 0.8274)
  Adult     → XGBoost      (AUC: 0.9269)
  Insurance → RandomForest (R²:  0.8743)
  COIL      → KMeans       (K=2, silhouette: 0.1893)

📁 Upload to: project root/
"""

import os
import sys
import time
import warnings
from contextlib import asynccontextmanager

import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

warnings.filterwarnings("ignore")

# ── Project root ──────────────────────────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.config import MODELS_DIR

# ── Portable paths derived from config (no hardcoded user directories) ────────
MDL     = MODELS_DIR                           # models/
MDL_FNL = os.path.join(MODELS_DIR, "final")   # models/final/

# ── Global model registry — populated once at startup ────────────────────────
MODELS: dict = {}

# ── Inference pipeline functions (Phase 2 pipeline match guaranteed) ─────────
from phase5_b import (
    build_heart_vector,
    build_diabetes_vector,
    build_adult_vector,
    build_insurance_vector,
    build_coil_vector,
    compute_vulnerability,
)


# =============================================================================
# MODEL LOADER
# =============================================================================

def load_all_models() -> None:
    """
    Load every required artifact once at startup.
    Uses paths from utils/config.py — fully portable across machines.
    Fails fast if any file is missing.
    """
    required = {
        # ── Production models ──────────────────────────────────────────────
        "heart"    : os.path.join(MDL_FNL, "final_heart_model.pkl"),
        "diabetes" : os.path.join(MDL_FNL, "final_diabetes_model.pkl"),
        "adult"    : os.path.join(MDL_FNL, "final_adult_model.pkl"),
        "insurance": os.path.join(MDL_FNL, "final_insurance_model.pkl"),
        "coil"     : os.path.join(MDL_FNL, "final_coil_kmeans.pkl"),
        # ── Scalers ───────────────────────────────────────────────────────
        "sc_heart"    : os.path.join(MDL, "scaler_heart.pkl"),
        "sc_diabetes" : os.path.join(MDL, "scaler_diabetes.pkl"),
        "sc_adult"    : os.path.join(MDL, "scaler_adult.pkl"),
        "sc_insurance": os.path.join(MDL, "scaler_insurance.pkl"),
        "sc_coil"     : os.path.join(MDL, "scaler_coil.pkl"),
        # ── Encoders ─────────────────────────────────────────────────────
        "enc_adult"    : os.path.join(MDL, "encoder_adult.pkl"),
        "enc_insurance": os.path.join(MDL, "encoder_insurance.pkl"),
        # ── PCA (COIL pipeline) ───────────────────────────────────────────
        #"pca_coil": os.path.join(MDL, "pca_coil.pkl"),
        "feat_coil": os.path.join(MDL, "coil_selected_features.pkl"),
    }

    print("\n  [ModelLoader] Loading artifacts...")
    for key, path in required.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"\n  MISSING: {path}"
                f"\n  → Ensure Phases 2–4 completed and MODELS_DIR in config.py is correct."
            )
        MODELS[key] = joblib.load(path)
        size_kb = os.path.getsize(path) / 1024
        print(f"    ✅ {key:<20} ← {os.path.basename(path)}  ({size_kb:.1f} KB)")

    print(f"\n  [ModelLoader] {len(MODELS)} artifacts loaded and ready.\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup; clear from memory on shutdown."""
    load_all_models()
    yield
    MODELS.clear()
    print("[Shutdown] Model registry cleared.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "AI Health & Socio-Economic Risk Prediction API",
    description = (
        "Predicts heart disease probability, diabetes lifestyle risk, "
        "income level, medical cost, and combined vulnerability score "
        "using 5 independently trained ML models."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# =============================================================================
# REQUEST SCHEMA
# =============================================================================

class HealthInput(BaseModel):
    """
    All user-submitted fields.
    Covers feature spaces of all 5 models.
    Field groupings match the frontend form sections.
    """

    # ── Heart Disease fields (Cleveland dataset schema) ───────────────────────
    age      : float = Field(..., ge=18,  le=100, description="Age in years")
    sex      : int   = Field(..., ge=0,   le=1,   description="0=Female 1=Male")
    cp       : int   = Field(..., ge=1,   le=4,   description="Chest pain type 1–4")
    trestbps : float = Field(..., ge=80,  le=220, description="Resting BP (mm Hg)")
    chol     : float = Field(..., ge=100, le=600, description="Serum cholesterol (mg/dl)")
    fbs      : int   = Field(..., ge=0,   le=1,   description="Fasting blood sugar >120 mg/dl")
    restecg  : int   = Field(..., ge=0,   le=2,   description="Resting ECG 0–2")
    thalach  : float = Field(..., ge=60,  le=220, description="Max heart rate")
    exang    : int   = Field(..., ge=0,   le=1,   description="Exercise-induced angina")
    oldpeak  : float = Field(..., ge=0.0, le=7.0, description="ST depression")
    slope    : int   = Field(..., ge=1,   le=3,   description="Slope of peak ST segment")
    ca       : int   = Field(..., ge=0,   le=4,   description="Major vessels (fluoroscopy)")
    thal     : int   = Field(..., ge=3,   le=7,   description="3=normal 6=fixed 7=reversible")

    # ── Lifestyle / Diabetes fields (CDC BRFSS schema) ────────────────────────
    high_bp            : int   = Field(..., ge=0, le=1, description="High blood pressure")
    high_chol          : int   = Field(..., ge=0, le=1, description="High cholesterol")
    bmi                : float = Field(..., ge=10, le=70, description="Body Mass Index")
    smoker             : int   = Field(..., ge=0, le=1, description="Smoker (lifestyle)")
    stroke             : int   = Field(..., ge=0, le=1, description="History of stroke")
    heart_disease_hist : int   = Field(..., ge=0, le=1, description="Prior heart attack/CHD")
    phys_activity      : int   = Field(..., ge=0, le=1, description="Physical activity in past 30 days")
    fruits             : int   = Field(..., ge=0, le=1, description="Eats fruit daily")
    veggies            : int   = Field(..., ge=0, le=1, description="Eats vegetables daily")
    gen_health         : int   = Field(..., ge=1, le=5, description="General health 1=Excellent 5=Poor")
    ment_health        : float = Field(..., ge=0, le=30, description="Bad mental health days/month")
    phys_health        : float = Field(..., ge=0, le=30, description="Bad physical health days/month")
    diff_walk          : int   = Field(..., ge=0, le=1, description="Difficulty walking")

    # ── Socio-economic fields (Adult Income schema) ───────────────────────────
    education_num  : float = Field(..., ge=1,  le=16, description="Education level 1–16")
    hours_per_week : float = Field(..., ge=1,  le=99, description="Work hours per week")
    capital_gain   : float = Field(0.0, ge=0,         description="Capital gain ($)")
    capital_loss   : float = Field(0.0, ge=0,         description="Capital loss ($)")
    workclass      : str   = Field("Private",          description="Employment type")
    education      : str   = Field("HS-grad",          description="Highest education")
    marital_status : str   = Field("Never-married",    description="Marital status")
    occupation     : str   = Field("Other-service",    description="Occupation type")
    relationship   : str   = Field("Not-in-family",    description="Relationship status")
    race           : str   = Field("White",            description="Race")
    adult_sex      : str   = Field("Male",             description="Sex for income model")
    native_country : str   = Field("United-States",    description="Country (US or Other)")

    # ── Insurance / cost fields ───────────────────────────────────────────────
    children   : float = Field(0.0,        ge=0, le=10,  description="Number of children")
    region     : str   = Field("southeast",               description="US region for insurance")
    ins_sex    : str   = Field("male",                    description="Sex for insurance model")
    ins_smoker : str   = Field("no",                      description="Smoker yes/no for insurance")
    ins_bmi    : float = Field(...,         ge=10, le=70, description="BMI for insurance cost model")

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("region")
    @classmethod
    def _validate_region(cls, v: str) -> str:
        valid = {"northeast", "northwest", "southeast", "southwest"}
        v_lower = v.lower().strip()
        if v_lower not in valid:
            raise ValueError(f"region must be one of {valid}, got '{v}'")
        return v_lower

    @field_validator("ins_smoker")
    @classmethod
    def _validate_ins_smoker(cls, v: str) -> str:
        v_lower = v.lower().strip()
        if v_lower not in {"yes", "no"}:
            raise ValueError(f"ins_smoker must be 'yes' or 'no', got '{v}'")
        return v_lower

    @field_validator("ins_sex")
    @classmethod
    def _validate_ins_sex(cls, v: str) -> str:
        v_lower = v.lower().strip()
        if v_lower not in {"male", "female"}:
            raise ValueError(f"ins_sex must be 'male' or 'female', got '{v}'")
        return v_lower

    @field_validator("adult_sex")
    @classmethod
    def _validate_adult_sex(cls, v: str) -> str:
        v_title = v.strip().title()
        if v_title not in {"Male", "Female"}:
            raise ValueError(f"adult_sex must be 'Male' or 'Female', got '{v}'")
        return v_title

    @field_validator("native_country")
    @classmethod
    def _validate_country(cls, v: str) -> str:
        return "United-States" if v.strip() == "United-States" else "Other"


# =============================================================================
# RESPONSE SCHEMA
# =============================================================================

class PredictionResponse(BaseModel):
    """Structured JSON output for the frontend."""

    # Per-model results
    heart_disease_prediction  : str    # "Yes" or "No"
    heart_risk_probability    : float  # [0, 1]
    diabetes_risk_probability : float  # [0, 1]
    income_level              : str    # "<=50K" or ">50K"
    predicted_medical_cost    : float  # dollars (back-transformed from log1p)
    cluster_group             : int    # 0 or 1

    # Final integrated output
    vulnerability_score : float  # [0, 100]
    vulnerability_level : str    # LOW / MEDIUM / HIGH / CRITICAL

    # Performance info
    processing_time_ms : float


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/health", tags=["System"])
def health_check():
    """Liveness check — returns API status and loaded model count."""
    return {
        "status"       : "online",
        "models_loaded": len(MODELS),
        "version"      : "1.0.0",
    }


@app.get("/models", tags=["System"])
def list_models():
    """Return all loaded artifact keys — useful for debugging."""
    return {"loaded_keys": sorted(MODELS.keys())}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(inp: HealthInput) -> PredictionResponse:
    """
    Run all 5 models and return a combined vulnerability assessment.

    Each model runs its own inference pipeline (built in phase5_b.py)
    that exactly mirrors the Phase 2 training preprocessing.
    """
    t_start = time.perf_counter()

    try:
        # ── 1. Heart Disease — KNN ─────────────────────────────────────────
        heart_raw = {
            "thalach" : inp.thalach,   "cp"     : inp.cp,
            "ca"      : inp.ca,        "thal"   : inp.thal,
            "oldpeak" : inp.oldpeak,   "age"    : inp.age,
            "chol"    : inp.chol,      "trestbps": inp.trestbps,
            "exang"   : inp.exang,     "slope"  : inp.slope,
        }
        X_heart    = build_heart_vector(heart_raw, MODELS)
        heart_prob = float(MODELS["heart"].predict_proba(X_heart)[0][1])
        heart_pred = "Yes" if heart_prob >= 0.5 else "No"

        # ── 2. Diabetes / Lifestyle Risk — XGBoost ────────────────────────
        # CDC Age field uses decade bands 1–13; approximate from age
        age_band        = int(np.clip(inp.age / 5, 1, 13))
        income_proxy    = 4   # mid-range default (CDC Income scale 1–8)
        education_proxy = int(np.clip(inp.education_num - 3, 1, 6))

        diab_raw = {
            "HighBP"               : inp.high_bp,
            "GenHlth"              : inp.gen_health,
            "BMI"                  : inp.bmi,
            "HighChol"             : inp.high_chol,
            "Age"                  : age_band,
            "DiffWalk"             : inp.diff_walk,
            "Income"               : income_proxy,
            "PhysHlth"             : inp.phys_health,
            "HeartDiseaseorAttack" : inp.heart_disease_hist,
            "Education"            : education_proxy,
            "HvyAlcoholConsump"    : 0,
            "MentHlth"             : inp.ment_health,
            "CholCheck"            : 1,
            "Stroke"               : inp.stroke,
            "Sex"                  : inp.sex,
        }
        X_diab    = build_diabetes_vector(diab_raw, MODELS)
        diab_prob = float(MODELS["diabetes"].predict_proba(X_diab)[0][1])

        # ── 3. Adult Income — XGBoost ─────────────────────────────────────
        adult_raw = {
            # Numeric
            "age"           : inp.age,
            "education_num" : inp.education_num,
            "capital_gain"  : inp.capital_gain,
            "capital_loss"  : inp.capital_loss,
            "hours_per_week": inp.hours_per_week,
            # Categorical
            "workclass"     : inp.workclass,
            "education"     : inp.education,
            "marital_status": inp.marital_status,
            "occupation"    : inp.occupation,
            "relationship"  : inp.relationship,
            "race"          : inp.race,
            "sex"           : inp.adult_sex,
            "native_country": inp.native_country,
        }
        X_adult    = build_adult_vector(adult_raw, MODELS)
        income_cls = int(MODELS["adult"].predict(X_adult)[0])
        income_lbl = ">50K" if income_cls == 1 else "<=50K"

        # ── 4. Insurance Cost — Random Forest Regressor ───────────────────
        ins_raw = {
            # Numeric
            "age"     : inp.age,
            "bmi"     : inp.ins_bmi,
            "children": inp.children,
            # Categorical
            "sex"    : inp.ins_sex,
            "smoker" : inp.ins_smoker,
            "region" : inp.region,
        }
        X_ins     = build_insurance_vector(ins_raw, MODELS)
        log_cost  = float(MODELS["insurance"].predict(X_ins)[0])
        pred_cost = float(np.expm1(log_cost))   # inverse of log1p → original $

        # ── 5. COIL Clustering — KMeans ───────────────────────────────────
        coil_raw = {
            "education_num" : inp.education_num,
            "capital_gain"  : inp.capital_gain,
            "hours_per_week": inp.hours_per_week,
            "income_low"    : 1 if income_cls == 0 else 0,   # from step 3
        }
        X_coil  = build_coil_vector(coil_raw, MODELS)
        cluster = int(MODELS["coil"].predict(X_coil)[0])

        # ── 6. Integration Engine — Vulnerability Score ───────────────────
        vuln_score, vuln_level = compute_vulnerability(
            heart_prob = heart_prob,
            diab_prob  = diab_prob,
            income_cls = income_cls,
            pred_cost  = pred_cost,
            cluster    = cluster,
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000

        return PredictionResponse(
            heart_disease_prediction  = heart_pred,
            heart_risk_probability    = round(heart_prob, 4),
            diabetes_risk_probability = round(diab_prob, 4),
            income_level              = income_lbl,
            predicted_medical_cost    = round(pred_cost, 2),
            cluster_group             = cluster,
            vulnerability_score       = round(vuln_score, 2),
            vulnerability_level       = vuln_level,
            processing_time_ms        = round(elapsed_ms, 2),
        )

    except ValueError as e:
        # Feature mismatch or validation error — surfaced clearly
        raise HTTPException(status_code=422, detail=f"Feature error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
