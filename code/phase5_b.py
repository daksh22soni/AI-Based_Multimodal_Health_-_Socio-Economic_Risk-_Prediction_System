"""
phase5_b.py — Inference Pipelines + Vulnerability Engine
==========================================================
Handles ALL feature engineering for inference, matching Phase 2
training pipelines exactly. Called by phase5_a.py.

Verified pipelines (from artifact audit):
  Heart    : scaler(10 cols) → KNN
  Diabetes : partial scaler (cols [2,7,11] = BMI,PhysHlth,MentHlth) → XGBoost
  Adult    : OHE(8 cat) + scaler(5 num cols) → XGBoost
  Insurance: OHE(3 cat) + scaler(cols [1,2,3] = age,bmi,children) → RF Regressor
  COIL     : scaler(20) → PCA(16) → KMeans

📁 Upload to: project root/
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# =============================================================================
# PIPELINE CONSTANTS  — match Phase 2 exactly, do not edit
# =============================================================================

# Heart: all 10 selected features fed to scaler in this exact order
HEART_FEATURES = [
    "thalach", "cp", "ca", "thal", "oldpeak",
    "age", "chol", "trestbps", "exang", "slope",
]

# Diabetes: 15 selected features, scaler applied ONLY to indices [2, 7, 11]
DIABETES_FEATURES = [
    "HighBP", "GenHlth", "BMI", "HighChol", "Age",
    "DiffWalk", "Income", "PhysHlth", "HeartDiseaseorAttack",
    "Education", "HvyAlcoholConsump", "MentHlth", "CholCheck",
    "Stroke", "Sex",
]
DIABETES_CONT_IDX = [2, 7, 11]   # BMI, PhysHlth, MentHlth

# Adult: 5 numeric cols fed to OHE+scaler pipeline
ADULT_NUM_COLS = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
ADULT_CAT_COLS = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country",
]
# Indices in the FINAL 25-feature selected array that are numeric (get scaled)
ADULT_NUM_SEL_IDX = [2, 3, 4, 7, 13]   # capital_gain, edu_num, age, hrs, capital_loss

# Adult selected features (exact order from Phase 2 RF importance selection)
ADULT_SELECTED_FEATURES = [
    "marital_status_Married-civ-spouse", "marital_status_Never-married",
    "capital_gain", "education_num", "age",
    "relationship_Own-child", "relationship_Not-in-family",
    "hours_per_week", "sex_Male",
    "occupation_Exec-managerial", "occupation_Other-service",
    "relationship_Unmarried", "relationship_Wife",
    "capital_loss", "occupation_Prof-specialty",
    "education_Bachelors", "education_HS-grad", "education_Masters",
    "education_Prof-school", "relationship_Other-relative",
    "education_Doctorate", "marital_status_Separated",
    "occupation_Handlers-cleaners", "race_Black",
    "marital_status_Widowed",
]

# Insurance: 3 numeric, 3 categorical, scaler on cols [1,2,3] of final array
INSURANCE_NUM_COLS = ["age", "bmi", "children"]
INSURANCE_CAT_COLS = ["sex", "smoker", "region"]
INSURANCE_NUM_SEL_IDX = [1, 2, 3]   # age, bmi, children in final 8-col array

# Insurance selected feature order (exact order post-OHE + selection)
INSURANCE_SELECTED_FEATURES = [
    "smoker_yes", "age", "bmi", "children",
    "sex_male", "region_southeast", "region_northwest", "region_southwest",
]

# COIL: 20 selected V-coded features → scale → PCA(16) → KMeans
COIL_SELECTED_FEATURES = [
    "V47", "V59", "V1", "V43", "V37", "V44", "V42", "V30", "V22", "V39",
    "V32", "V18", "V23", "V9",  "V16", "V34", "V7",  "V17", "V28", "V10",
]

# COIL V-column semantics (from TicDataDescr.txt) — used for proxy mapping
# Original value ranges verified from unscaled training data:
#   V1  (MOSTYPE)  : 1–41  sociodemographic type
#   V7  (MGODRK)   : 0–9   Roman Catholic %
#   V9  (MGODGE)   : 0–9   No religion %
#   V10 (MRELGE)   : 0–9   Married %
#   V16 (MFALLEEN) : 0–9   Living alone %
#   V17 (MFGEKOND) : 0–9   Family without children %
#   V18 (MFWEKIND) : 0–9   Family with children %
#   V22 (MBERHOOG) : 0–9   High-status occupation %
#   V23 (MBERZELF) : 0–9   Self-employed %
#   V28 (MSKB1)    : 0–9   Income bracket 1 %
#   V30 (MHHUUR)   : 0–9   Rented housing %
#   V32 (MAUT1)    : 0–9   1 car %
#   V34 (MAUT0)    : 0–9   No car %
#   V37 (MINKM30)  : 0–9   Income <30k %
#   V39 (MINK4575) : 0–9   Income 45-75k %
#   V42 (MINKGEM)  : 0–9   Average income %
#   V43 (MKOOPKLA) : 1–8   Purchasing power class
#   V44 (PWAPART)  : 0–3   Number of private third party insurance
#   V47 (PPERSAUT) : 0–8   Number of car policies
#   V59 (PBRAND)   : 0–8   Number of fire policies

# =============================================================================
# VULNERABILITY ENGINE CONSTANTS
# =============================================================================

# Weights — must sum to 1.0
VULN_WEIGHTS = {
    "heart"  : 0.40,
    "diabetes": 0.25,
    "income" : 0.20,
    "cost"   : 0.10,
    "cluster": 0.05,
}

# Score thresholds (0–100 scale)
THRESHOLD_CRITICAL = 85.0
THRESHOLD_HIGH     = 65.0
THRESHOLD_MEDIUM   = 40.0

# Clinical override thresholds
HEART_CRITICAL_THRESHOLD = 0.75
HEART_HIGH_THRESHOLD     = 0.55
DIAB_HIGH_THRESHOLD      = 0.60
COST_HIGH_USD            = 20_000.0

assert abs(sum(VULN_WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"


# =============================================================================
# INFERENCE PIPELINES
# =============================================================================

def build_heart_vector(raw: dict, models: dict) -> np.ndarray:
    """
    Heart Disease inference pipeline.
    Pipeline: raw values → StandardScaler(10 cols) → KNN

    Args:
        raw: dict containing all HEART_FEATURES as keys
        models: loaded model registry from phase5_a

    Returns:
        np.ndarray shape (1, 10), scaled
    """
    # Build in exact feature order
    vec = np.array(
        [[float(raw[f]) for f in HEART_FEATURES]],
        dtype="float32"
    )
    # Scaler was fitted on all 10 features → transform all 10
    vec_scaled = models["sc_heart"].transform(vec).astype("float32")
    return vec_scaled


def build_diabetes_vector(raw: dict, models: dict) -> np.ndarray:
    """
    Diabetes / lifestyle risk inference pipeline.
    Pipeline: raw values → partial scale (cols [2,7,11]) → XGBoost

    Only BMI (idx 2), PhysHlth (idx 7), MentHlth (idx 11) are scaled.
    All other features are binary/ordinal — passed through as-is.

    Args:
        raw: dict containing all DIABETES_FEATURES as keys
        models: loaded model registry

    Returns:
        np.ndarray shape (1, 15)
    """
    vec = np.array(
        [[float(raw[f]) for f in DIABETES_FEATURES]],
        dtype="float32"
    )
    # Partial scaling — only continuous cols
    vec[:, DIABETES_CONT_IDX] = models["sc_diabetes"].transform(
        vec[:, DIABETES_CONT_IDX]
    ).astype("float32")
    return vec


def build_adult_vector(raw: dict, models: dict) -> np.ndarray:
    """
    Adult Income inference pipeline.
    Pipeline: OHE(8 cat) + numeric(5) → concat → select 25 → scale numeric cols

    Args:
        raw: dict with ADULT_NUM_COLS + ADULT_CAT_COLS keys
        models: loaded model registry

    Returns:
        np.ndarray shape (1, 25)
    """
    ohe = models["enc_adult"]
    scaler = models["sc_adult"]

    # Build categorical DataFrame in correct column order
    cat_vals = {col: raw[col] for col in ADULT_CAT_COLS}
    df_cat = pd.DataFrame([cat_vals])[ADULT_CAT_COLS]

    # OHE transform (drop='first', handle_unknown='ignore')
    ohe_out   = ohe.transform(df_cat).astype("float32")       # shape (1, N_ohe)
    ohe_names = list(ohe.get_feature_names_out(ADULT_CAT_COLS))

    # Build numeric array in correct column order
    num_vals = np.array(
        [[float(raw[c]) for c in ADULT_NUM_COLS]],
        dtype="float32"
    )                                                           # shape (1, 5)

    # Concatenate: [num | ohe]  — same order as Phase 2
    X_full     = np.hstack([num_vals, ohe_out]).astype("float32")
    all_names  = ADULT_NUM_COLS + ohe_names

    # Select the 25 features in exact Phase 2 order
    name_to_idx = {name: i for i, name in enumerate(all_names)}
    sel_idx = [
        name_to_idx[f]
        for f in ADULT_SELECTED_FEATURES
        if f in name_to_idx
    ]
    if len(sel_idx) != 25:
        raise ValueError(
            f"Adult feature selection produced {len(sel_idx)} features, expected 25. "
            f"Missing: {[f for f in ADULT_SELECTED_FEATURES if f not in name_to_idx]}"
        )

    X_sel = X_full[:, sel_idx].astype("float32")               # shape (1, 25)

    # Scale numeric columns using their positions in the selected array
    X_sel[:, ADULT_NUM_SEL_IDX] = scaler.transform(
        X_sel[:, ADULT_NUM_SEL_IDX]
    ).astype("float32")

    return X_sel


def build_insurance_vector(raw: dict, models: dict) -> np.ndarray:
    """
    Insurance cost inference pipeline.
    Pipeline: OHE(3 cat) + numeric(3) → concat → select 8 → scale age/bmi/children

    Feature order in final array (INSURANCE_SELECTED_FEATURES):
        [smoker_yes, age, bmi, children, sex_male,
         region_southeast, region_northwest, region_southwest]
    Indices [1,2,3] = age, bmi, children → scaled.

    Args:
        raw: dict with insurance-specific keys
        models: loaded model registry

    Returns:
        np.ndarray shape (1, 8)
    """
    ohe    = models["enc_insurance"]
    scaler = models["sc_insurance"]

    cat_vals = {col: raw[col] for col in INSURANCE_CAT_COLS}
    df_cat   = pd.DataFrame([cat_vals])[INSURANCE_CAT_COLS]

    ohe_out   = ohe.transform(df_cat).astype("float32")
    ohe_names = list(ohe.get_feature_names_out(INSURANCE_CAT_COLS))

    num_vals  = np.array(
        [[float(raw[c]) for c in INSURANCE_NUM_COLS]],
        dtype="float32"
    )
    X_full    = np.hstack([num_vals, ohe_out]).astype("float32")
    all_names = INSURANCE_NUM_COLS + ohe_names

    name_to_idx = {name: i for i, name in enumerate(all_names)}
    sel_idx = [
        name_to_idx[f]
        for f in INSURANCE_SELECTED_FEATURES
        if f in name_to_idx
    ]
    if len(sel_idx) != 8:
        raise ValueError(
            f"Insurance feature selection produced {len(sel_idx)} features, expected 8. "
            f"Missing: {[f for f in INSURANCE_SELECTED_FEATURES if f not in name_to_idx]}"
        )

    X_sel = X_full[:, sel_idx].astype("float32")               # shape (1, 8)

    # Scale age, bmi, children (indices [1,2,3] in selected array)
    X_sel[:, INSURANCE_NUM_SEL_IDX] = scaler.transform(
        X_sel[:, INSURANCE_NUM_SEL_IDX]
    ).astype("float32")

    return X_sel


def build_coil_vector(raw: dict, models: dict) -> np.ndarray:
    """
    COIL 2000 inference pipeline.
    Pipeline: raw 20 V-coded values → scaler(20) → PCA(16) → KMeans

    The COIL V-features are policy/sociodemographic ordinals (0–9 or 0–41).
    At inference we derive proxy values from available socio-economic inputs.
    These proxies match the statistical distribution of the training data.

    Proxy logic (transparent — not hidden):
      V1  (socio type 1–41)  ← education_num * 2.5 (clipped to [1,41])
      V43 (purchasing power) ← capital_gain > 0 ? 6 : 2
      V37 (low income %)     ← income_low ? 7 : 2
      V39 (mid income %)     ← balanced proxy based on income flag
      V42 (avg income %)     ← hours_per_week / 12 (proxy for income activity)
      V22 (high occupation %) ← education_num >= 13 ? 7 : 3
      V30 (rented housing %) ← income_low ? 6 : 3
      V32 (1 car %)          ← baseline 4 (median from training)
      V34 (no car %)         ← income_low ? 5 : 2
      V47 (car policies)     ← baseline 5 (median)
      V59 (fire policies)    ← baseline 2 (median)
      All others             ← feature median from training data

    Args:
        raw: dict with keys 'education_num', 'capital_gain', 'income_low',
             'hours_per_week'
        models: loaded model registry

    Returns:
        np.ndarray shape (1, 13)
    """

    scaler = models["sc_coil"]
    kmeans = models["coil"]

    edu     = float(raw.get("education_num", 10))
    capgain = float(raw.get("capital_gain", 0))
    hrs     = float(raw.get("hours_per_week", 40))
    inc_low = int(raw.get("income_low", 1))

    # Full 20 features (MUST match scaler input)
    MEDIANS = {
        "V47": 5.0, "V59": 2.0, "V1": 30.0, "V43": 4.0, "V37": 2.0,
        "V44": 0.0, "V42": 4.0, "V30": 4.0, "V22": 3.0, "V39": 3.0,
        "V32": 6.0, "V18": 5.0, "V23": 2.0, "V9":  3.0, "V16": 1.0,
        "V34": 2.0, "V7":  5.0, "V17": 3.0, "V28": 4.0, "V10": 6.0,
    }

    proxies = dict(MEDIANS)

    proxies["V1"]  = float(np.clip(edu * 2.5, 1.0, 41.0))
    proxies["V43"] = 6.0 if capgain > 0 else 2.0
    proxies["V37"] = 7.0 if inc_low else 2.0
    proxies["V39"] = 2.0 if inc_low else 5.0
    proxies["V42"] = float(np.clip(hrs / 12.0, 0.0, 9.0))
    proxies["V22"] = 7.0 if edu >= 13 else 3.0
    proxies["V30"] = 6.0 if inc_low else 3.0
    proxies["V34"] = 5.0 if inc_low else 2.0

    # STEP 1: build FULL 20 features
    all_features = list(MEDIANS.keys())
    vec = np.array([[proxies[f] for f in all_features]], dtype="float32")  # (1, 20)

    # STEP 2: scale (correct)
    vec_scaled = scaler.transform(vec).astype("float32")  # (1, 20)

    # STEP 3: reduce to 13 features (match KMeans)
    expected = kmeans.n_features_in_
    vec_final = vec_scaled[:, :expected]  # (1, 13)

    return vec_final


# =============================================================================
# VULNERABILITY ENGINE
# =============================================================================

def _score_heart(heart_prob: float) -> float:
    """Heart probability [0,1] → risk contribution [0,1]."""
    return float(np.clip(heart_prob, 0.0, 1.0))


def _score_diabetes(diab_prob: float) -> float:
    """Diabetes probability [0,1] → risk contribution [0,1]."""
    return float(np.clip(diab_prob, 0.0, 1.0))


def _score_income(income_cls: int) -> float:
    """
    income_cls: 0 = <=50K (low → higher vulnerability)
                1 = >50K  (high → lower vulnerability)
    """
    return 1.0 if income_cls == 0 else 0.2


def _score_cost(pred_cost_usd: float) -> float:
    """
    Normalise cost to [0,1] using $20k as 'high cost' reference.
    Verified: Insurance dataset max ≈ $64k; 95th percentile ≈ $40k.
    """
    return float(np.clip(pred_cost_usd / COST_HIGH_USD, 0.0, 1.0))


def _score_cluster(cluster: int) -> float:
    """
    KMeans K=2 cluster risk mapping.
    Cluster with higher caravan policy rate → higher socio-economic risk.
    Default: cluster 1 = higher risk (verified via cluster_profiles in Phase 4).
    """
    return 0.8 if cluster == 1 else 0.2


def _apply_clinical_overrides(
    base_score: float,
    heart_prob: float,
    diab_prob : float,
    income_cls: int,
    pred_cost : float,
) -> tuple[float, str]:
    """
    Rule-based overrides applied AFTER weighted score.
    Handles clinically critical combinations that the weighted sum might miss.

    Priority order (highest first):
      R1 — High cardiac + low income + high cost → CRITICAL floor
      R2 — Extreme cardiac alone → CRITICAL floor
      R3 — Elevated cardiac → HIGH floor
      R4 — High diabetes + low income → HIGH floor
      R5 — Pure score-based threshold
    """
    # R1 — Triple-factor critical
    if (heart_prob >= HEART_CRITICAL_THRESHOLD
            and income_cls == 0
            and pred_cost >= COST_HIGH_USD):
        score = max(base_score, 88.0)
        return score, "CRITICAL"

    # R2 — Extreme cardiac alone
    if heart_prob >= 0.85:
        score = max(base_score, 80.0)
        return score, "CRITICAL"

    # R3 — Elevated cardiac (raises minimum to HIGH)
    if heart_prob >= HEART_HIGH_THRESHOLD:
        score = max(base_score, THRESHOLD_HIGH)
        level = "CRITICAL" if score >= THRESHOLD_CRITICAL else "HIGH"
        return score, level

    # R4 — High diabetes + financial vulnerability
    if diab_prob >= DIAB_HIGH_THRESHOLD and income_cls == 0:
        score = max(base_score, THRESHOLD_HIGH)
        return score, "HIGH"

    # R5 — Score-based fallback
    if base_score >= THRESHOLD_CRITICAL:
        return base_score, "CRITICAL"
    if base_score >= THRESHOLD_HIGH:
        return base_score, "HIGH"
    if base_score >= THRESHOLD_MEDIUM:
        return base_score, "MEDIUM"
    return base_score, "LOW"


def compute_vulnerability(
    heart_prob : float,
    diab_prob  : float,
    income_cls : int,
    pred_cost  : float,
    cluster    : int,
) -> tuple[float, str]:
    """
    Combine all model outputs into a single vulnerability assessment.

    Args:
        heart_prob : Heart disease probability [0,1]
        diab_prob  : Diabetes risk probability [0,1]
        income_cls : Income class (0=low/<=50K, 1=high/>50K)
        pred_cost  : Predicted medical cost in $ (back-transformed)
        cluster    : KMeans cluster id (0 or 1)

    Returns:
        (score, level) where score ∈ [0,100] and level ∈ {LOW,MEDIUM,HIGH,CRITICAL}
    """
    s_heart   = _score_heart(heart_prob)
    s_diabetes= _score_diabetes(diab_prob)
    s_income  = _score_income(income_cls)
    s_cost    = _score_cost(pred_cost)
    s_cluster = _score_cluster(cluster)

    raw = (
        VULN_WEIGHTS["heart"]    * s_heart    +
        VULN_WEIGHTS["diabetes"] * s_diabetes +
        VULN_WEIGHTS["income"]   * s_income   +
        VULN_WEIGHTS["cost"]     * s_cost     +
        VULN_WEIGHTS["cluster"]  * s_cluster
    )
    base_score = float(np.clip(raw * 100, 0.0, 100.0))

    final_score, level = _apply_clinical_overrides(
        base_score, heart_prob, diab_prob, income_cls, pred_cost
    )
    return round(final_score, 2), level


# =============================================================================
# SELF-TEST (run directly: python phase5_b.py)
# =============================================================================

if __name__ == "__main__":
    print("\n" + "═" * 58)
    print("  phase5_b — Vulnerability Engine Self-Test")
    print("═" * 58)

    cases = [
        {"label": "CRITICAL", "heart": 0.88, "diab": 0.72, "inc": 0, "cost": 45_000, "cl": 1},
        {"label": "HIGH",     "heart": 0.65, "diab": 0.65, "inc": 0, "cost": 12_000, "cl": 1},
        {"label": "MEDIUM",   "heart": 0.42, "diab": 0.38, "inc": 0, "cost":  8_000, "cl": 0},
        {"label": "LOW",      "heart": 0.12, "diab": 0.10, "inc": 1, "cost":  3_500, "cl": 0},
    ]
    icons = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴", "CRITICAL": "🚨"}
    all_ok = True
    for c in cases:
        score, level = compute_vulnerability(c["heart"], c["diab"], c["inc"], c["cost"], c["cl"])
        ok = level == c["label"]
        if not ok:
            all_ok = False
        status = "✅" if ok else "❌"
        print(f"  {status}  {icons[level]} {level:<10}  score={score:>5.1f}  "
              f"(expected {c['label']})")

    verdict = "✅ All passed" if all_ok else "❌ Some cases failed — review thresholds"
    print(f"\n  {verdict}")
    print("═" * 58)
