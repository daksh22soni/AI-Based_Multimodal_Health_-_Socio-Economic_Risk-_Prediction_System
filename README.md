# AI-Based Multimodal Health & Socio-Economic Risk Prediction System

A multi-model machine learning system that combines five independent models, each trained on a different public dataset, into a single **vulnerability score (0–100)** and a risk level (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`). A FastAPI backend serves the models and a single-page HTML frontend collects the inputs.

> **Disclaimer:** This is an academic project (Predictive Analysis course). It is not a medical device and must not be used for diagnosis or for real insurance, credit or employment decisions.

---

## What it does

Given one person's health, lifestyle and socio-economic details, the system returns:

| Output | Model | Dataset |
|---|---|---|
| Heart disease risk (probability + Yes/No) | KNN | UCI Heart Disease (Cleveland) |
| Diabetes risk (probability) | XGBoost | CDC BRFSS 2015 Diabetes Health Indicators |
| Income level (`<=50K` / `>50K`) | XGBoost | UCI Adult Income |
| Predicted annual medical cost (USD) | Random Forest Regressor | Medical Insurance Costs |
| Socio-economic cluster (0 / 1) | K-Means (k=2, on PCA features) | COIL 2000 Insurance Benchmark |
| **Vulnerability score + level** | Weighted integration engine | Combines all of the above |

---

## Pipeline

```
Phase 1  EDA                    -> per-dataset analysis and correlation plots
Phase 2  Preprocessing          -> imputation, encoding, scaling, feature selection, PCA, train/test splits
Phase 3  Model training         -> multiple candidates per dataset, evaluated with CV + overfit checks
Phase 4  Tuning & selection     -> hyperparameter tuning (Optuna), best model per dataset saved to models/final/
Phase 5  Backend API + frontend -> FastAPI serving all models, index.html UI, vulnerability engine
```

Key preprocessing decisions (from the EDA):

- **Heart:** mode-impute `ca` and `thal`; 10 selected features; 303 rows (242 train / 61 test).
- **Diabetes:** very imbalanced (about 6.2:1), so a stratified 50k-row sample is used (40k train / 10k test); 15 selected features.
- **Adult:** `?` values mode-imputed, `native_country` grouped, one-hot encoding plus scaling (26,048 train / 6,513 test).
- **Insurance:** `log1p` transform on charges, one duplicate dropped (1,069 train / 268 test).
- **COIL:** 85 features, correlation filter to top 20, scaler, then PCA (5,822 rows).

---

## Results

Final models are recorded in `models/final/final_model_registry.json`.

| Dataset | Final model | Test metric | Notes |
|---|---|---|---|
| Heart | KNN (k=11) | ROC-AUC **0.948** | CV-AUC 0.899; small dataset (61 test rows), so treat with caution |
| Diabetes | XGBoost | ROC-AUC **0.827** | CV-AUC 0.824; `scale_pos_weight=5` |
| Adult | XGBoost | ROC-AUC **0.927** | CV-AUC 0.925 |
| Insurance | Random Forest | R² **0.874** (log scale), RMSE about **$4,262** | CV R² 0.815 |
| COIL | K-Means, k=2 (PCA 90% variance) | Silhouette **0.189** | Cluster 1 = high risk (9.55% caravan-policy rate vs 3.94% for cluster 0) |

Other candidates compared in Phase 3: Logistic Regression, Decision Tree, Random Forest, XGBoost, KNN, Naive Bayes, MLP (classification); Linear, Ridge, Random Forest (regression). Comparison tables are in `models/phase3/reports/`.

---

## Vulnerability engine

The engine (`phase5_b.py`) computes a weighted sum of five normalised component scores:

| Component | Weight | Scoring |
|---|---|---|
| Heart disease probability | 0.40 | probability, 0 to 1 |
| Diabetes probability | 0.25 | probability, 0 to 1 |
| Income class | 0.20 | `<=50K` = 1.0, `>50K` = 0.2 |
| Predicted medical cost | 0.10 | `cost / $20,000`, capped at 1 |
| Cluster | 0.05 | cluster 1 = 0.8, cluster 0 = 0.2 |

Base score thresholds: **>= 85 CRITICAL**, **>= 65 HIGH**, **>= 40 MEDIUM**, otherwise **LOW**.

Rule-based clinical overrides are applied after the weighted score:

1. High cardiac risk (>= 0.75) + low income + high predicted cost -> `CRITICAL` (score floor 88)
2. Extreme cardiac risk alone -> `CRITICAL` (score floor 80)
3. Elevated cardiac risk (>= 0.55) -> at least `HIGH`
4. High diabetes risk (>= 0.60) + low income -> at least `HIGH`

The weights and thresholds are design choices made for this project, not clinically validated values.

---

## Project structure

```
project/
├── index.html                 # Frontend (single page, talks to the API at http://127.0.0.1:8000)
├── requirements.txt
├── data/
│   ├── raw/                   # Original datasets
│   └── processed/             # Train/test .npz splits, feature lists, PCA/cluster arrays
├── eda/                       # Phase 1: per-dataset EDA scripts + plots/
├── preprocessing/             # Phase 2: phase2_preprocessing.py
├── training/                  # Phase 3: phase3_a.py (train), phase3_b.py (evaluate), run_phase3.py
├── models/
│   ├── *.pkl                  # Scalers, encoders, PCA, selected-feature lists
│   ├── phase3/                # All trained candidates + reports/ (comparison CSVs)
│   ├── phase4/                # Tuned candidates
│   └── final/                 # Selected models + final_model_registry.json
├── code/                      # Flat copy of all phase scripts, including Phase 4 and Phase 5
└── docs/                      # Project plan and research paper (.docx)
```

Phase 4 (`phase4_a.py`, `phase4_b.py`, `run_phase4.py`) and Phase 5 (`phase5_a.py`, `phase5_b.py`, `run_phase5.py`) currently live only in `code/`.

---

## Getting started

### 1. Install

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies: NumPy, pandas, scikit-learn, XGBoost, Optuna, imbalanced-learn, SHAP, FastAPI, Uvicorn, Pydantic, Matplotlib. The pinned versions were chosen for a 4 GB GPU / 8 GB RAM machine; XGBoost 2.x uses CUDA automatically when it is available.

### 2. Run the pipeline

Run the phases in order (each runner checks that the previous phase's outputs exist):

```bash
python code/phase1_run_all_eda.py          # Phase 1: EDA (use --only heart to run one dataset)
python code/phase2_preprocessing.py        # Phase 2: preprocessing
python code/run_phase3.py                  # Phase 3: train + evaluate (--eval-only to skip training)
python code/run_phase4.py                  # Phase 4: tune + select (--select-only to skip tuning)
python code/run_phase5.py                  # Phase 5: checks, engine self-test, launch API
```

The repository already includes the processed data and trained models, so you can skip straight to Phase 5 to run the app.

### 3. Run the app

```bash
python code/run_phase5.py                  # add --test-only for checks without starting the server
```

Then open `index.html` in a browser. The page shows a connection indicator and expects the API at `http://127.0.0.1:8000`.

---

## API

Base URL: `http://127.0.0.1:8000` (interactive docs at `/docs`).

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/models` | Lists loaded model artifacts |
| POST | `/predict` | Full prediction and vulnerability assessment |

**`POST /predict` input** (validated with Pydantic) is grouped by model:

- **Heart:** `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal`
- **Diabetes / lifestyle:** `high_bp, high_chol, bmi, smoker, stroke, heart_disease_hist, phys_activity, fruits, veggies, gen_health, ment_health, phys_health, diff_walk`
- **Income (Adult):** `education_num, hours_per_week, capital_gain, capital_loss, workclass, education, marital_status, occupation, relationship, race, adult_sex, native_country`
- **Insurance:** `children, region, ins_sex, ins_smoker, ins_bmi`

**Response:**

```json
{
  "heart_disease_prediction": "Yes",
  "heart_risk_probability": 0.0,
  "diabetes_risk_probability": 0.0,
  "income_level": ">50K",
  "predicted_medical_cost": 0.0,
  "cluster_group": 0,
  "vulnerability_score": 0.0,
  "vulnerability_level": "LOW",
  "processing_time_ms": 0.0
}
```

(Values above are placeholders showing the response shape.)

---

## Known issues / to-do before sharing

These were found while reviewing the project and are worth fixing before publishing the repo:

1. **`utils/config.py` is missing.** Nearly every script does `from utils.config import ...` (paths such as `MODELS_DIR`, `DATA_PROC_DIR`, `PLOTS_DIR`, dataset file paths, constants). Add this module to the repo or the scripts will not run.
2. **Hardcoded Windows paths.** `run_phase3.py`, `run_phase4.py` and `phase2_preprocessing.py` contain absolute `C:/Users/...` paths in their pre-flight checks. Replace them with paths derived from `utils.config` (as `phase5_a.py` already does).
3. **Duplicated code.** `code/` is a flat copy of `eda/`, `preprocessing/` and `training/`, while Phase 4 and 5 exist only in `code/`. Pick one layout (for example add `training/phase4_*.py` and a `backend/` folder) and remove the copies.
4. **Phase 5 location.** The script headers say "Upload to: project root/". Run them from there, or move them into a `backend/` package and update the imports.
5. **Frontend API URL** is hardcoded to `http://127.0.0.1:8000`, and CORS is open (`allow_origins=["*"]`). Make both configurable before any deployment.
6. **Repo hygiene.** Add a `.gitignore` for `__pycache__/` and consider Git LFS (or a download script) for the large `.pkl` files and the 22 MB diabetes CSV.
7. **Model limitations.** The heart model is trained on only 303 rows, and the income model uses sensitive attributes (race, sex, native country). Both deserve a note in any write-up.

---

## Documentation

- `docs/AI_Health_Risk_Project.docx` — project plan, architecture and pipeline description
- `docs/MHSRPS_Research_Paper.docx` — accompanying research paper

## Datasets

- [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [CDC Diabetes Health Indicators (BRFSS 2015)](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
- [UCI Adult Income](https://archive.ics.uci.edu/dataset/2/adult)
- [Medical Cost Personal Dataset (insurance)](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- [COIL 2000 Insurance Company Benchmark](https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000)

## License

No license specified yet. Add one (for example MIT) before making the repository public.
