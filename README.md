# AI-Based Health & Socio-Economic Risk Prediction System

**Course:** Predictive Analysis (702DB0E003) — NMIMS  
**Hardware target:** RTX 2050 (4GB VRAM) | Intel i5-11th Gen | 8GB RAM

---

## Project Structure

```
project/
├── data/
│   ├── raw/                  ← Place all raw dataset files here
│   └── processed/            ← Preprocessed splits saved here (Phase 2)
├── eda/
│   ├── plots/                ← Correlation heatmaps saved here
│   ├── eda_heart.py
│   ├── eda_diabetes.py
│   ├── eda_adult.py
│   ├── eda_insurance.py
│   ├── eda_coil.py
│   └── run_all_eda.py        ← Master EDA runner
├── models/                   ← Saved .pkl model files (Phase 8)
├── backend/                  ← FastAPI application (Phase 9)
├── frontend/                 ← HTML/CSS/JS UI (Phase 10)
├── utils/
│   └── config.py             ← Hardware-aware global constants
├── preprocessing/            ← Phase 2 preprocessing pipelines
├── feature_selection/        ← Phase 3 feature selection
├── training/                 ← Phase 4-7 model training
├── evaluation/               ← Model comparison utilities
├── integration/              ← Vulnerability engine (Phase 9)
├── setup_project.py          ← Run once to create folders
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Setup environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/Mac

pip install -r requirements.txt
```

### 2. Create project folders

```bash
python setup_project.py
```

### 3. Place datasets in `data/raw/`

| File | Source |
|------|--------|
| `processed.cleveland.data` | Heart Disease (UCI) |
| `diabetes_binary_health_indicators_BRFSS2015.csv` | CDC BRFSS 2015 |
| `adult.data` | UCI Adult Income |
| `insurance.csv` | Kaggle Medical Cost Personal |
| `ticdata2000.txt` | COIL 2000 Insurance Benchmark |

### 4. Run Phase 1 EDA

```bash
# Run all datasets sequentially
python eda/run_all_eda.py

# Run only one dataset
python eda/run_all_eda.py --only heart
python eda/run_all_eda.py --only diabetes
python eda/run_all_eda.py --only adult
python eda/run_all_eda.py --only insurance
python eda/run_all_eda.py --only coil
```

---

## Dataset Overview

| Dataset | Rows | Cols | Task | Key Challenge |
|---------|------|------|------|---------------|
| Heart Disease (Cleveland) | 303 | 14 | Binary Classification | 6 missing values |
| CDC Diabetes BRFSS2015 | 253,680 | 22 | Binary Classification | 86% class imbalance |
| Adult Income | 32,561 | 15 | Binary Classification | '?' missing values |
| Insurance Cost | 1,337 | 7 | Regression | Right-skewed target |
| COIL 2000 | 5,822 | 86 | Clustering + Classification | 85 features, 15.7:1 imbalance |

---

## Hardware Optimizations Applied

- All datasets cast to `float32`/`int8` on load (saves 40-50% RAM)
- Datasets processed **sequentially** — never all loaded at once
- Explicit `gc.collect()` between phases
- Correlation heatmap for CDC dataset uses 5k-row sample (statistically equivalent)
- COIL 2000 heatmap shows top 20 features only (86×86 is unreadable)
- `matplotlib.use("Agg")` — non-interactive backend (no display memory)

---

## Phase Roadmap

| Phase | Script | Status |
|-------|--------|--------|
| 1 — EDA | `eda/run_all_eda.py` | ✅ Current |
| 2 — Preprocessing | `preprocessing/run_preprocessing.py` | Next |
| 3 — Feature Selection | `feature_selection/run_selection.py` | Pending |
| 4 — Heart Classifiers | `training/train_heart.py` | Pending |
| 5 — Diabetes & Adult | `training/train_lifestyle.py` | Pending |
| 6 — Regression | `training/train_insurance.py` | Pending |
| 7 — Clustering | `training/train_coil.py` | Pending |
| 8 — Tuning & Saving | `training/hyperparameter_tuning.py` | Pending |
| 9 — Backend API | `backend/app.py` | Pending |
| 10 — Frontend | `frontend/index.html` | Pending |
