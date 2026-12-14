# EduGuard – Student Academic Success & Dropout Risk Prediction

EduGuard is an end-to-end machine learning project and interactive Streamlit web application built to identify student dropout risk early using **First Semester** academic, demographic, enrollment, and macroeconomic indicators.

---

## Problem Statement

Student attrition in higher education impacts both student outcomes and institutional resources. Identifying at-risk students early—at the end of their **first semester**, rather than waiting until the end of the academic year—enables timely academic advising, tutoring, and financial support interventions.

## Project Objectives

1. Understand and explore the UCI *Predict Students' Dropout and Academic Success* dataset across 4,424 student records.
2. Build a leakage-free **First Semester** preprocessing pipeline (`ColumnTransformer`) without relying on second-semester features.
3. Train, evaluate, and compare multiple classification models using **Macro F1** and **Balanced Accuracy** to handle class imbalance across `Dropout`, `Enrolled`, and `Graduate`.
4. Deploy the verified best model in a modular, transparent **Streamlit** application with individual assessment, batch CSV scoring, risk analysis, cohort insights, and Phase 5 evaluation reporting.

---

## Dataset Description & Source

- **Source:** UCI Machine Learning Repository – *Predict Students' Dropout and Academic Success* (Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V., 2021; Dataset ID 697).
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Records:** `4,424` students (`1,421` Dropout, `794` Enrolled, `2,209` Graduate).
- **Input Features:** `36` original features in `artifacts/data.csv`; `30` First Semester features are used by the production model (`18` categorical, `12` numerical), expanding to `245` dense features after one-hot encoding and standard scaling.

---

## Technology Stack

- **Language:** Python 3.13.7
- **ML & Data:** `scikit-learn==1.6.1`, `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `joblib==1.6.0`
- **Web Application & Visualization:** `streamlit==1.68.0`, `plotly==7.2.0`
- **Testing:** `unittest` + `streamlit.testing.v1.AppTest`

---

## Five-Phase ML Workflow

1. **Phase 1 – Data Understanding** ([01_Data_Understanding.ipynb](notebooks/01_Data_Understanding.ipynb)): Schema inspection, target distribution, and feature inventory.
2. **Phase 2 – Exploratory Data Analysis** ([02_Exploratory_Data_Analysis.ipynb](notebooks/02_Exploratory_Data_Analysis.ipynb)): Academic, financial, and demographic pattern analysis.
3. **Phase 3 – Data Preprocessing** ([03_Data_Preprocessing.ipynb](notebooks/03_Data_Preprocessing.ipynb)): Train/test split (`3,539` train / `885` test), First Semester feature selection, imputation, one-hot encoding, and scaling (`first_semester_preprocessor.joblib`).
4. **Phase 4 – Model Building** ([04_Model_Building.ipynb](notebooks/04_Model_Building.ipynb)): Baseline model benchmarking across classifiers.
5. **Phase 5 – Model Evaluation & Improvement** ([05_Model_Evaluation_Improvement.ipynb](notebooks/05_Model_Evaluation_Improvement.ipynb)): Hyperparameter tuning, cross-validation, permutation feature importance, and final model selection.

---

## Model Comparison & Evaluation Results (Held-Out Test Set, `n = 885`)

| Model | Test Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| **Baseline SVM (Selected)** | **70.73%** | **67.43%** | **68.11%** | **67.43%** | **66.61%** |
| Tuned SVM (`C=10, gamma=0.01, rbf, balanced`) | 69.60% | 66.48% | 66.82% | 66.48% | 65.65% |

### Baseline SVM Per-Class Test Report (`n = 885`)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Dropout** | 82.41% | 62.68% | 71.20% | 284 |
| **Enrolled** | 39.26% | 59.75% | 47.38% | 159 |
| **Graduate** | 82.67% | 79.86% | 81.24% | 442 |

### Best Model Explanation

The **Baseline Support Vector Machine (`SVC`)** (`kernel='rbf'`, `C=1.0`, `gamma='scale'`, `class_weight='balanced'`, `decision_function_shape='ovr'`, `probability=False`) was retained over the Tuned SVM because it achieved a higher held-out **Test Macro F1** (`66.61%` vs. `65.65%`) and higher **Test Accuracy** (`70.73%` vs. `69.60%`).

Because `probability=False`, the model uses `predict()` for class labels and `decision_function()` for raw One-vs-Rest hyperplane margin scores rather than calibrated probabilities. Sparse outputs from the fitted `ColumnTransformer` are converted to dense arrays (`toarray()`) prior to inference.

---

## Application Features

1. **Overview Dashboard** (`app_pages/overview.py`): Cohort KPIs, standardized `Dropout` / `Enrolled` / `Graduate` distributions, and First Semester academic box plots.
2. **Individual Student Assessment** (`app_pages/individual_assessment.py`): 30-feature input form with dataset record prefill/reset synchronization, cross-field academic consistency warnings, live SVM prediction, raw OvR decision margin chart, and grounded intervention suggestions.
3. **Batch Student Assessment** (`app_pages/batch_assessment.py`): Sample 10-row CSV template download, comma/semicolon CSV upload, header normalization, unseen categorical code warnings, chunked inference with progress indicator, outcome filtering, 500-row interactive preview, and full CSV export.
4. **Academic Risk Analysis** (`app_pages/risk_analysis.py`): Ranks predicted `Dropout` records by raw `Decision Score (Dropout)`, provides a Predicted vs. Historical Actual cross-tab, supports tuition/outcome filtering, and exports the filtered at-risk cohort CSV.
5. **Student Insights** (`app_pages/student_insights.py`): Permutation feature importance in both **Aggregated (30 original features)** and **Transformed (245 encoded features)** views, plus academic and financial breakdowns with **Outcome Rates (%)** vs. **Student Counts** toggle.
6. **Model Performance** (`app_pages/model_performance.py`): Phase 5 comparison metrics, interactive 885-record held-out test confusion matrix, per-class classification reports, and SVM hyperparameter/decision-score documentation.

---

## Architecture & Folder Structure

```text
EduGuard/
├── .streamlit/config.toml            # Theme & chart color configuration
├── artifacts/                        # Verified production SVM, preprocessor & data.csv
├── dataset/                          # Original UCI dataset & CC BY 4.0 documentation
├── models/
│   ├── EduGuard_Phase3_Preprocessed/ # Phase 3 train/test splits & preprocessors
│   ├── EduGuard_Phase4_Results/      # Phase 4 benchmarking outputs
│   └── EduGuard_Phase5_Results/      # Phase 5 reports, comparisons & 885 test predictions
├── notebooks/                        # Completed Jupyter notebooks (Phases 1–5)
├── presentation/                     # 20-slide PowerPoint presentation & README
├── reports/                          # Final Project Report (Markdown & PDF)
├── screenshots/                      # Genuine live Streamlit application screenshots
├── src/
│   ├── artifacts.py                  # Cached read-only loaders
│   ├── validation.py                 # Schema derivation, normalization & consistency checks
│   ├── predictor.py                  # Dense conversion, 245-feature check & chunked inference
│   ├── explanations.py               # Grounded assessment summaries & interventions
│   └── charts.py                     # Plotly visualizations
├── app_pages/                        # Six Streamlit multipage modules
├── tests/test_pipeline.py            # Automated unit, pipeline & AppTest suite
├── streamlit_app.py                  # Application entry point & navigation
├── requirements.txt                  # Exact pinned dependencies (Python 3.13, scikit-learn 1.6.1)
├── .gitignore
└── README.md
```

---

## Installation & Local Execution

Using Python **3.13** and `scikit-learn==1.6.1` is required to match the serialized preprocessor and SVM artifacts:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

---

## Streamlit Community Cloud Deployment

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
2. Select:
   - **Repository:** `PrudhviRaavi/EduGuard`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
3. Open **Advanced settings** and set **Python version** to **3.13** (to match `scikit-learn==1.6.1` and the serialized `.joblib` artifacts).
4. Ensure the following required files are present on `main`:
   - `streamlit_app.py`, `requirements.txt`, `.streamlit/config.toml`
   - `artifacts/baseline_best_model.joblib`, `artifacts/first_semester_preprocessor.joblib`, `artifacts/first_semester_feature_names.csv`, `artifacts/data.csv`, `artifacts/feature_importance.csv`, `artifacts/phase5_summary.csv`
   - `models/EduGuard_Phase5_Results/` evaluation CSVs
5. Click **Deploy**. No secrets or API keys are required.

### Troubleshooting

- **`_RemainderColsList` or `InconsistentVersionWarning` error:** Verify `scikit-learn==1.6.1` and Python `3.13` are active in the deployment environment.
- **Startup Artifact Verification Failed:** Confirm `artifacts/` and `models/EduGuard_Phase5_Results/` are committed and intact on the `main` branch.
- **CSV Upload Rejected:** Ensure uploaded batch CSVs are under `25 MB` (`50,000` rows max) and include all `30` First Semester columns.

---

## Screenshots

Genuine captures from the live running Streamlit application:

| Overview Dashboard | Individual Student Assessment |
|---|---|
| ![Overview Dashboard](screenshots/01_overview_dashboard.png) | ![Individual Student Assessment](screenshots/02_individual_assessment.png) |

| Batch Student Assessment | Academic Risk Analysis |
|---|---|
| ![Batch Student Assessment](screenshots/03_batch_assessment.png) | ![Academic Risk Analysis](screenshots/04_academic_risk_analysis.png) |

| Student Insights | Model Performance |
|---|---|
| ![Student Insights](screenshots/05_student_insights.png) | ![Model Performance](screenshots/06_model_performance.png) |

---

## Testing Results

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Latest verified run: **11/11 tests passed**, covering 245-feature pipeline alignment, chunked inference on real records, trailing-tab header normalization, unseen-category warnings, cross-field academic validation, explanation generation, aggregated 30-feature importance, genuine 885-record Phase 5 confusion matrix verification, form prefill/reset synchronization, and headless `AppTest` rendering of `streamlit_app.py` and all six `app_pages/*.py` pages.

---

## Limitations & Responsible-Use Statement

- **No Calibrated Probabilities:** The Baseline SVM (`probability=False`) outputs raw One-vs-Rest `decision_function()` margins, which must not be interpreted as percentage probabilities.
- **Encoded Category Codes:** Categorical dropdowns display the UCI dataset's numeric category codes directly.
- **Decision Support Only:** EduGuard is an early-warning decision-support tool intended to assist academic advisors and student support teams. Predictions should never be used as the sole basis for punitive or automated academic decisions.
