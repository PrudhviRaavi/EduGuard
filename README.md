<div align="center">

# EduGuard
### Student Academic Success & Dropout Risk Prediction

<p>
  <img src="https://img.shields.io/badge/Python-3.13-0F172A?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/Streamlit-1.68.0-1D4ED8?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit 1.68.0" />
  <img src="https://img.shields.io/badge/scikit--learn-1.6.1-0284C7?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.6.1" />
  <img src="https://img.shields.io/badge/Tests-12%2F12%20Passing-059669?style=for-the-badge" alt="12 of 12 Tests Passing" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20ID%20697%20(CC%20BY%204.0)-475569?style=for-the-badge" alt="UCI Dataset ID 697" />
</p>

<p>
  <a href="https://eduguard-prudhvi.streamlit.app/">
    <img src="https://img.shields.io/badge/Launch%20Live%20Application-Streamlit%20Cloud-1D4ED8?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch Live Application" />
  </a>
  &nbsp;
  <a href="https://github.com/PrudhviRaavi/EduGuard">
    <img src="https://img.shields.io/badge/GitHub-Repository-0F172A?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository" />
  </a>
</p>

</div>

---

## Project Overview

**EduGuard** is an end-to-end machine learning platform and interactive **Streamlit** application designed to predict student academic outcomes—**Dropout**, **Enrolled**, or **Graduate**—at the end of the **first semester**. Built on real-world higher education records (`n = 4,424`), EduGuard pairs a verified Support Vector Machine (SVM) pipeline with transparent risk indicators, batch CSV scoring, cohort analytics, and Phase 5 evaluation reporting so academic advisors can intervene early and responsibly.

---

## Problem Statement

Student attrition in higher education impacts both learner progression and institutional outcomes. Identifying at-risk students only at the end of an academic year is often too late for effective support. Predicting outcomes from **first-semester** academic, financial, and enrollment signals—without leaking second-semester data—enables institutions to prioritize tutoring, academic advising, and financial aid outreach while students are still enrolled.

---

## Key Features

1. **Overview Dashboard** (`app_pages/overview.py`) — Displays cohort-level KPIs across `4,424` student records, standardized `Dropout` / `Enrolled` / `Graduate` distributions, and First Semester academic box plots.
2. **Individual Student Assessment** (`app_pages/individual_assessment.py`) — Interactive `30`-feature form with dataset record prefill/reset synchronization, cross-field academic consistency checks, live SVM outcome prediction, raw One-vs-Rest decision margin chart, and grounded intervention suggestions.
3. **Batch Student Assessment** (`app_pages/batch_assessment.py`) — Sample `10`-row CSV template download, comma/semicolon upload, header normalization, unseen categorical code warnings, chunked inference with progress bar (`25 MB` / `50,000` rows max), outcome filtering, `500`-row preview, and full CSV export.
4. **Academic Risk Analysis** (`app_pages/risk_analysis.py`) — Ranks predicted `Dropout` records by raw `Decision Score (Dropout)`, provides a Predicted vs. Historical Actual Outcome cross-tab, supports tuition/outcome filtering, and exports the filtered at-risk cohort CSV.
5. **Student Insights** (`app_pages/student_insights.py`) — Permutation feature importance in both **Aggregated (`30` original features)** and **Transformed (`245` encoded features)** views, plus academic and financial breakdowns with **Outcome Rates (%)** vs. **Student Counts** toggle.
6. **Model Performance** (`app_pages/model_performance.py`) — Phase 5 held-out test metrics (`n = 885`), Baseline vs. Tuned SVM comparison, interactive confusion matrix, per-class classification reports, and SVM decision-score mechanics.

---

## Live Application

The deployed EduGuard application is hosted publicly on **Streamlit Community Cloud**:

<p>
  <a href="https://eduguard-prudhvi.streamlit.app/">
    <img src="https://img.shields.io/badge/Open%20Live%20EduGuard%20App-https%3A%2F%2Feduguard--prudhvi.streamlit.app%2F-1D4ED8?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Live EduGuard App" />
  </a>
</p>

---

## Application Screenshots

Genuine captures from the live running Streamlit application:

| Overview Dashboard | Individual Assessment |
|---|---|
| ![Overview Dashboard](screenshots/01_overview_dashboard.png) | ![Individual Student Assessment](screenshots/02_individual_assessment.png) |
| *Cohort KPIs, target distribution (`Dropout`, `Enrolled`, `Graduate`), and 1st-semester academic indicators.* | *30-feature assessment form, dataset record prefill, live SVM prediction, and decision-margin breakdown.* |

| Batch Assessment | Academic Risk Analysis |
|---|---|
| ![Batch Student Assessment](screenshots/03_batch_assessment.png) | ![Academic Risk Analysis](screenshots/04_academic_risk_analysis.png) |
| *CSV schema template, validation, chunked batch inference, outcome filtering, and downloadable results.* | *Ranked predicted-Dropout cohort, Predicted vs. Historical Actual cross-tab, and at-risk CSV export.* |

| Student Insights | Model Performance |
|---|---|
| ![Student Insights](screenshots/05_student_insights.png) | ![Model Performance](screenshots/06_model_performance.png) |
| *Aggregated 30-feature permutation importance and financial/enrollment outcome rate comparisons.* | *Phase 5 held-out test metrics (`n = 885`), Baseline vs. Tuned SVM comparison, and confusion matrix.* |

---

## Dataset

- **Dataset:** *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository, Dataset ID 697)
- **Source:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- **Records & Features:** `4,424` student records, `36` original input features, and `1` `Target` column (`30` First Semester features used in production, transformed into `245` dense features).
- **Target Classes:** `Dropout` (`1,421` | `32.12%`), `Enrolled` (`794` | `17.95%`), `Graduate` (`2,209` | `49.93%`).
- **Attribution & License:** Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021), Polytechnic Institute of Portalegre. Licensed under **CC BY 4.0**. See [dataset/README.md](dataset/README.md) for full details.

---

## Machine Learning Workflow

1. **Phase 1 – Data Understanding:** [01_Data_Understanding.ipynb](notebooks/01_Data_Understanding.ipynb) — Schema audit, target class distribution, and feature inventory.
2. **Phase 2 – Exploratory Data Analysis:** [02_Exploratory_Data_Analysis.ipynb](notebooks/02_Exploratory_Data_Analysis.ipynb) — Academic progression, tuition compliance, and financial indicator analysis.
3. **Phase 3 – Data Preprocessing:** [03_Data_Preprocessing.ipynb](notebooks/03_Data_Preprocessing.ipynb) — Stratified `80/20` split (`3,539` train / `885` test), imputation, one-hot encoding, and scaling (`first_semester_preprocessor.joblib`).
4. **Phase 4 – Model Building:** [04_Model_Building.ipynb](notebooks/04_Model_Building.ipynb) — Multi-algorithm benchmarking across Enrollment and First Semester scenarios.
5. **Phase 5 – Model Evaluation & Improvement:** [05_Model_Evaluation_Improvement.ipynb](notebooks/05_Model_Evaluation_Improvement.ipynb) — 5-fold cross-validation, grid-search tuning, Dropout detection evaluation, and permutation importance.

---

## Model Experimentation

Six supervised classification algorithms were benchmarked under identical preprocessing across two temporal scenarios:

- **Algorithms Compared:** Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine (SVM), and Extra Trees.
- **Prediction Scenarios:**
  - **Enrollment-Time Prediction (`24` features):** Uses only demographic, socioeconomic, and admission-time features available at enrollment (best SVM Test Macro F1: `54.59%`).
  - **First-Semester Prediction (`30` features):** Adds `6` first-semester curricular unit features, boosting SVM Test Macro F1 by **+12.02 percentage points** to `66.61%`.

---

## Model Performance

### Held-Out Test Set (`n = 885`) & 5-Fold Cross-Validation

| Evaluation Split / Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **Baseline SVM (Test, Selected)** | **70.73%** | **67.43%** | **68.11%** | **67.43%** | **66.61%** |
| Baseline SVM (5-Fold CV Mean) | 71.97% | 68.39% | — | — | 67.76% |
| Tuned SVM (`C=10, gamma=0.01, rbf, balanced`, Test) | 69.60% | 66.48% | 66.82% | 66.48% | 65.65% |

### Dropout Detection (Baseline SVM, Held-Out Test `n = 284`)

- **Precision:** `82.41%` | **Recall:** `62.68%` | **F1-Score:** `71.20%`

> **Why the Original Baseline SVM Was Retained:** Although hyperparameter tuning improved 5-fold CV Macro F1 slightly (`68.36%` vs. `67.76%`), the Tuned SVM dropped on the unseen held-out test set (`65.65%` vs. `66.61%` Test Macro F1). The original Baseline SVM (`C=1.0`, `gamma='scale'`, `kernel='rbf'`, `class_weight='balanced'`) was therefore retained. Note that dataset-level accuracy (`70.73%`) measures aggregate test performance and is **not** a calibrated probability or individual prediction confidence.

---

## System Architecture

```mermaid
flowchart TD
    A["Student Input / CSV Upload"] --> B["Input Validation & Header Normalization (src/validation.py)"]
    B --> C["Fitted Preprocessing Pipeline (first_semester_preprocessor.joblib)"]
    C --> D["245-Feature Transformation & Dense Conversion (toarray)"]
    D --> E["Original Baseline SVM Model (baseline_best_model.joblib)"]
    E --> F["predict() Outcome & OvR decision_function() Scores"]
    F --> G["Streamlit Dashboard, Risk Analysis & Insights"]
```

---

## Technology Stack

- **Language:** Python `3.13` (`3.13.7`)
- **Web Framework:** Streamlit `1.68.0`
- **Machine Learning:** Scikit-learn `1.6.1`
- **Data & Numerics:** Pandas `3.1.2`, NumPy `2.5.5`, SciPy `1.18.1`
- **Visualization & Serialization:** Plotly `7.2.0`, Joblib `1.6.0`

---

## Project Structure

```text
EduGuard/
├── .streamlit/config.toml                         # Theme, upload limit (25 MB) & browser config
├── app_pages/
│   ├── overview.py                                # Overview Dashboard
│   ├── individual_assessment.py                   # Individual Student Assessment
│   ├── batch_assessment.py                        # Batch Student Assessment
│   ├── risk_analysis.py                           # Academic Risk Analysis
│   ├── student_insights.py                        # Student Insights
│   └── model_performance.py                       # Model Performance
├── artifacts/
│   ├── baseline_best_model.joblib                 # Verified Baseline First-Semester SVM
│   ├── data.csv                                   # Original UCI dataset (semicolon-delimited)
│   ├── feature_importance.csv                     # Permutation importance (245 features)
│   ├── first_semester_feature_names.csv           # Exact 245-feature ordering
│   ├── first_semester_preprocessor.joblib         # Fitted ColumnTransformer (30 -> 245)
│   └── phase5_summary.csv                         # Phase 5 model selection summary
├── dataset/
│   ├── README.md                                  # UCI dataset documentation & CC BY 4.0
│   └── data.csv                                   # Original UCI dataset copy
├── models/
│   ├── EduGuard_Phase3_Preprocessed/              # Phase 3 train/test arrays & preprocessors
│   ├── EduGuard_Phase4_Results/                   # Phase 4 multi-model benchmarking CSVs
│   └── EduGuard_Phase5_Results/                   # Phase 5 reports, CV & 885 test predictions
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Data_Preprocessing.ipynb
│   ├── 04_Model_Building.ipynb
│   └── 05_Model_Evaluation_Improvement.ipynb
├── presentation/
│   ├── EduGuard_Project_Presentation.pptx         # 20-slide project presentation
│   └── README.md
├── reports/
│   ├── EduGuard_Final_Project_Report.md           # Editable academic report source
│   └── EduGuard_Final_Project_Report.pdf          # Final academic project report (PDF)
├── screenshots/                                   # Genuine live Streamlit screenshots (6 PNGs)
├── src/
│   ├── __init__.py
│   ├── artifacts.py                               # Cached read-only loaders & startup verification
│   ├── charts.py                                  # Plotly visualizations
│   ├── explanations.py                            # Grounded assessment & intervention summaries
│   ├── predictor.py                               # Dense conversion & chunked SVM inference
│   └── validation.py                              # Schema derivation & batch/consistency validation
├── tests/
│   └── test_pipeline.py                           # 12-test unit, pipeline & AppTest suite
├── .gitignore
├── README.md
├── requirements.txt
└── streamlit_app.py                               # Streamlit entry point & navigation
```

---

## Installation and Local Execution

Python **3.13** and `scikit-learn==1.6.1` must remain compatible with the serialized `.joblib` model and preprocessor artifacts. Run the following commands in **Windows PowerShell**:

```powershell
git clone https://github.com/PrudhviRaavi/EduGuard.git
cd EduGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## Deployment

EduGuard is deployed on **Streamlit Community Cloud** directly from the `main` branch (`streamlit_app.py`, Python `3.13`):

- **Live URL:** https://eduguard-prudhvi.streamlit.app/
- **Troubleshooting:** Ensure `scikit-learn==1.6.1` and Python `3.13` are configured in deployment settings so `first_semester_preprocessor.joblib` unpickles cleanly, and keep batch CSV uploads under `25 MB` (`50,000` rows max).

---

## Testing

Run the automated test suite locally:

```powershell
python -m unittest discover -s tests -v
```

Latest verified run: **12/12 tests passed**, covering 245-feature alignment, chunked inference on real records, trailing-tab header normalization, unseen-category warnings, cross-field academic consistency checks, explanation generation, aggregated 30-feature importance, genuine 885-record confusion matrix verification, startup missing-artifact guards, individual form prefill/reset synchronization, and headless `AppTest` rendering of `streamlit_app.py` and all six `app_pages/*.py` pages.

---

## Limitations

- **No Calibrated Probabilities:** `SVC(probability=False)` does not output calibrated prediction probabilities.
- **Decision Scores Are Not Probabilities:** `decision_function()` values represent signed distances to One-vs-Rest hyperplanes, not percentage confidence.
- **Decision-Support Only:** Outputs are early-warning indicators intended to assist advisors, not definitive judgments.
- **Free Hosting Tier Constraints:** Streamlit Community Cloud's free tier may put inactive apps to sleep and enforces container memory limits (`25 MB` / `50,000`-row batch cap applied).
- **UCI Numeric Category Codes:** Categorical fields display numeric UCI codes directly where external label dictionaries are not assumed.

---

## Responsible Use

EduGuard is designed strictly to support human academic advising and proactive student outreach (tutoring, mentoring, and financial aid referrals). Model predictions must never be used as the sole basis for automated or punitive academic decisions.

---

## Author

**Prudhvi Raavi**  
GitHub: https://github.com/PrudhviRaavi
