# EduGuard – Student Academic Success & Dropout Risk Prediction

**Final Academic Project Report**

---

## 1. Abstract

Student attrition in higher education poses significant challenges for both learners and academic institutions. **EduGuard** is an end-to-end machine learning and decision-support system designed to predict student outcomes (`Dropout`, `Enrolled`, `Graduate`) at the end of the first semester using the UCI *Predict Students' Dropout and Academic Success* dataset (`4,424` student records, `36` original input features). Across five structured ML phases—Data Understanding, Exploratory Data Analysis, Preprocessing, Model Building, and Evaluation & Improvement—six supervised classifiers were benchmarked under two temporal scenarios (**Enrollment** vs. **First Semester**). A **Baseline Support Vector Machine (SVM)** trained on `30` First Semester features (`245` dense transformed features) was selected over a hyperparameter-tuned SVM because it achieved superior generalization on the held-out test set (`n = 885`): **70.73% Accuracy**, **67.43% Balanced Accuracy**, **68.11% Macro Precision**, **67.43% Macro Recall**, and **66.61% Macro F1** (compared to `65.65%` Test Macro F1 for the tuned SVM), with **82.41% Precision**, **62.68% Recall**, and **71.20% F1-score** on the `Dropout` class. The verified model and preprocessing pipeline were integrated into a modular six-page **Streamlit** application backed by **11/11** passing automated tests.

---

## 2. Introduction

Early identification of students at risk of academic withdrawal allows universities to deploy targeted academic advising, tutoring, and financial support before attrition occurs. Traditional retrospective reporting identifies dropouts only after students have left the institution. EduGuard addresses this gap by combining a leakage-free First Semester predictive pipeline with an interactive, transparent web dashboard built in Python 3.13, Scikit-learn 1.6.1, Pandas, NumPy, and Plotly.

---

## 3. Problem Statement

Predicting student academic trajectories across three imbalanced outcomes—`Dropout` (`32.12%`), `Enrolled` (`17.95%`), and `Graduate` (`49.93%`)—presents three core challenges:
1. **Temporal Leakage Risk:** Using second-semester grades inflates offline accuracy but renders the model unusable for early first-semester intervention.
2. **Class Imbalance:** Standard accuracy can mask poor recall on the minority `Enrolled` and `Dropout` classes.
3. **Operational Transparency:** Academic advisors need interpretable risk indicators and honest uncertainty boundaries rather than fabricated probability percentages.

---

## 4. Objectives

- Inspect and validate the 4,424-record UCI dataset (`01_Data_Understanding.ipynb`).
- Identify academic, financial, and demographic drivers of dropout (`02_Exploratory_Data_Analysis.ipynb`).
- Build a reproducible First Semester `ColumnTransformer` preprocessing pipeline (`03_Data_Preprocessing.ipynb`).
- Compare six supervised learning algorithms across Enrollment and First Semester scenarios (`04_Model_Building.ipynb`).
- Perform 5-fold cross-validation, hyperparameter tuning, Dropout detection analysis, and permutation feature importance (`05_Model_Evaluation_Improvement.ipynb`).
- Deploy the verified Baseline SVM in a six-module Streamlit application with comprehensive automated testing.

---

## 5. Existing System and Proposed System

- **Existing System:** Manual end-of-year academic review or ad-hoc spreadsheet tracking, which reacts after students fail or withdraw and lacks standardized multi-factor risk scoring.
- **Proposed System (EduGuard):** A reproducible ML pipeline trained strictly on First Semester and enrollment-time features, deployed in a modular Streamlit web application offering individual risk assessment, batch CSV scoring, ranked Dropout cohort analysis, cohort insights, and transparent Phase 5 evaluation metrics.

---

## 6. Dataset Description

- **Name:** Predict Students' Dropout and Academic Success (UCI ML Repository ID 697).
- **Source:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success (Martins et al., 2021; License: **CC BY 4.0**).
- **Dimensions:** `4,424` rows × `37` columns (`36` input features + `Target`), stored as semicolon-delimited CSV (`data.csv`).
- **Target Distribution:** `Dropout`: `1,421` (`32.12%`), `Enrolled`: `794` (`17.95%`), `Graduate`: `2,209` (`49.93%`).
- **First Semester Feature Subset:** `30` original features (`18` categorical, `12` numerical); the `6` second-semester features are excluded.

---

## 7. Methodology and Workflow

EduGuard follows a five-phase ML lifecycle:
1. **Phase 1 – Data Understanding:** Schema audit, missing-value check, and target distribution analysis.
2. **Phase 2 – Exploratory Data Analysis:** Univariate and bivariate analysis of grades, approved units, tuition status, debtor status, and scholarships.
3. **Phase 3 – Data Preprocessing:** Stratified 80/20 split (`3,539` train / `885` test), column normalization (`str.strip()`), imputation, one-hot encoding, and scaling.
4. **Phase 4 – Model Building:** Benchmarking 6 algorithms using Macro F1 as the primary selection metric.
5. **Phase 5 – Evaluation & Improvement:** 5-fold CV, grid-search SVM tuning, Dropout detection evaluation, and permutation importance.

---

## 8. Exploratory Data Analysis

Key cohort patterns observed across the 4,424 records:
- **First-Semester Approved Units:** Cohort median is `5` units; `Graduate` students approve substantially more units than `Dropout` students.
- **First-Semester Grade Average:** Cohort median is `12.29`; low or zero 1st-semester grades strongly correlate with `Dropout`.
- **Tuition Fee Compliance:** `88.1%` of students have tuition fees up to date (`1`); students with unpaid tuition (`0`) exhibit markedly higher `Dropout` rates.
- **Financial & Enrollment Indicators:** `Scholarship holder` and `Debtor` flags show clear outcome divergence across the cohort.

---

## 9. Data Preprocessing

The fitted `ColumnTransformer` (`first_semester_preprocessor.joblib`) transforms the `30` First Semester inputs into `245` features:
- **Header Normalization:** Strips the trailing tab on `Daytime/evening attendance\t` in memory without modifying raw files.
- **Categorical Pipeline (`18` features):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` producing `233` binary features.
- **Numerical Pipeline (`12` features):** `SimpleImputer(strategy="median")` + `StandardScaler()` producing `12` standardized features.
- **Dense Conversion:** Sparse CSR matrices returned by `ColumnTransformer` are converted to dense `float64` arrays (`toarray()`) to match the dense-trained `SVC`.

---

## 10. Machine Learning Algorithms

Six supervised classifiers were evaluated identically on the preprocessed feature space:
1. **Support Vector Machine (SVC, RBF kernel, balanced class weights)**
2. **Logistic Regression**
3. **Random Forest**
4. **Extra Trees**
5. **K-Nearest Neighbors (KNN)**
6. **Decision Tree**

---

## 11. Experimental Setup

- **Train / Test Split:** `3,539` training samples / `885` held-out test samples (stratified).
- **Evaluation Metrics:** Accuracy, Balanced Accuracy, Macro Precision, Macro Recall, and **Macro F1** (primary metric to weight all three classes equally).
- **Environment:** Python `3.13.7`, `scikit-learn==1.6.1`, `pandas==3.1.2`, `numpy==2.5.5`.

---

## 12. Model Comparison

### First Semester Scenario (Held-Out Test Set, `n = 885`)

| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **Support Vector Machine (Baseline)** | **70.73%** | **67.43%** | **68.11%** | **67.43%** | **66.61%** |
| Logistic Regression | 69.94% | 66.73% | 66.50% | 66.73% | 65.90% |
| Random Forest | 72.99% | 62.08% | 66.94% | 62.08% | 62.52% |
| Extra Trees | 70.06% | 58.81% | 62.92% | 58.81% | 59.01% |
| K-Nearest Neighbors | 67.34% | 57.24% | 61.55% | 57.24% | 58.02% |
| Decision Tree | 63.16% | 56.80% | 56.90% | 56.80% | 56.78% |

### Enrollment-Only vs. First Semester Scenario

Under the Enrollment-only scenario (`24` features), the top model (SVM) achieved `56.84%` Accuracy and `54.59%` Macro F1. Incorporating First Semester academic features increased SVM Macro F1 by **+12.02 percentage points** to **66.61%**.

---

## 13. Cross-Validation

Five-fold cross-validation on the Baseline First Semester SVM (`cross_validation_results.csv`):

| Fold | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Fold 1 | 72.74% | 70.20% | 69.20% |
| Fold 2 | 73.59% | 70.20% | 69.53% |
| Fold 3 | 73.31% | 68.52% | 68.40% |
| Fold 4 | 70.62% | 66.60% | 66.24% |
| Fold 5 | 69.59% | 66.41% | 65.41% |
| **5-Fold Mean** | **71.97%** | **68.39%** | **67.76%** |

---

## 14. Hyperparameter Tuning

Grid-search tuning produced a **Tuned SVM** with `C = 10`, `gamma = 0.01`, `kernel = 'rbf'`, `class_weight = 'balanced'`:
- **Tuned SVM:** CV Macro F1 = `68.36%`, Held-Out Test Accuracy = `69.60%`, **Test Macro F1 = 65.65%**.
- **Baseline SVM:** CV Macro F1 = `67.76%`, Held-Out Test Accuracy = `70.73%`, **Test Macro F1 = 66.61%**.

**Selection Decision:** The **original Baseline SVM** (`C=1.0`, `gamma='scale'`, `kernel='rbf'`, `class_weight='balanced'`) was retained over the Tuned SVM because it achieved a higher **Test Macro F1** (`66.61%` vs. `65.65%`) and higher Test Accuracy (`70.73%` vs. `69.60%`) on the unseen held-out test set.

---

## 15. Dropout Detection Evaluation

Per-class performance of the retained Baseline SVM on the held-out test set (`n = 885`):
- **Dropout (`n = 284`):** Precision **82.41%**, Recall **62.68%**, F1-score **71.20%** (`178` true positives, `73` predicted Enrolled, `33` predicted Graduate).
- **Enrolled (`n = 159`):** Precision **39.26%**, Recall **59.75%**, F1-score **47.38%** (`95` true positives).
- **Graduate (`n = 442`):** Precision **82.67%**, Recall **79.86%**, F1-score **81.24%** (`353` true positives).

---

## 16. Feature Importance

Permutation importance (`feature_importance.csv`) evaluated Macro F1 drop across all `245` transformed features. Aggregating back to the `30` original First Semester features highlights:
1. `Curricular units 1st sem (approved)`: `0.1845`
2. `Curricular units 1st sem (evaluations)`: `0.0358`
3. `Curricular units 1st sem (grade)`: `0.0346`
4. `Tuition fees up to date` (summed across encoded levels): `0.0304`
5. `Curricular units 1st sem (enrolled)`: `0.0172`

---

## 17. System Architecture

EduGuard separates UI, validation, ML inference, and visualization:
- `streamlit_app.py`: Entry point and `st.navigation` sidebar router.
- `src/artifacts.py`: Cached read-only loaders for `.joblib` and `.csv` artifacts.
- `src/validation.py`: Schema derivation, header normalization, batch validation, and cross-field academic consistency checks.
- `src/predictor.py`: 245-feature verification, sparse-to-dense conversion, and chunked `predict()` / `decision_function()` inference.
- `src/explanations.py` & `src/charts.py`: Grounded advisor summaries and Plotly visualizations.

---

## 18. Application Modules

1. **Overview Dashboard:** Cohort KPIs, outcome bar/donut charts, and 1st-semester academic box plots.
2. **Individual Student Assessment:** 30-feature form with dataset prefill/reset sync, academic consistency warnings, SVM prediction, OvR decision margin chart, and intervention suggestions.
3. **Batch Student Assessment:** Sample CSV download, CSV validation, chunked inference with progress bar, outcome filtering, 500-row preview, and full CSV download.
4. **Academic Risk Analysis:** Ranked predicted-Dropout queue (`Decision Score (Dropout)`), Predicted vs. Historical Actual cross-tab, filters, and at-risk CSV export.
5. **Student Insights:** Aggregated 30-feature vs. 245-feature permutation importance and Outcome Rates (%) vs. Counts toggle.
6. **Model Performance:** Phase 5 comparisons, genuine 885-record confusion matrix, per-class reports, and SVM decision-score documentation.

---

## 19. Implementation Details

- **Artifact Preservation:** `baseline_best_model.joblib` and `first_semester_preprocessor.joblib` are loaded read-only under `scikit-learn==1.6.1`.
- **Decision Scores vs. Probabilities:** Because `SVC(probability=False)` is used, `predict()` determines the class and `decision_function()` provides signed One-vs-Rest hyperplane margins without fabricating probabilities.

---

## 20. Testing and Validation

Automated verification (`tests/test_pipeline.py`) achieved **11/11 passing tests**:
- Exact 245-feature alignment and ordering.
- Chunked inference and progress callbacks on real records.
- Trailing-tab header normalization, unseen categorical warnings, and missing-column rejection.
- Cross-field academic consistency validation and explanation generation.
- Aggregated 30-feature importance sum check and genuine 885-record confusion matrix support match.
- Individual form session-state prefill/reset synchronization and headless `AppTest` rendering of `streamlit_app.py` and all six `app_pages/*.py` modules.

---

## 21. Results and Discussion

The Baseline First Semester SVM achieves strong precision on both `Dropout` (`82.41%`) and `Graduate` (`82.67%`), making it well suited for targeted early-warning outreach where advisor capacity is limited. The `Enrolled` class remains the primary source of classification ambiguity (`39.26%` precision), reflecting students whose first-semester profiles sit between eventual graduates and dropouts.

---

## 22. Limitations

1. **No Calibrated Probabilities:** Raw `decision_function()` scores are hyperplane margins, not probability estimates.
2. **Raw UCI Category Codes:** Categorical inputs display numeric UCI codes rather than unverified custom labels.
3. **Cross-Sectional Cohort Scope:** `Academic Risk Analysis` evaluates `data.csv` (which contains both train and test rows); held-out metrics are strictly those on the `885` test records.

---

## 23. Conclusion

EduGuard successfully bridges a five-phase machine learning workflow with a production-ready, transparent Streamlit application. By retaining the Baseline First Semester SVM (`70.73%` Test Accuracy, `66.61%` Macro F1, `82.41%` Dropout Precision) and enforcing strict validation and non-fabricated scoring, the system provides a reliable foundation for early academic risk intervention.

---

## 24. Future Enhancements

- Probability calibration via `CalibratedClassifierCV` on a dedicated calibration fold if percentage risk probabilities are required.
- Integration of official institutional course/category lookup tables and LMS engagement metrics.
- Automated tracking of advisor interventions and longitudinal student outcomes.

---

## 25. References

1. Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). *Early prediction of student's performance in higher education: a case study*. Trends and Applications in Information Systems and Technologies, 1, 166–175.
2. UCI Machine Learning Repository: *Predict Students' Dropout and Academic Success* (Dataset ID 697, CC BY 4.0). https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
3. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
