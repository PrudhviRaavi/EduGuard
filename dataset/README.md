# EduGuard Dataset Documentation

## Dataset Name

**Predict Students' Dropout and Academic Success** (UCI Machine Learning Repository, Dataset ID 697)

## Original Source

- **URL:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- **DOI:** `10.24432/C5MC89`

## Dimensions & Format

- **File:** `dataset/data.csv`
- **Format:** Semicolon-delimited (`;`) CSV, UTF-8 encoding
- **Records:** `4,424` student records
- **Columns:** `37` total columns (`36` input features + `1` `Target` column)
  - Note: The raw UCI header for column 5 contains a trailing tab (`Daytime/evening attendance\t`); EduGuard normalizes column headers in memory via `df.columns.str.strip()` without altering the raw CSV.
  - **First Semester Modeling Subset:** `30` original First Semester input features (excluding `2nd sem` features) are used by `first_semester_preprocessor.joblib` (`245` transformed features).

## Target Class Distribution

| Class | Records | Share |
|---|---:|---:|
| **Dropout** | 1,421 | 32.12% |
| **Enrolled** | 794 | 17.95% |
| **Graduate** | 2,209 | 49.93% |
| **Total** | **4,424** | **100.00%** |

## Attribution & Licensing

- **Authors / Creators:** Valentim Realinho, Mónica Vieira Martins, Jorge Machado, Luís Baptista (Polytechnic Institute of Portalegre, Portugal, 2021).
- **Primary Paper:** Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). *Early prediction of student's performance in higher education: a case study*. Trends and Applications in Information Systems and Technologies, 1, 166–175.
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Redistribution and reuse are permitted with appropriate attribution to the original authors and UCI source.
