"""End-to-end verification tests for EduGuard's real ML pipeline, Phase 5 artifacts, and all 6 pages."""

from __future__ import annotations

import unittest
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from streamlit.testing.v1 import AppTest

from src.artifacts import _require_file, verify_startup_artifacts
from src.charts import CLASS_ORDER, aggregate_feature_importance
from src.explanations import build_student_assessment_summary
from src.predictor import ALLOWED_CLASSES, EXPECTED_FEATURE_COUNT, predict_students
from src.validation import (
    build_feature_schema,
    validate_academic_consistency,
    validate_batch_dataframe,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
PHASE5_DIR = ROOT / "models" / "EduGuard_Phase5_Results"


class TestEduGuardPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = joblib.load(ARTIFACTS / "baseline_best_model.joblib")
        cls.preprocessor = joblib.load(ARTIFACTS / "first_semester_preprocessor.joblib")
        cls.expected_features = pd.read_csv(ARTIFACTS / "first_semester_feature_names.csv")[
            "Feature"
        ].tolist()
        cls.dataset = pd.read_csv(ARTIFACTS / "data.csv", sep=";")
        cls.dataset.columns = cls.dataset.columns.str.strip()
        cls.schema = build_feature_schema(cls.preprocessor, cls.dataset)

    def test_feature_count_and_order(self) -> None:
        self.assertEqual(len(self.expected_features), EXPECTED_FEATURE_COUNT)
        self.assertEqual(self.model.n_features_in_, EXPECTED_FEATURE_COUNT)
        self.assertEqual(
            list(self.preprocessor.get_feature_names_out()),
            self.expected_features,
        )

    def test_real_records_prediction_and_chunked_inference(self) -> None:
        sample = self.dataset[self.schema.input_features].head(25)
        progress_calls: list[float] = []
        result = predict_students(
            sample,
            self.model,
            self.preprocessor,
            self.expected_features,
            chunk_size=10,
            progress_callback=progress_calls.append,
        )
        self.assertEqual(result.transformed_feature_count, EXPECTED_FEATURE_COUNT)
        self.assertEqual(len(result.predictions), 25)
        self.assertTrue(set(result.predictions).issubset(set(ALLOWED_CLASSES)))
        self.assertEqual(result.decision_scores.shape, (25, 3))
        self.assertEqual(progress_calls, [10 / 25, 20 / 25, 1.0])

    def test_batch_validation_handles_trailing_tab(self) -> None:
        raw = pd.read_csv(ARTIFACTS / "data.csv", sep=";", nrows=10)
        aligned, errors, _ = validate_batch_dataframe(raw, self.schema)
        self.assertEqual(errors, [])
        self.assertIsNotNone(aligned)
        assert aligned is not None
        self.assertEqual(list(aligned.columns), self.schema.input_features)

    def test_batch_validation_warns_on_unseen_category(self) -> None:
        raw = self.dataset[self.schema.input_features].head(5).copy()
        raw.loc[0, "Course"] = 999999
        aligned, errors, warnings = validate_batch_dataframe(raw, self.schema)
        self.assertEqual(errors, [])
        self.assertIsNotNone(aligned)
        self.assertTrue(any("Unseen categorical code(s)" in w and "Course" in w for w in warnings))

    def test_batch_validation_rejects_missing_columns(self) -> None:
        bad_df = pd.DataFrame({"Course": [33]})
        aligned, errors, _ = validate_batch_dataframe(bad_df, self.schema)
        self.assertIsNone(aligned)
        self.assertTrue(len(errors) > 0)

    def test_cross_field_academic_validation(self) -> None:
        bad_row = {
            "Curricular units 1st sem (enrolled)": 5,
            "Curricular units 1st sem (approved)": 7,
            "Curricular units 1st sem (evaluations)": 4,
            "Curricular units 1st sem (without evaluations)": 6,
            "Curricular units 1st sem (grade)": 0.0,
        }
        warnings = validate_academic_consistency(bad_row)
        self.assertTrue(any("exceed enrolled units" in w for w in warnings))
        self.assertTrue(any("exceed evaluations attempted" in w for w in warnings))
        self.assertTrue(any("without evaluations" in w for w in warnings))
        self.assertTrue(any("grade is 0.00" in w for w in warnings))

    def test_explanation_generation(self) -> None:
        row = self.dataset.iloc[0].to_dict()
        obs, interventions = build_student_assessment_summary(row, "Dropout", self.dataset)
        self.assertTrue(len(obs) >= 4)
        self.assertTrue(len(interventions) >= 1)

    def test_aggregated_feature_importance(self) -> None:
        imp_df = pd.read_csv(ARTIFACTS / "feature_importance.csv")
        agg = aggregate_feature_importance(imp_df)
        self.assertEqual(len(agg), 30)
        self.assertAlmostEqual(agg["Total_Importance"].sum(), imp_df["Importance"].sum(), places=8)

    def test_genuine_phase5_confusion_matrix(self) -> None:
        test_preds = pd.read_csv(PHASE5_DIR / "test_predictions.csv")
        report = pd.read_csv(PHASE5_DIR / "baseline_classification_report.csv", index_col=0)
        self.assertEqual(len(test_preds), 885)
        cm = confusion_matrix(
            test_preds["Actual"],
            test_preds["Baseline Prediction"],
            labels=CLASS_ORDER,
        )
        self.assertEqual(cm.shape, (3, 3))
        self.assertEqual(int(cm.sum()), 885)
        self.assertEqual(int(cm[0].sum()), int(report.loc["Dropout", "support"]))
        self.assertEqual(int(cm[1].sum()), int(report.loc["Enrolled", "support"]))
        self.assertEqual(int(cm[2].sum()), int(report.loc["Graduate", "support"]))

    def test_individual_assessment_prefill_sync_and_reset(self) -> None:
        at = AppTest.from_file(str(ROOT / "app_pages" / "individual_assessment.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        # Load row 5 into the form
        at.number_input[0].set_value(5).run()
        load_btn = next(b for b in at.button if "Load record into form" in b.label)
        load_btn.click().run()
        self.assertFalse(at.exception)

        row5 = self.dataset.iloc[5]
        self.assertEqual(at.session_state["ind_Course"], int(row5["Course"]))
        self.assertAlmostEqual(
            float(at.session_state["ind_Admission grade"]),
            float(row5["Admission grade"]),
            places=2,
        )

        # Reset to cohort defaults
        reset_btn = next(b for b in at.button if "Reset to defaults" in b.label)
        reset_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["ind_active_source"], "Cohort median/mode defaults")

    def test_startup_artifact_verification_and_missing_file_guard(self) -> None:
        feat_count, classes = verify_startup_artifacts()
        self.assertEqual(feat_count, EXPECTED_FEATURE_COUNT)
        self.assertEqual(classes, ALLOWED_CLASSES)
        with self.assertRaises(FileNotFoundError):
            _require_file(ARTIFACTS / "nonexistent_artifact.joblib", "missing test artifact")

    def test_all_six_pages_render_without_exception(self) -> None:
        page_paths = [
            ROOT / "streamlit_app.py",
            ROOT / "app_pages" / "overview.py",
            ROOT / "app_pages" / "individual_assessment.py",
            ROOT / "app_pages" / "batch_assessment.py",
            ROOT / "app_pages" / "risk_analysis.py",
            ROOT / "app_pages" / "student_insights.py",
            ROOT / "app_pages" / "model_performance.py",
        ]
        for path in page_paths:
            with self.subTest(page=path.name):
                at = AppTest.from_file(str(path), default_timeout=30)
                at.run()
                self.assertFalse(at.exception, f"{path.name} raised: {at.exception}")


if __name__ == "__main__":
    unittest.main()
