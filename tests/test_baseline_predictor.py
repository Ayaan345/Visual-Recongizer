import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import baseline_predictor


def model_payload():
    tasks = {}
    classes = {
        "sentiment": ["positive", "negative", "neutral", "mixed"],
        "intent": ["praise", "complaint", "question", "purchase_intent", "spam", "other"],
        "sarcasm": ["yes", "no", "uncertain"],
    }
    for task, task_classes in classes.items():
        tasks[task] = {
            "classes": task_classes,
            "alpha": 1.0,
            "documents": len(task_classes),
            "class_documents": {label: 1 for label in task_classes},
            "feature_totals": {label: 1.0 for label in task_classes},
            "vocabulary_size": 1,
            "feature_counts": {
                label: {"1": 1.0}
                for label in task_classes
            },
        }
    return {
        "schema": "visual-recognizer.hashed-naive-bayes.v1",
        "engine": "hashed_multinomial_naive_bayes",
        "bundle_model": "laya",
        "hash_buckets": 4096,
        "alpha": 1.0,
        "tasks": tasks,
    }


class BaselinePredictorTests(unittest.TestCase):
    def setUp(self):
        baseline_predictor._MODEL = None
        baseline_predictor._MODEL_PATH = None
        baseline_predictor._MODEL_REVISION = None

    def tearDown(self):
        baseline_predictor._MODEL = None
        baseline_predictor._MODEL_PATH = None
        baseline_predictor._MODEL_REVISION = None

    def test_feature_normalization_is_taken_from_model_and_old_models_stay_legacy(self):
        from training.train_baseline import (
            DEFAULT_FEATURE_NORMALIZATION,
            FEATURE_NORMALIZATION_LEGACY,
        )

        legacy_model = baseline_predictor._validate_model(model_payload())
        self.assertEqual(
            legacy_model["feature_normalization"],
            FEATURE_NORMALIZATION_LEGACY,
        )

        payload = model_payload()
        payload["feature_spec"] = {"normalization": DEFAULT_FEATURE_NORMALIZATION}
        current_model = baseline_predictor._validate_model(payload)
        with patch(
            "app.baseline_predictor.extract_features",
            wraps=baseline_predictor.extract_features,
        ) as extract:
            baseline_predictor.predict_baseline_state("Bhai this is good", current_model)

        extract.assert_called_once_with(
            "Bhai this is good",
            4096,
            DEFAULT_FEATURE_NORMALIZATION,
        )

    def test_rejects_unsupported_feature_normalization(self):
        payload = model_payload()
        payload["feature_spec"] = {"normalization": "unknown-profile"}
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "feature normalization is unsupported",
        ):
            baseline_predictor._validate_model(payload)

    def test_reports_disabled_without_a_configured_model(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(baseline_predictor.baseline_status()["enabled"])
            with self.assertRaisesRegex(baseline_predictor.BaselineUnavailableError, "not configured"):
                baseline_predictor._load_model()

    def test_loads_model_and_returns_three_probability_distributions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline-model.json"
            path.write_text(json.dumps(model_payload()), encoding="utf-8")
            example = {
                "source": {"platform": "instagram"},
                "post": {"caption": "New burger"},
                "conversation": {"ancestors": [], "parent_comment": None},
                "comment": {"text": "Bhai this is not good 😂"},
            }
            with patch.dict(os.environ, {baseline_predictor.MODEL_ENV: str(path)}):
                result = baseline_predictor.suggest_baseline_labels(example)
                status = baseline_predictor.baseline_status()

        self.assertEqual(result["model"], baseline_predictor.MODEL_NAME)
        self.assertTrue(result["requires_human_review"])
        self.assertIn("Uncalibrated Naive Bayes posterior", result["probability_note"])
        self.assertEqual(set(result["suggestions"]), {"sentiment", "intent", "sarcasm"})
        self.assertEqual(result["model_revision"], status["revision"])
        for task, prediction in result["suggestions"].items():
            self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0, places=6)
            self.assertEqual(
                prediction["probability"],
                prediction["probabilities"][prediction["label"]],
            )

    def test_exposes_validation_temperature_calibration_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline-model.json"
            payload = model_payload()
            payload["tasks"]["sentiment"]["temperature"] = 1.8
            payload["tasks"]["sentiment"]["calibration"] = {
                "method": "validation_temperature_scaling",
                "applied": True,
                "temperature": 1.8,
                "validation_examples": 24,
                "validation_class_support": {
                    "positive": 12,
                    "negative": 12,
                    "neutral": 0,
                    "mixed": 0,
                },
                "validation_partition": "validation",
                "validation_ids_sha256": "a" * 64,
                "nll_before": 0.72,
                "nll_after": 0.68,
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.dict(os.environ, {baseline_predictor.MODEL_ENV: str(path)}):
                result = baseline_predictor.suggest_baseline_labels({
                    "post": {"caption": "One"},
                    "comment": {"text": "Good"},
                })

        self.assertIn("temperature scaling was applied to sentiment", result["probability_note"])
        self.assertIn("Uncalibrated tasks: intent, sarcasm", result["probability_note"])

    def test_rejects_state_larger_than_training_export_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline-model.json"
            path.write_text(json.dumps(model_payload()), encoding="utf-8")
            with patch.dict(os.environ, {baseline_predictor.MODEL_ENV: str(path)}):
                model, _ = baseline_predictor._load_model()
                with self.assertRaisesRegex(
                    baseline_predictor.BaselineUnavailableError,
                    "matching its training export",
                ):
                    baseline_predictor.predict_baseline_state("x" * 1301, model)

    def test_predictor_extracts_features_once_for_all_three_task_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline-model.json"
            path.write_text(json.dumps(model_payload()), encoding="utf-8")
            example = {
                "post": {"caption": "One"},
                "comment": {"text": "Good"},
            }
            from unittest.mock import patch
            with (
                patch.dict(os.environ, {baseline_predictor.MODEL_ENV: str(path)}),
                patch.object(
                    baseline_predictor,
                    "extract_features",
                    wraps=baseline_predictor.extract_features,
                ) as extract,
            ):
                baseline_predictor._MODEL = None
                baseline_predictor._MODEL_PATH = None
                baseline_predictor._MODEL_REVISION = None
                baseline_predictor.suggest_baseline_labels(example)

        self.assertEqual(extract.call_count, 1)

    def test_reloads_model_when_the_model_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline-model.json"
            payload = model_payload()
            path.write_text(json.dumps(payload), encoding="utf-8")
            example = {"post": {"caption": "One"}, "comment": {"text": "Good"}}
            with patch.dict(os.environ, {baseline_predictor.MODEL_ENV: str(path)}):
                first = baseline_predictor.suggest_baseline_labels(example)
                payload["alpha"] = 0.5
                for task_model in payload["tasks"].values():
                    task_model["alpha"] = 0.5
                path.write_text(json.dumps(payload), encoding="utf-8")
                second = baseline_predictor.suggest_baseline_labels(example)

        self.assertNotEqual(first["model_revision"], second["model_revision"])

    def test_rejects_overflowing_json_integers_as_clean_model_errors(self):
        payload = model_payload()
        payload["alpha"] = 10 ** 1000
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "configuration is invalid",
        ):
            baseline_predictor._validate_model(payload)

        payload = model_payload()
        payload["tasks"]["sentiment"]["temperature"] = 10 ** 1000
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "temperature is invalid",
        ):
            baseline_predictor._validate_model(payload)

        payload = model_payload()
        payload["tasks"]["intent"]["feature_counts"]["praise"]["1"] = 10 ** 1000
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "invalid intent feature counts",
        ):
            baseline_predictor._validate_model(payload)

    def test_rejects_non_finite_feature_counts(self):
        payload = model_payload()
        payload["tasks"]["sentiment"]["feature_counts"]["positive"]["1"] = float("nan")
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "invalid sentiment feature counts",
        ):
            baseline_predictor._validate_model(payload)

    def test_rejects_feature_bucket_outside_hash_space(self):
        payload = model_payload()
        payload["tasks"]["sentiment"]["feature_counts"]["positive"] = {"4096": 1.0}
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "out-of-range sentiment feature bucket ID",
        ):
            baseline_predictor._validate_model(payload)

    def test_rejects_inconsistent_class_document_totals(self):
        payload = model_payload()
        payload["tasks"]["sentiment"]["class_documents"]["positive"] = 2
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "document counts do not match",
        ):
            baseline_predictor._validate_model(payload)

    def test_rejects_feature_totals_that_do_not_match_sparse_counts(self):
        payload = model_payload()
        payload["tasks"]["intent"]["feature_totals"]["praise"] = 2.0
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "feature counts do not match",
        ):
            baseline_predictor._validate_model(payload)

    def test_rejects_applied_calibration_with_inconsistent_metadata(self):
        payload = model_payload()
        task = payload["tasks"]["sentiment"]
        task["temperature"] = 1.8
        task["calibration"] = {
            "method": "validation_temperature_scaling",
            "applied": True,
            "temperature": 1.8,
            "validation_examples": 24,
            "validation_class_support": {
                "positive": 12,
                "negative": 12,
                "neutral": 0,
                "mixed": 0,
            },
            "validation_partition": "validation",
            "validation_ids_sha256": "not-a-valid-sha256".ljust(64, "0"),
            "nll_before": 0.72,
            "nll_after": 0.68,
        }
        with self.assertRaisesRegex(
            baseline_predictor.BaselineUnavailableError,
            "validation fingerprint is invalid",
        ):
            baseline_predictor._validate_model(payload)

    def test_rejects_incompatible_model_task_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline-model.json"
            payload = model_payload()
            payload["tasks"]["sarcasm"]["classes"] = ["yes", "no"]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.dict(os.environ, {baseline_predictor.MODEL_ENV: str(path)}):
                with self.assertRaisesRegex(baseline_predictor.BaselineUnavailableError, "incompatible sarcasm"):
                    baseline_predictor.suggest_baseline_labels({
                        "post": {"caption": "One"},
                        "comment": {"text": "Good"},
                    })


if __name__ == "__main__":
    unittest.main()
