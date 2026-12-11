import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import main


def record_with_comment():
    return {
        "record_id": "record-1",
        "platform": "instagram",
        "post_caption": "New burger",
        "blocks": [{
            "id": "comment-1",
            "role": "comment",
            "role_confirmed": True,
            "text": "Amazing price 🙄",
        }],
    }


def suggestion(model, sentiment):
    labels = {
        "sentiment": {
            "label": sentiment,
            "probability": 0.82,
            "probabilities": {
                "positive": 0.82 if sentiment == "positive" else 0.05,
                "negative": 0.82 if sentiment == "negative" else 0.05,
                "neutral": 0.08,
                "mixed": 0.05,
            },
        },
        "intent": {
            "label": "complaint",
            "probability": 0.80,
            "probabilities": {
                "praise": 0.02, "complaint": 0.80, "question": 0.05,
                "purchase_intent": 0.03, "spam": 0.02, "other": 0.08,
            },
        },
        "sarcasm": {
            "label": "yes",
            "probability": 0.61,
            "probabilities": {"yes": 0.61, "no": 0.24, "uncertain": 0.15},
        },
    }
    return {
        "model": model,
        "suggestions": labels,
        "requires_human_review": True,
    }


class DecisionModelEndpointTests(unittest.TestCase):
    def call_with_files(self, root, callback):
        records = root / "records.jsonl"
        annotations = root / "annotations.jsonl"
        predictions = root / "model_predictions.jsonl"
        records.write_text(json.dumps(record_with_comment()) + "\n", encoding="utf-8")
        with (
            patch.object(main, "RECORDS_FILE", records),
            patch.object(main, "ANNOTATIONS_FILE", annotations),
            patch.object(main, "MODEL_PREDICTIONS_FILE", predictions),
        ):
            return callback()

    def test_compares_both_models_on_the_same_pending_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            laya = suggestion("local Laya checkpoint", "negative")
            kev = suggestion("local Kev checkpoint", "positive")
            with (
                patch.object(main, "laya_status", return_value={"enabled": True}),
                patch.object(main, "kev_status", return_value={"enabled": True}),
                patch.object(main, "suggest_labels", return_value=laya) as laya_predict,
                patch.object(main, "suggest_kev_labels", return_value=kev) as kev_predict,
                patch.object(main, "label_context_signature", return_value="test-context"),
            ):
                result = self.call_with_files(
                    Path(directory),
                    lambda: main.compare_annotation_models(
                        main.PrelabelRequest(example_id="record-1:comment-1")
                    ),
                )

            self.assertEqual(
                result["results"]["laya"]["suggestions"]["sentiment"]["label"],
                "negative",
            )
            self.assertEqual(
                result["results"]["kev"]["suggestions"]["sentiment"]["label"],
                "positive",
            )
            self.assertTrue(result["requires_human_review"])
            predictions = json.loads(
                (Path(directory) / "model_predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(predictions["example_id"], "record-1:comment-1")
            self.assertEqual(predictions["context_signature"], "test-context")
            self.assertEqual(set(predictions["model_suggestions"]), {"laya", "kev"})
            self.assertNotEqual((Path(directory) / "annotations.jsonl").exists(), True)
            laya_predict.assert_called_once()
            kev_predict.assert_called_once()

    def test_returns_available_provider_when_the_other_is_not_configured(self):
        with tempfile.TemporaryDirectory() as directory:
            kev = suggestion("local Kev checkpoint", "negative")
            with (
                patch.object(main, "laya_status", return_value={"enabled": False}),
                patch.object(main, "kev_status", return_value={"enabled": True}),
                patch.object(main, "suggest_kev_labels", return_value=kev),
            ):
                result = self.call_with_files(
                    Path(directory),
                    lambda: main.compare_annotation_models(
                        main.PrelabelRequest(example_id="record-1:comment-1")
                    ),
                )

            self.assertIn("not configured", result["results"]["laya"]["error"])
            self.assertEqual(result["results"]["kev"]["model"], "local Kev checkpoint")

    def test_reports_both_models_unconfigured_without_reading_records(self):
        with (
            patch.object(main, "laya_status", return_value={"enabled": False}),
            patch.object(main, "kev_status", return_value={"enabled": False}),
            patch.object(main, "read_jsonl", side_effect=AssertionError("should not read files")),
        ):
            result = main.compare_annotation_models(
                main.PrelabelRequest(example_id="anything")
            )

        self.assertIn("not configured", result["results"]["laya"]["error"])
        self.assertIn("not configured", result["results"]["kev"]["error"])

    def test_compares_configured_cpu_baseline_with_the_same_pending_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = suggestion("local hashed Naive Bayes baseline", "negative")
            baseline["model_revision"] = "baseline-revision-1"
            with (
                patch.object(main, "laya_status", return_value={"enabled": False}),
                patch.object(main, "kev_status", return_value={"enabled": False}),
                patch.object(main, "baseline_status", return_value={"enabled": True, "revision": "baseline-revision-1"}),
                patch.object(main, "suggest_baseline_labels", return_value=baseline) as predict,
                patch.object(main, "label_context_signature", return_value="baseline-context"),
            ):
                result = self.call_with_files(
                    Path(directory),
                    lambda: main.compare_annotation_models(
                        main.PrelabelRequest(example_id="record-1:comment-1")
                    ),
                )

            self.assertIn("not configured", result["results"]["laya"]["error"])
            self.assertIn("not configured", result["results"]["kev"]["error"])
            self.assertEqual(
                result["results"]["baseline"]["model"],
                "local hashed Naive Bayes baseline",
            )
            cached = json.loads(
                (Path(directory) / "model_predictions.jsonl")
                .read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(set(cached["model_suggestions"]), {"baseline"})
            self.assertEqual(
                cached["model_suggestions"]["baseline"]["revision"],
                "baseline-revision-1",
            )
            predict.assert_called_once()

    def test_human_annotation_saves_baseline_suggestions_with_revision_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_path = root / "records.jsonl"
            annotations_path = root / "annotations.jsonl"
            records_path.write_text(json.dumps(record_with_comment()) + "\\n", encoding="utf-8")
            baseline = suggestion("local hashed Naive Bayes baseline", "negative")
            baseline["model_revision"] = "sha256-baseline-revision"
            payload = main.AnnotationPayload(
                example_id="record-1:comment-1",
                context_signature="same-context",
                sentiment="negative",
                intent="complaint",
                sarcasm="yes",
                model_suggestions={
                    "baseline": main.ModelSuggestionPayload(
                        model=baseline["model"],
                        revision=baseline["model_revision"],
                        suggestions=baseline["suggestions"],
                    )
                },
            )
            with (
                patch.object(main, "RECORDS_FILE", records_path),
                patch.object(main, "ANNOTATIONS_FILE", annotations_path),
                patch.object(main, "label_context_signature", return_value="same-context"),
            ):
                result = main.save_annotation(payload)

            saved = json.loads(annotations_path.read_text(encoding="utf-8").splitlines()[0])

        self.assertTrue(result["saved"])
        self.assertEqual(saved["label_source"], "human_review")
        self.assertEqual(
            saved["model_suggestions"]["baseline"]["model"],
            "local hashed Naive Bayes baseline",
        )
        self.assertEqual(
            saved["model_suggestions"]["baseline"]["revision"],
            "sha256-baseline-revision",
        )

    def test_rejects_already_labeled_example_before_running_models(self):
        with tempfile.TemporaryDirectory() as directory:
            records = Path(directory) / "records.jsonl"
            annotations = Path(directory) / "annotations.jsonl"
            records.write_text(json.dumps(record_with_comment()) + "\n", encoding="utf-8")
            annotations.write_text(json.dumps({
                "example_id": "record-1:comment-1",
                "labels": {
                    "sentiment": "negative",
                    "intent": "complaint",
                    "sarcasm": "yes",
                },
            }) + "\n", encoding="utf-8")
            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "laya_status", return_value={"enabled": True}),
                patch.object(main, "kev_status", return_value={"enabled": True}),
                patch.object(main, "suggest_labels", side_effect=AssertionError("should not predict")),
                patch.object(main, "suggest_kev_labels", side_effect=AssertionError("should not predict")),
            ):
                with self.assertRaises(main.HTTPException) as raised:
                    main.compare_annotation_models(
                        main.PrelabelRequest(example_id="record-1:comment-1")
                    )
                self.assertEqual(raised.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
