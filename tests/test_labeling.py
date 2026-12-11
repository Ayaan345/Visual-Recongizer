import json
import tempfile
import unittest
from pathlib import Path

from app.labeling import apply_annotations, has_complete_labels, latest_annotations, latest_model_predictions, read_jsonl


class LabelingHelpersTests(unittest.TestCase):
    def test_latest_annotation_wins_for_same_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            rows = [
                {"example_id": "r1:c1", "labels": {"sentiment": "neutral"}},
                {"example_id": "r1:c1", "labels": {"sentiment": "positive"}},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            self.assertEqual(latest_annotations(path)["r1:c1"]["sentiment"], "positive")

    def test_applies_labels_and_requires_all_three_fields_for_training(self):
        examples = [{"example_id": "r1:c1", "labels": {
            "sentiment": None, "intent": None, "sarcasm": None
        }}]
        annotations = {"r1:c1": {
            "sentiment": "positive", "intent": "praise", "sarcasm": "no"
        }}

        merged = apply_annotations(examples, annotations)

        self.assertTrue(has_complete_labels(merged[0]))
        self.assertFalse(has_complete_labels(examples[0]))


    def test_rejects_unknown_label_values(self):
        example = {"labels": {
            "sentiment": "great", "intent": "praise", "sarcasm": "no"
        }}
        self.assertFalse(has_complete_labels(example))

    def test_complete_label_check_rejects_unhashable_values_without_crashing(self):
        example = {"labels": {
            "sentiment": ["positive"],
            "intent": "praise",
            "sarcasm": "no",
        }}
        self.assertFalse(has_complete_labels(example))


    def test_invalid_jsonl_is_reported_with_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text("{}\n{broken\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "line 2"):
                read_jsonl(path)


    def test_latest_model_prediction_is_read_separately_from_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_predictions.jsonl"
            rows = [
                {
                    "example_id": "r1:c1",
                    "model_suggestions": {
                        "laya": {
                            "model": "local Laya checkpoint",
                            "suggestions": {"sentiment": {"label": "positive"}},
                        }
                    },
                    "context_signature": "old-context",
                    "predicted_at": "2026-12-11T10:00:00+00:00",
                },
                {
                    "example_id": "r1:c1",
                    "model_suggestions": {
                        "laya": {
                            "model": "local Laya checkpoint",
                            "suggestions": {"sentiment": {"label": "negative"}},
                        },
                        "kev": {
                            "model": "local Kev checkpoint",
                            "suggestions": {"sentiment": {"label": "positive"}},
                        },
                        "baseline": {
                            "model": "local hashed Naive Bayes baseline",
                            "revision": "baseline-v1",
                            "suggestions": {"sentiment": {"label": "neutral"}},
                        },
                        "unknown": {
                            "model": "unknown",
                            "suggestions": {"sentiment": {"label": "neutral"}},
                        },
                    },
                    "context_signature": "current-context",
                    "predicted_at": "2026-12-11T11:00:00+00:00",
                },
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            predictions = latest_model_predictions(path)

            self.assertEqual(
                predictions["r1:c1"]["model_suggestions"]["laya"]["suggestions"]["sentiment"]["label"],
                "negative",
            )
            self.assertIn("kev", predictions["r1:c1"]["model_suggestions"])
            self.assertIn("baseline", predictions["r1:c1"]["model_suggestions"])
            self.assertEqual(predictions["r1:c1"]["model_suggestions"]["baseline"]["revision"], "baseline-v1")
            self.assertNotIn("unknown", predictions["r1:c1"]["model_suggestions"])
            self.assertEqual(predictions["r1:c1"]["predicted_at"], "2026-12-11T11:00:00+00:00")
            self.assertEqual(predictions["r1:c1"]["context_signature"], "current-context")

    def test_empty_prediction_history_returns_empty_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_predictions.jsonl"
            self.assertEqual(latest_model_predictions(path), {})


if __name__ == "__main__":
    unittest.main()
